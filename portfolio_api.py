"""Local, same-origin dataset workspace and comparison verification."""

import asyncio
import hashlib
import json
import re
from concurrent.futures import CancelledError
from datetime import datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
from math import ceil
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pandas.api.types import is_numeric_dtype
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from typing import Annotated
from sqlalchemy import literal_column, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from core.comparison import (
    CallerScope, CompareRequest, ComparisonError, ComparisonResult, GuestWorkspaceEnded, load_result, run_comparison,
)
from core.analysis_workflow import (
    MAX_CONTEXT_TURNS, MAX_STEPS, OWNER_OLDER_CONTEXT_TURNS, AnswerReference, PriorAnalysis, SessionAnalysis,
    analyze, named_answers, resume_metric_question,
)
from core.csv_export import csv_bytes
from core.dataset_chat import LookupPlan, QueryPlan, display_value
from core.dataset_definition import DatasetDefinition, validate_definition
from core.dataset_profiler import ingest_dataframe
from core.upload_intake import (
    UPLOAD_TYPES, UPLOAD_WORKERS, Prepared, discard_upload, prepare_upload, prepared_frame, publish_stage, stage_upload,
    revoke_workspace as revoke_staged_uploads,
)
from core import chat_receipts, guest_workspaces, portfolio_history
from core.rate_limiter import GUEST_QUERY_LIMIT, GUEST_UPLOAD_LIMIT, GUEST_UPLOAD_MAX_BYTES, GUEST_UPLOAD_TOTAL_BYTES
from db.postgres import (
    GUEST_DATASET_MAX_AGE_HOURS, catalog_relation, delete_dataset, get_engine, get_guest_usage, list_datasets_from_db,
    reserve_guest_query, reserve_guest_upload,
)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
_STALE_DATA = "This dataset is unavailable in this workspace."
_COOKIE = "daa_portfolio"
_OWNER_COOKIE = "daa_portfolio_owner"
_WORKSPACE_HEADER = "X-Guest-Workspace"
_WORKSPACE_EXPIRY_HEADER = "X-Guest-Expires-In"
_DIST = Path(__file__).parent / "frontend" / "dist"
_MAX_CLEF_CALLS_PER_DAY = 200


@app.middleware("http")
async def workspace(request: Request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)
    origin = request.headers.get("origin")
    if origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}":
        return JSONResponse({"detail": "Open the workspace directly to use it."}, status_code=403)
    cookie = request.cookies.get(_COOKIE, "")
    new_session = re.fullmatch(r"[0-9a-f]{64}", cookie) is None
    if new_session:
        cookie = uuid4().hex + uuid4().hex
    request.state.quota_id = guest_workspaces.workspace_key(cookie)
    response = await call_next(request)
    guest = getattr(request.state, "guest_scope", None)
    expiry = getattr(request.state, "guest_expires_at", None)
    if guest and response.status_code < 400:
        try:
            expiry = await run_in_threadpool(_scope_expiry, request.state.guest_engine, guest)
            if expiry is None:
                response = workspace_ended_response()
        except SQLAlchemyError:
            response = JSONResponse({"detail": "Local data is temporarily unavailable. Please retry."}, status_code=503)
    if expiry is not None and response.status_code < 400:
        remaining = (expiry - datetime.now(timezone.utc)).total_seconds()
        response.headers[_WORKSPACE_EXPIRY_HEADER] = str(max(0, ceil(remaining * 1000)))
    response.headers["Cache-Control"] = "no-store"
    if new_session:
        response.set_cookie(_COOKIE, cookie, httponly=True, secure=request.url.scheme == "https", samesite="strict")
    return response


def local_database() -> Engine:
    engine = get_engine()
    url = engine.url
    host = url.query.get("host", url.host)
    local_host = isinstance(host, str) and (
        host in {"localhost", "127.0.0.1", "::1"} or host.startswith(("/tmp/", "/private/tmp/"))
    )
    if not local_host or set(url.query) - {"host", "port"}:
        raise ComparisonError("The prototype requires a disposable local PostgreSQL database.", 503)
    return engine


def _owner_token(request: Request) -> str | None:
    token = request.cookies.get(_OWNER_COOKIE, "")
    return hashlib.sha256(token.encode()).hexdigest() if re.fullmatch(r"[0-9a-f]{64}", token) else None


def _owner_scope(request: Request, engine: Engine) -> CallerScope | None:
    token = _owner_token(request)
    if token and getattr(app.state, "verify_owner", None):
        with engine.connect() as connection:
            valid = connection.scalar(text("""
                SELECT true FROM public.portfolio_owner_sessions
                WHERE token_hash = :token AND expires_at > now()
            """), {"token": token})
        if valid:
            return CallerScope("local-owner", owner=True)
    return None


def _guest_handle(request: Request) -> str | None:
    handle = request.headers.get(_WORKSPACE_HEADER, "")
    return handle if re.fullmatch(r"[0-9a-f]{64}", handle) else None


def _scope_expiry(engine: Engine, scope: CallerScope) -> datetime | None:
    with engine.connect() as connection:
        return guest_workspaces.expires_at(connection, scope.session_id, scope.quota_id)


def _scope_active(engine: Engine, scope: CallerScope) -> bool:
    return _scope_expiry(engine, scope) is not None


def caller(request: Request, engine: Engine = Depends(local_database)) -> CallerScope:
    if owner := _owner_scope(request, engine):
        return owner
    handle = _guest_handle(request)
    if not handle:
        raise GuestWorkspaceEnded()
    guest = CallerScope(guest_workspaces.workspace_key(handle), quota_id=request.state.quota_id)
    # Status checks drive the quota and expiry UI without keeping an idle tab alive.
    if request.url.path == "/api/workspace":
        expiry = _scope_expiry(engine, guest)
    else:
        expiry = guest_workspaces.record_activity(engine, guest.session_id, guest.quota_id)
    if expiry is None:
        raise GuestWorkspaceEnded()
    request.state.guest_scope = guest
    request.state.guest_engine = engine
    return guest


def owner_only(scope: CallerScope = Depends(caller)) -> None:
    if not scope.owner:
        raise ComparisonError("Sign in as the owner to access saved conversations.", 403)


@app.exception_handler(ComparisonError)
async def comparison_error(request: Request, error: ComparisonError):
    if isinstance(error, GuestWorkspaceEnded):
        return workspace_ended_response()
    return JSONResponse({"detail": str(error)}, status_code=error.status)


def workspace_ended_response() -> JSONResponse:
    error = GuestWorkspaceEnded()
    return JSONResponse({"detail": str(error), "code": "guest_workspace_ended"}, status_code=error.status)


@app.exception_handler(CancelledError)
async def chat_cancelled(request: Request, error: CancelledError):
    return JSONResponse({"detail": "This question was stopped.", "code": "chat_cancelled"}, status_code=409)


@app.exception_handler(DBAPIError)
async def database_error(request: Request, error: DBAPIError):
    return JSONResponse({"detail": "Local data is temporarily unavailable. Please retry."}, status_code=503)


class ComparisonSubmission(CompareRequest):
    run_id: UUID


class FollowUpSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: UUID
    previous_run: UUID


class OwnerLogin(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class DefinitionUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: str | None = Field(pattern=r"^[a-f0-9]{32}$")
    definition: DatasetDefinition


class ChatSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
    dataset_id: int | None = Field(default=None, gt=0, le=2147483647)
    turn_id: UUID
    conversation_id: UUID | None = None
    # Older clients may still send plans and ordinals. Only scoped server records supply context.
    previous_plan: QueryPlan | None = None
    previous_dataset_id: int | None = None
    previous_lookup: LookupPlan | None = None
    recent: list[SessionAnalysis] = Field(default_factory=list, max_length=(MAX_CONTEXT_TURNS + MAX_STEPS + 1) * MAX_STEPS)
    recent_ids: list[UUID] = Field(default_factory=list, max_length=guest_workspaces.CHAT_MEMORY_TURNS)
    latest_turn: int | None = Field(None, ge=0, le=1_000_000)
    reply_to: AnswerReference | None = None


def _dataset_summary(row: dict) -> dict:
    return {"id": row["id"], "name": row["name"], "rows": row["row_count"],
            "columns": row["columns_json"], "demo": bool(row["is_demo"]), "definition": row.get("analysis_definition")}


def _datasets(scope: CallerScope, *, include_expired: bool = False) -> list[dict]:
    return list_datasets_from_db(
        include_owner_only=scope.owner, session_id=scope.session_id,
        guest_max_age_hours=None if include_expired else GUEST_DATASET_MAX_AGE_HOURS,
    )


def _dataset(scope: CallerScope, version: int, *, include_expired: bool = False) -> dict:
    row = next((row for row in _datasets(scope, include_expired=include_expired) if row["id"] == version), None)
    if row is None:
        raise ComparisonError(_STALE_DATA, 404)
    return row


@app.get("/api/datasets")
def datasets(scope: CallerScope = Depends(caller)):
    return [_dataset_summary(row) for row in _datasets(scope)]


@app.put("/api/datasets/{version}/definition")
def save_definition(version: int, submission: DefinitionUpdate, scope: CallerScope = Depends(caller),
                    engine: Engine = Depends(local_database)):
    dataset = _dataset(scope, version)
    if dataset["is_demo"]:
        raise ComparisonError("Demo dataset definitions are read-only.", 403)
    validate_definition(submission.definition, dataset["columns_json"])
    definition = {**submission.definition.model_dump(), "revision": uuid4().hex}
    with engine.begin() as connection:
        saved = connection.execute(text("""
            UPDATE public.datasets
            SET profile_json = jsonb_set(COALESCE(profile_json, '{}'::jsonb),
                                         '{analysis_definition}', CAST(:definition AS jsonb), true)
            WHERE id = :version AND is_demo = false
              AND ((:owner AND owner_only = true AND session_id IS NULL)
                   OR (NOT :owner AND owner_only = false AND session_id = :session_id
                       AND uploaded_at > now() - INTERVAL '1 hour' * :max_age_hours))
              AND (profile_json #>> '{analysis_definition,revision}') IS NOT DISTINCT FROM :revision
            RETURNING profile_json -> 'analysis_definition'
        """), {"definition": json.dumps(definition), "version": version, "owner": scope.owner,
               "session_id": scope.session_id, "revision": submission.revision,
               "max_age_hours": GUEST_DATASET_MAX_AGE_HOURS}).scalar_one_or_none()
    if saved is None:
        raise ComparisonError("The definition changed or the dataset was removed. Reload Explorer and try again.", 409)
    return saved


def _workspace_status(scope: CallerScope) -> dict:
    usage = None if scope.owner else get_guest_usage(scope.quota_key)
    reset = datetime.combine(datetime.now(timezone.utc).date() + timedelta(days=1), time(), tzinfo=timezone.utc)
    return {
        "owner": scope.owner, "owner_login": bool(getattr(app.state, "verify_owner", None)),
        "model_enabled": bool(getattr(app.state, "workflow_planner", None) or getattr(app.state, "chat_planner", None)),
        "datasets": [_dataset_summary(row) for row in _datasets(scope)],
        "upload": {"formats": UPLOAD_TYPES, "max_file_bytes": GUEST_UPLOAD_MAX_BYTES},
        "quota": None if usage is None else {
            "query_limit": GUEST_QUERY_LIMIT,
            "queries_remaining": max(0, GUEST_QUERY_LIMIT - usage["queries"]),
            "idle_minutes": guest_workspaces.GUEST_IDLE_MINUTES,
            "uploads_remaining": max(0, GUEST_UPLOAD_LIMIT - usage["uploads"]),
            "bytes_remaining": max(0, GUEST_UPLOAD_TOTAL_BYTES - usage["upload_bytes"]),
            "active_limit": GUEST_UPLOAD_LIMIT, "reset_at": reset,
        },
    }


@app.get("/api/workspace")
def workspace_status(scope: CallerScope = Depends(caller)):
    return _workspace_status(scope)


@app.post("/api/workspace/open")
def open_workspace(request: Request, engine: Engine = Depends(local_database)):
    if owner := _owner_scope(request, engine):
        return _workspace_status(owner)
    quota_id = request.state.quota_id
    handle, key, retired, request.state.guest_expires_at = guest_workspaces.open_workspace(
        engine, quota_id, _guest_handle(request),
    )
    if retired:
        retired_scope = CallerScope(retired).key
        chat_receipts.revoke_workspace(retired_scope)
        revoke_staged_uploads(retired_scope)
    return {**_workspace_status(CallerScope(key, quota_id=quota_id)), "guest_workspace": handle}


@app.post("/api/owner/login", status_code=204)
def login(submission: OwnerLogin, request: Request, response: Response, engine: Engine = Depends(local_database)):
    verify = getattr(app.state, "verify_owner", None)
    if not verify:
        raise ComparisonError("Owner sign-in is disabled on this local server.", 403)
    client_host = request.client.host if request.client else "local"
    if not reserve_guest_query("portfolio-owner-login:" + client_host, 12):
        raise ComparisonError("Too many sign-in attempts. Try again after the daily reset.", 429)
    if not verify(submission.password):
        raise ComparisonError("Incorrect owner password.", 401)
    token = uuid4().hex + uuid4().hex
    with engine.begin() as connection:
        connection.execute(text("""
            DELETE FROM public.portfolio_owner_sessions WHERE expires_at <= now() OR token_hash = :previous
        """), {"previous": _owner_token(request)})
        connection.execute(text("""
            INSERT INTO public.portfolio_owner_sessions(token_hash, expires_at)
            VALUES (:token, now() + interval '12 hours')
        """), {"token": hashlib.sha256(token.encode()).hexdigest()})
    response.set_cookie(_OWNER_COOKIE, token, max_age=43200, httponly=True,
                        secure=request.url.scheme == "https", samesite="strict")


@app.post("/api/owner/logout", status_code=204)
def logout(request: Request, response: Response, engine: Engine = Depends(local_database)):
    token = _owner_token(request)
    if token:
        with engine.begin() as connection:
            connection.execute(text("DELETE FROM public.portfolio_owner_sessions WHERE token_hash = :token"),
                               {"token": token})
    response.delete_cookie(_OWNER_COOKIE)


@app.get("/api/history", dependencies=[Depends(owner_only)])
def history(engine: Engine = Depends(local_database)):
    return portfolio_history.list_conversations(engine)


@app.get("/api/history/{conversation_id}", dependencies=[Depends(owner_only)])
def conversation(conversation_id: UUID, before: int | None = Query(None, gt=0, le=2147483647),
                 engine: Engine = Depends(local_database)):
    return portfolio_history.conversation_state(engine, conversation_id, before)


def _compact_guest_result(result: dict) -> dict:
    sections = []
    for section in result.get("sections", [result]):
        if section.get("sql") and section.get("plan") and section.get("source"):
            sections.append({
                "verified": True, "source": {"version": section["source"]["version"]},
                "plan": section["plan"], "lookup": section.get("lookup"), "display_intent": section.get("display_intent"),
                "definition_revision": (section.get("definition_used") or {}).get("revision"),
            })
        elif section.get("metric_choice"):
            sections.append({"question": section["question"], "metric_choice": section["metric_choice"]})
        else:
            sections.append({})
    return {"sections": sections, "source_versions": result["source_versions"]}


def _session_analyses(history: list[dict], catalog: dict[int, dict]) -> list[SessionAnalysis]:
    recent = []
    for turn in history:
        result = turn["result"]
        if not _source_versions(result).issubset(catalog):
            continue
        for part, section in enumerate(result.get("sections", [result]), start=1):
            if (section.get("verified") or section.get("sql")) and section.get("plan") and section.get("source"):
                definition_revision = section.get("definition_revision") or (section.get("definition_used") or {}).get("revision")
                recent.append(SessionAnalysis(
                    reference=AnswerReference(turn=turn["answer_number"], part=part), turn_id=turn["id"],
                    version=section["source"]["version"], query=section["plan"], lookup=section.get("lookup"),
                    display_intent=section.get("display_intent"),
                    definition_revision=definition_revision,
                ))
    return recent


def _prior_section(recent: list[SessionAnalysis], preferred: int | None) -> PriorAnalysis | None:
    if not recent:
        return None
    last = recent[-1].reference.turn
    candidates = [entry for entry in recent if entry.reference.turn == last
                  and (preferred is None or entry.version == preferred)]
    if len(candidates) > 1:
        candidates = [entry for entry in candidates if entry.query.group]
    return candidates[0] if len(candidates) == 1 else None


def _source_versions(result: dict) -> set[int]:
    versions = set(result.get("source_versions") or [])
    for section in result.get("sections", [result]):
        if section.get("verified") or section.get("sql"):
            versions.update(source["version"] for source in (section.get("source"), section.get("linked_source")) if source)
    return versions


def _check_sources(result: dict, catalog: dict[int, dict]) -> None:
    if not _source_versions(result).issubset(catalog):
        raise ComparisonError(_STALE_DATA, 404)


@app.post("/api/chat")
def chat(submission: ChatSubmission, scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    if not scope.owner and submission.conversation_id is not None:
        raise ComparisonError("Sign in again to continue this saved conversation.", 403)
    catalog = {row["id"]: row for row in _datasets(scope)}
    if submission.dataset_id is not None and submission.dataset_id not in catalog:
        raise ComparisonError(_STALE_DATA, 404)
    addressed = named_answers(submission.question)
    if submission.reply_to:
        addressed.add(submission.reply_to.turn)
    owner_claimed_at = None
    guest_receipt = None
    if scope.owner:
        if submission.conversation_id is None:
            raise ComparisonError("Choose or start a conversation.")
        latest_turn, history = portfolio_history.memory_turns(
            engine, submission.conversation_id, MAX_CONTEXT_TURNS + OWNER_OLDER_CONTEXT_TURNS, addressed,
        )
        saved, owner_claimed_at = portfolio_history.claim_turn(
            engine, submission.conversation_id, submission.turn_id, submission.dataset_id, submission.question,
        )
    else:
        fingerprint = hashlib.sha256(submission.model_dump_json().encode()).hexdigest()
        saved, guest_receipt = chat_receipts.claim(scope.key, submission.turn_id, fingerprint, quota_key=scope.quota_key)
    if saved is not None:
        _check_sources(saved, catalog)
        return saved
    try:
        def is_cancelled() -> bool:
            if guest_receipt is not None:
                return chat_receipts.is_cancelled(guest_receipt) or not _scope_active(engine, scope)
            return portfolio_history.is_cancelled(engine, submission.turn_id, owner_claimed_at)

        if not scope.owner:
            history = guest_workspaces.chat_turns(engine, scope.session_id, scope.quota_id)
            latest_turn = history[-1]["answer_number"] if history else 0
        recent = _session_analyses(history, catalog)
        latest = [entry for entry in recent if not scope.owner or entry.reference.turn > latest_turn - MAX_CONTEXT_TURNS]
        previous = _prior_section(latest, submission.dataset_id)
        if previous is None and latest and not scope.owner and submission.previous_plan is not None:
            # Legacy clients can select one of the server-verified parts from the latest result.
            matches = [entry for entry in latest if entry.reference.turn == latest[-1].reference.turn
                       and entry.version == submission.previous_dataset_id and entry.query == submission.previous_plan
                       and entry.lookup == submission.previous_lookup
                       and submission.dataset_id in (None, entry.version)]
            if len(matches) == 1:
                previous = matches[0]
        if submission.reply_to:
            targets = [entry for entry in recent if entry.reference == submission.reply_to]
            if len(targets) != 1:
                raise ComparisonError("That earlier answer is unavailable. Select a recent answer to follow up.")
            previous = targets[0]
        selector = getattr(app.state, "chart_selector", None)
        answer_turns = {turn["answer_number"]: turn for turn in history}

        def cached_answer(reference: AnswerReference) -> dict | None:
            turn = answer_turns.get(reference.turn)
            if turn is None:
                return None
            result = turn["result"] if scope.owner else chat_receipts.load(scope.key, UUID(turn["id"]))
            if result:
                _check_sources(result, {row["id"]: row for row in _datasets(scope)})
                sections = result.get("sections", [result])
                if reference.part <= len(sections):
                    return sections[reference.part - 1]
            return None

        def select_with_budget(shapes):
            try:
                admitted = reserve_guest_query("portfolio-clef", _MAX_CLEF_CALLS_PER_DAY)
            except SQLAlchemyError:
                return {}
            if not admitted:
                return {}
            if is_cancelled():
                raise CancelledError
            return selector(shapes)

        question, selected, scoped_catalog = submission.question, submission.dataset_id, catalog
        if not submission.reply_to:
            last = answer_turns.get(latest_turn)
            last_result = last["result"] if last else None
            if resumed := resume_metric_question(question, last_result, catalog, selected):
                question, selected = resumed
                scoped_catalog = {selected: catalog[selected]}

        result = analyze(engine, scoped_catalog, question, preferred=selected, previous=previous,
                         recent=recent, latest_turn=latest_turn, reply_to=submission.reply_to, cached_answer=cached_answer,
                         compact_older=scope.owner,
                         planner=getattr(app.state, "workflow_planner", None),
                         single_planner=getattr(app.state, "chat_planner", None),
                         selector=select_with_budget if selector else None, is_cancelled=is_cancelled)
        if result["source_versions"]:
            _check_sources(result, {row["id"]: row for row in _datasets(scope)})
        if owner_claimed_at is not None:
            result["answer_number"] = portfolio_history.complete_turn(engine, submission.turn_id, owner_claimed_at, result)
        elif guest_receipt is not None:
            def publish_guest() -> int:
                number = guest_workspaces.record_chat(
                    engine, scope.session_id, scope.quota_id, str(submission.turn_id), _compact_guest_result(result),
                )
                if number is None:
                    raise GuestWorkspaceEnded()
                return number

            if not chat_receipts.settle(guest_receipt, result, publish_guest):
                if not _scope_active(engine, scope):
                    raise GuestWorkspaceEnded()
                raise CancelledError
        return result
    except Exception:
        if owner_claimed_at is not None:
            portfolio_history.abandon_turn(engine, submission.turn_id, owner_claimed_at)
        elif guest_receipt is not None:
            chat_receipts.settle(guest_receipt, None)
        raise


@app.post("/api/chat/{turn_id}/cancel", status_code=204)
def cancel_chat(turn_id: UUID, conversation_id: UUID | None = None, scope: CallerScope = Depends(caller),
                engine: Engine = Depends(local_database)):
    if scope.owner:
        if conversation_id is None:
            raise ComparisonError("Choose the saved conversation for this question.")
        portfolio_history.cancel_turn(engine, conversation_id, turn_id)
    else:
        if conversation_id is not None:
            raise ComparisonError("Sign in again to continue this saved conversation.", 403)
        chat_receipts.cancel(scope.key, turn_id)


@app.get("/api/chat/{turn_id}/evidence.csv")
def download_chat(turn_id: UUID, section: int = Query(0, ge=0, lt=4), scope: CallerScope = Depends(caller),
                  engine: Engine = Depends(local_database)):
    result = portfolio_history.load_turn(engine, turn_id) if scope.owner else chat_receipts.load(scope.key, turn_id)
    if not result:
        raise ComparisonError("This evidence is unavailable in this workspace.", 404)
    catalog = {row["id"]: row for row in _datasets(scope)}
    _check_sources(result, catalog)
    sections = result.get("sections", [result])
    if section >= len(sections) or not sections[section]["sql"]:
        raise ComparisonError("This question has no query evidence to download.", 404)
    selected = sections[section]
    operation = selected["plan"]["operation"]
    if operation == "preview":
        schema = catalog[selected["source"]["version"]]["columns_json"]
        columns = selected.get("columns") or [item["name"] for item in schema]
        numeric = {item["name"] for item in schema if is_numeric_dtype(item["dtype"])}
    elif operation == "summary":
        columns = ["column", "minimum", "maximum", "average"]
        numeric = set(columns[1:])
    else:
        columns = ["group", "value"] if selected["plan"]["group"] else ["value"]
        numeric = {"value"}

    def cell(row, column):
        value = row.get(column)
        if column in numeric and isinstance(value, str):
            try:
                return Decimal(value)
            except InvalidOperation:
                pass
        return value

    return Response(csv_bytes(columns, ([cell(row, column) for column in columns] for row in selected["rows"])),
                    media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="chat-evidence.csv"'})


@app.get("/api/datasets/{version}/preview")
def preview(version: int, page: int = Query(1, ge=1, le=100000),
            scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    dataset = _dataset(scope, version)
    with engine.begin() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        query = select(catalog_relation(dataset)).order_by(literal_column("ctid")).limit(12).offset((page - 1) * 12)
        result = connection.execute(query).mappings()
        rows = [{column: display_value(value) for column, value in row.items()} for row in result]
    return {**_dataset_summary(dataset), "preview": rows}


def _publish_upload(engine: Engine, scope: CallerScope, prepared: Prepared, frame) -> dict:
    with engine.begin() as connection:
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        if not scope.owner and not reserve_guest_upload(
            scope.quota_key, prepared.size, GUEST_UPLOAD_LIMIT, GUEST_UPLOAD_TOTAL_BYTES, connection=connection,
        ):
            raise ComparisonError("This workspace has reached its daily upload limit.", 429)
        count = connection.scalar(text("""
            SELECT count(*) FROM public.datasets
            WHERE session_id = :session_id AND owner_only = false AND is_demo = false
              AND uploaded_at > now() - INTERVAL '1 hour' * :max_age_hours
        """), {"session_id": scope.session_id, "max_age_hours": GUEST_DATASET_MAX_AGE_HOURS})
        if not scope.owner and count >= GUEST_UPLOAD_LIMIT:
            raise ComparisonError("Remove a dataset before adding another.", 409)
        slug = ingest_dataframe(frame, prepared.filename, owner_only=scope.owner,
                                session_id=None if scope.owner else scope.session_id,
                                infer_dates=False, connection=connection, index_metadata=False)
        if scope.quota_id is not None and not guest_workspaces.is_active(
            connection, scope.session_id, scope.quota_id, lock=True,
        ):
            raise GuestWorkspaceEnded()
        row = connection.execute(text("""
            SELECT id, name, row_count, columns_json, is_demo FROM public.datasets WHERE slug = :slug
        """), {"slug": slug}).mappings().one()
        return _dataset_summary(row)


async def _read_upload(request: Request, filename: str) -> Prepared:
    if (Path(filename).name != filename or "\\" in filename or any(ord(ch) < 32 for ch in filename)
            or not filename.lower().endswith(UPLOAD_TYPES)):
        raise ComparisonError("Choose a CSV or XLSX file.")
    size = request.headers.get("content-length", "")
    if size.isdigit() and int(size) > GUEST_UPLOAD_MAX_BYTES:
        raise ComparisonError("Choose a file no larger than 10 MiB.", 413)
    raw = bytearray()
    try:
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(raw) + len(chunk) > GUEST_UPLOAD_MAX_BYTES:
                    raise ComparisonError("Choose a file no larger than 10 MiB.", 413)
                raw.extend(chunk)
    except TimeoutError:
        raise ComparisonError("The upload did not finish in time. Please retry.", 408) from None
    worker = getattr(request.app.state, "upload_worker", None)
    if worker is not None:
        return await run_in_threadpool(prepare_upload, bytes(raw), filename, worker=worker)
    return await run_in_threadpool(prepare_upload, bytes(raw), filename)


def _start_upload() -> None:
    if not UPLOAD_WORKERS.acquire(blocking=False):
        raise ComparisonError("Uploads are busy. Please retry shortly.", 503)


@app.post("/api/datasets", status_code=201)
async def upload(
    request: Request, filename: str = Query(min_length=1, max_length=255),
    scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database),
):
    _start_upload()
    try:
        prepared = await _read_upload(request, filename)
        try:
            return await run_in_threadpool(lambda: _publish_upload(engine, scope, prepared, prepared_frame(prepared, False)))
        finally:
            prepared.directory.cleanup()
    finally:
        UPLOAD_WORKERS.release()


@app.post("/api/uploads", status_code=201)
async def review_upload(
    request: Request, filename: str = Query(min_length=1, max_length=255), scope: CallerScope = Depends(caller),
    engine: Engine = Depends(local_database),
):
    _start_upload()
    try:
        prepared = await _read_upload(request, filename)
        if not scope.owner:
            try:
                if not await run_in_threadpool(_scope_active, engine, scope):
                    raise GuestWorkspaceEnded()
            except Exception:
                prepared.directory.cleanup()
                raise
        return stage_upload(scope.key, prepared)
    finally:
        UPLOAD_WORKERS.release()


class UploadChoice(BaseModel):
    clean: bool


@app.post("/api/uploads/{token}/publish", status_code=201)
def publish_upload(token: UUID, choice: UploadChoice, scope: CallerScope = Depends(caller),
                   engine: Engine = Depends(local_database)):
    _start_upload()
    try:
        return publish_stage(scope.key, token, choice.clean,
                             lambda prepared, frame: _publish_upload(engine, scope, prepared, frame))
    finally:
        UPLOAD_WORKERS.release()


@app.delete("/api/uploads/{token}", status_code=204)
def cancel_upload(token: UUID, scope: CallerScope = Depends(caller)):
    discard_upload(scope.key, token)


@app.delete("/api/datasets/{version}", status_code=204)
def remove(version: int, scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    source = _dataset(scope, version, include_expired=True)
    try:
        delete_dataset(source["slug"], owner=scope.owner, session_id=scope.session_id, remove_metadata=False)
    except PermissionError as exc:
        raise ComparisonError(_STALE_DATA, 404) from exc
    chat_receipts.revoke(version)
    if scope.owner:
        portfolio_history.revoke_version(engine, version)


@app.post("/api/comparisons", response_model=ComparisonResult)
def compare(submission: ComparisonSubmission, scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    specification = CompareRequest.model_validate(submission.model_dump(exclude={"run_id"}))
    return run_comparison(engine, scope, submission.run_id, request=specification)


@app.post("/api/follow-up", response_model=ComparisonResult)
def follow_up(submission: FollowUpSubmission, scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    return run_comparison(engine, scope, submission.run_id, previous_run=submission.previous_run)


@app.get("/api/results/{run_id}/download")
def export(run_id: UUID, scope: CallerScope = Depends(caller), engine: Engine = Depends(local_database)):
    result = load_result(engine, scope, run_id)
    columns = ["group", "actual", "target", "difference", "unit"]
    rows = ((row.group, row.actual, row.target, row.difference, result.unit) for row in result.groups)
    return Response(csv_bytes(columns, rows), media_type="text/csv", headers={
        "Content-Disposition": 'attachment; filename="comparison.csv"',
    })


@app.get("/")
def index():
    path = _DIST / "index.html"
    if not path.is_file():
        return JSONResponse({"detail": "Build the frontend before opening the workspace."}, status_code=503)
    return FileResponse(path)


app.mount("/assets", StaticFiles(directory=_DIST / "assets", check_dir=False), name="assets")
