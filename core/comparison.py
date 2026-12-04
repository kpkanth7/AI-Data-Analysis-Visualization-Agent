"""Deterministic comparison of uploaded datasets at one row per group."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import Numeric, Text, cast, func, select, text
from sqlalchemy.engine import Connection, Engine

from core.rate_limiter import GUEST_QUERY_LIMIT
from core.guest_workspaces import is_active
from db.postgres import GUEST_DATASET_MAX_AGE_HOURS, catalog_relation, reserve_guest_query

MAX_ROWS = 50_000
MAX_GROUPS = 100
ColumnName = Annotated[str, StringConstraints(min_length=1, max_length=63)]


class ComparisonError(ValueError):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


class GuestWorkspaceEnded(ComparisonError):
    def __init__(self):
        super().__init__("This guest workspace has ended. Open a fresh workspace.", 404)


@dataclass(frozen=True)
class CallerScope:
    session_id: str
    owner: bool = False
    quota_id: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("A caller session is required.")

    @property
    def key(self) -> str:
        role = "owner" if self.owner else "guest"
        return f"{role}:{self.session_id}"

    @property
    def quota_key(self) -> str:
        return f"guest:{self.quota_id}" if self.quota_id is not None else self.key


class SourceSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = Field(gt=0)
    group: ColumnName
    measure: ColumnName


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actual: SourceSelection
    target: SourceSelection
    unit: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20)]


class SourceEvidence(SourceSelection):
    name: str
    rows: int


class GroupResult(BaseModel):
    group: str
    actual: Decimal
    target: Decimal
    difference: Decimal


class ComparisonResult(BaseModel):
    run_id: UUID
    operation: Literal["compare", "largest_gap"]
    actual_source: SourceEvidence
    target_source: SourceEvidence
    unit: str
    groups: list[GroupResult]
    actual_total: Decimal
    target_total: Decimal
    difference_total: Decimal
    answer: str


def _set_limits(connection: Connection) -> None:
    connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
    connection.exec_driver_sql("SET LOCAL search_path = pg_catalog")


def _sources(connection: Connection, scope: CallerScope, actual: int, target: int) -> dict:
    rows = connection.execute(text("""
        SELECT id, name, slug, row_count, columns_json
        FROM public.datasets
        WHERE id IN (:actual, :target) AND is_demo = false
          AND ((:owner AND owner_only = true AND session_id IS NULL) OR
               (NOT :owner AND owner_only = false AND session_id = :session_id
                AND uploaded_at > now() - INTERVAL '1 hour' * :max_age_hours))
        ORDER BY id FOR SHARE
    """), {"actual": actual, "target": target, "owner": scope.owner, "session_id": scope.session_id,
           "max_age_hours": GUEST_DATASET_MAX_AGE_HOURS}).mappings()
    sources = {row["id"]: row for row in rows}
    if actual not in sources or target not in sources:
        raise ComparisonError("A source dataset is unavailable in this workspace.", 404)
    return sources


def _grouped_source(source: dict, selection: SourceSelection):
    if not source["row_count"] or source["row_count"] > MAX_ROWS:
        raise ComparisonError(f"Choose a dataset with 1 to {MAX_ROWS:,} rows.")
    columns = {column["name"]: column["dtype"] for column in source["columns_json"]}
    if selection.group not in columns or selection.measure not in columns:
        raise ComparisonError("Choose a group and a measure from each dataset.")
    dtype = columns[selection.measure]
    if not is_numeric_dtype(dtype) or is_bool_dtype(dtype) or is_complex_dtype(dtype):
        raise ComparisonError("Both measure columns must contain numbers.")
    relation = catalog_relation(source)
    group = cast(relation.c[selection.group], Text)
    measure = relation.c[selection.measure]
    return select(
        group.label("group"),
        func.count().label("rows"),
        func.count(measure).label("values"),
        func.sum(cast(measure, Numeric)).label("total"),
    ).group_by(group).subquery()


def _compare(connection: Connection, run_id: UUID, request: CompareRequest, sources: dict) -> ComparisonResult:
    actual_source = sources[request.actual.version]
    target_source = sources[request.target.version]
    actual = _grouped_source(actual_source, request.actual)
    target = _grouped_source(target_source, request.target)
    group = func.coalesce(actual.c.group, target.c.group)
    query = select(
        group.label("group"), actual.c.rows.label("actual_rows"), target.c.rows.label("target_rows"),
        actual.c["values"].label("actual_values"), target.c["values"].label("target_values"),
        actual.c.total.label("actual"), target.c.total.label("target"),
    ).select_from(actual.join(target, actual.c.group == target.c.group, full=True)).order_by(group).limit(MAX_GROUPS + 1)
    rows = connection.execute(query).mappings().all()
    if not rows or len(rows) > MAX_GROUPS:
        raise ComparisonError(f"Choose a grouping with 1 to {MAX_GROUPS} distinct values.")
    if any(row["target_rows"] is not None and row["target_rows"] != 1 for row in rows):
        raise ComparisonError("Targets must have one row per group. Extra target rows can inflate totals.")

    groups = []
    for row in rows:
        if not row["group"] or not row["group"].strip() or len(row["group"]) > 200:
            raise ComparisonError("Group keys must be nonblank and at most 200 characters.")
        if row["actual_rows"] is None or row["target_rows"] is None:
            raise ComparisonError("Every group needs both actuals and a target. Check that the group values match.")
        if (row["actual_rows"] != row["actual_values"] or row["target_rows"] != row["target_values"]
                or not row["actual"].is_finite() or not row["target"].is_finite()):
            raise ComparisonError("Remove missing or non-finite values from both measure columns before comparing.")
        groups.append(GroupResult(
            group=row["group"], actual=row["actual"], target=row["target"], difference=row["actual"] - row["target"],
        ))
    actual_total = sum(item.actual for item in groups)
    target_total = sum(item.target for item in groups)
    difference = actual_total - target_total
    return ComparisonResult(
        run_id=run_id, operation="compare",
        actual_source=SourceEvidence(**request.actual.model_dump(), name=actual_source["name"], rows=actual_source["row_count"]),
        target_source=SourceEvidence(**request.target.model_dump(), name=target_source["name"], rows=target_source["row_count"]),
        groups=groups, unit=request.unit, actual_total=actual_total, target_total=target_total, difference_total=difference,
        answer=f"Actuals minus targets total {format(difference.normalize(), ',f')} {request.unit} across {len(groups)} groups.",
    )


def _saved_result(connection: Connection, scope: CallerScope, run_id: UUID) -> ComparisonResult:
    saved = connection.execute(text("""
        SELECT result FROM public.comparison_runs WHERE caller_scope = :scope AND run_id = :run_id
    """), {"scope": scope.key, "run_id": run_id}).scalar_one_or_none()
    if saved is None:
        raise ComparisonError("This result is unavailable in this workspace.", 404)
    result = ComparisonResult.model_validate(saved)
    _sources(connection, scope, result.actual_source.version, result.target_source.version)
    return result


def load_result(engine: Engine, scope: CallerScope, run_id: UUID) -> ComparisonResult:
    with engine.begin() as connection:
        _set_limits(connection)
        return _saved_result(connection, scope, run_id)


def run_comparison(
    engine: Engine, scope: CallerScope, run_id: UUID, *,
    request: CompareRequest | None = None, previous_run: UUID | None = None,
) -> ComparisonResult:
    """Commit receipt, admission and verified rows together for each scoped run."""
    if (request is None) == (previous_run is None):
        raise ValueError("Provide one comparison or one prior result.")
    if request and request.actual.version == request.target.version:
        raise ComparisonError("Select two different datasets.")

    with engine.begin() as connection:
        _set_limits(connection)
        if request is not None:
            payload = request.model_dump_json()
            actual, target = request.actual.version, request.target.version
            sources = _sources(connection, scope, actual, target)
        else:
            previous = _saved_result(connection, scope, previous_run)
            payload = f"largest_gap:{previous_run}"
            actual, target = previous.actual_source.version, previous.target_source.version
        params = {
            "scope": scope.key, "run_id": run_id, "digest": hashlib.sha256(payload.encode()).hexdigest(),
            "actual": actual, "target": target,
        }
        claimed = connection.execute(text("""
            INSERT INTO public.comparison_runs (caller_scope, run_id, request_hash, actual_version, target_version)
            VALUES (:scope, :run_id, :digest, :actual, :target)
            ON CONFLICT (caller_scope, run_id) DO NOTHING RETURNING run_id
        """), params).scalar_one_or_none()
        if claimed is None:
            saved = connection.execute(text("""
                SELECT request_hash, result FROM public.comparison_runs
                WHERE caller_scope = :scope AND run_id = :run_id
            """), params).one()
            if saved.request_hash != params["digest"]:
                raise ComparisonError("This request ID belongs to a different question.", 409)
            return ComparisonResult.model_validate(saved.result)
        if not scope.owner and not reserve_guest_query(scope.quota_key, GUEST_QUERY_LIMIT, connection=connection):
            raise ComparisonError("This workspace has reached its daily question limit.", 429)
        if request is not None:
            result = _compare(connection, run_id, request, sources)
        else:
            highest = max(previous.groups, key=lambda item: item.difference).difference
            groups = ", ".join(item.group for item in previous.groups if item.difference == highest)
            answer = (
                f"{groups} exceeded target by {format(highest.normalize(), ',f')} {previous.unit}."
                if highest > 0 else "No group exceeded its target."
            )
            result = previous.model_copy(update={"run_id": run_id, "operation": "largest_gap", "answer": answer})
        if scope.quota_id is not None and not is_active(connection, scope.session_id, scope.quota_id, lock=True):
            raise GuestWorkspaceEnded()
        connection.execute(text("""
            UPDATE public.comparison_runs SET result = CAST(:result AS jsonb)
            WHERE caller_scope = :scope AND run_id = :run_id
        """), {**params, "result": json.dumps(result.model_dump(mode="json"))})
        return result
