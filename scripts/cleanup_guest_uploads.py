"""Preview or remove expired guest uploads from local PostgreSQL."""

import argparse
import json
import os
from time import sleep

from sqlalchemy import MetaData, Table, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError, SQLAlchemyError
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import DropTable

from db.postgres import GUEST_DATASET_MAX_AGE_HOURS, normalize_db_url


# React stores a SHA-256 workspace ID and generates a UUID table name.
# The Streamlit reference has a separate cleanup path for its UUID sessions.
_EXPIRED_UPLOAD = """
    is_demo = false AND owner_only = false
    AND session_id ~ '^[0-9a-f]{{64}}$'
    AND slug ~ '^d_[0-9a-f]{{32}}$'
    AND (
        uploaded_at <= now() - INTERVAL '1 hour' * :age_hours
        OR EXISTS (
            SELECT 1 FROM public.portfolio_guest_workspaces AS workspace
            WHERE workspace.workspace_key = datasets.session_id
              AND (workspace.revoked_at IS NOT NULL OR workspace.expires_at <= statement_timestamp())
            {workspace_lock}
        )
    )
"""
_DEFERRED_ERRORS = {"55P03", "57014", "40P01"}  # Lock timeout, statement timeout, or deadlock.
_MAX_BATCH = 50
_SWEEP_INTERVAL_SECONDS = 5 * 60


def cleanup_batch(engine: Engine, *, limit: int, apply: bool = False) -> dict:
    if not 1 <= limit <= _MAX_BATCH:
        raise ValueError(f"Batch size must be between 1 and {_MAX_BATCH}.")
    parameters = {"age_hours": GUEST_DATASET_MAX_AGE_HOURS}
    with engine.begin() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        connection.exec_driver_sql("SET LOCAL search_path = pg_catalog")
        candidates = connection.execute(text(f"""
            SELECT id, slug FROM public.datasets WHERE {_EXPIRED_UPLOAD.format(workspace_lock="")}
            ORDER BY uploaded_at, id LIMIT :limit
        """), {**parameters, "limit": limit + 1}).all()

    batch = candidates[:limit]
    report = {
        "mode": "apply" if apply else "preview", "candidates": len(batch),
        "more_candidates": len(candidates) > limit, "deleted": 0, "skipped": 0, "deferred": 0, "failed": 0,
    }
    if apply:
        with engine.begin() as connection:
            connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
            connection.execute(text("""
                WITH expired AS (
                    SELECT workspace_key FROM public.portfolio_guest_workspaces
                    WHERE expires_at <= statement_timestamp() AND chat_memory <> '[]'::jsonb
                    ORDER BY expires_at LIMIT :limit FOR UPDATE SKIP LOCKED
                )
                UPDATE public.portfolio_guest_workspaces w SET chat_memory = '[]'::jsonb
                FROM expired WHERE w.workspace_key = expired.workspace_key
            """), {"limit": limit})
        for dataset in batch:
            try:
                with engine.begin() as connection:
                    connection.exec_driver_sql("SET LOCAL lock_timeout = '250ms'")
                    connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
                    connection.exec_driver_sql("SET LOCAL search_path = pg_catalog")
                    slug = connection.scalar(text(f"""
                        DELETE FROM public.datasets
                        WHERE id = :id AND slug = :slug AND {_EXPIRED_UPLOAD.format(workspace_lock="FOR SHARE")}
                        RETURNING slug
                    """), {**parameters, "id": dataset.id, "slug": dataset.slug})
                    if slug is not None:
                        connection.execute(DropTable(Table(slug, MetaData(), schema="public"), if_exists=True))
            except DBAPIError as error:
                sqlstate = getattr(error.orig, "sqlstate", None) or getattr(error.orig, "pgcode", None)
                report["deferred" if sqlstate in _DEFERRED_ERRORS else "failed"] += 1
            else:
                report["deleted" if slug is not None else "skipped"] += 1
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20, help=f"Maximum uploads to process, from 1 to {_MAX_BATCH}.")
    parser.add_argument("--apply", action="store_true", help="Delete the selected expired upload tables and catalog rows.")
    parser.add_argument("--watch", action="store_true", help="Run now and every five minutes while this process is running.")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= _MAX_BATCH:
        parser.error(f"--limit must be between 1 and {_MAX_BATCH}.")
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        parser.error("Set DATABASE_URL to the intended local PostgreSQL database.")

    try:
        url = normalize_db_url(database_url)
        host = url.query.get("host", url.host)
        local_host = isinstance(host, str) and (
            host in {"localhost", "127.0.0.1", "::1"} or host.startswith(("/tmp/", "/private/tmp/"))
        )
        if url.get_backend_name() != "postgresql" or not local_host or set(url.query) - {"host", "port"}:
            parser.error("This command requires a local PostgreSQL database.")
        engine = create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 5}, hide_parameters=True)
    except (SQLAlchemyError, ImportError) as error:
        print(json.dumps({"error": type(error).__name__}))
        return 1

    try:
        while True:
            try:
                report = cleanup_batch(engine, limit=args.limit, apply=args.apply)
            except SQLAlchemyError as error:
                print(json.dumps({"error": type(error).__name__}), flush=True)
                status = 1
            else:
                print(json.dumps(report), flush=True)
                status = int(report["failed"] > 0)
            if not args.watch:
                return status
            sleep(_SWEEP_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        return 0
    finally:
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
