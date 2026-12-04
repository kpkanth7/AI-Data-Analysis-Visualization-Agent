import os
import re
import json
from contextlib import contextmanager, nullcontext
from functools import lru_cache

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import Column, MetaData, Table, create_engine, text
from sqlalchemy.engine import Connection, URL, make_url
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import DropTable

load_dotenv()

GUEST_DATASET_MAX_AGE_HOURS = 24

def get_db_url() -> str:
    url = os.getenv("DATABASE_URL", "")
    if not url:
        try:
            import streamlit as st
            url = st.secrets.get("DATABASE_URL", "")
        except Exception:
            url = ""
    return url or "postgresql://pradhyumnakasula@localhost:5432/data_analyst"


@lru_cache(maxsize=1)
def get_engine():
    return create_engine(normalize_db_url(get_db_url()), poolclass=NullPool)


def normalize_db_url(url: str) -> URL:
    """Use the installed psycopg2 driver unless a driver was explicitly chosen.

    SQLAlchemy 2.1 changed the default for bare PostgreSQL URLs to psycopg 3.
    Keep the URL object intact so encoded credentials/options are not lost.
    """
    parsed = make_url(url)
    if parsed.drivername in {"postgresql", "postgres"}:
        return parsed.set(drivername="postgresql+psycopg2")
    return parsed


@contextmanager
def get_connection():
    engine = get_engine()
    with engine.connect() as conn:
        yield conn


@contextmanager
def get_read_connection():
    with get_connection() as connection:
        connection.exec_driver_sql("SET TRANSACTION READ ONLY")
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        connection.exec_driver_sql("SET LOCAL search_path = pg_catalog")
        yield connection


def catalog_relation(dataset: dict) -> Table:
    """Build a relation from a dataset row already resolved in the caller's catalog."""
    columns = dataset.get("columns_json") or []
    if isinstance(columns, str):
        columns = json.loads(columns)
    return Table(dataset["slug"], MetaData(), *(Column(item["name"]) for item in columns), schema="public")


def slugify(name: str) -> str:
    name = re.sub(r"\.(csv|xlsx|xls)$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"[^a-zA-Z0-9]+", "_", name)
    name = name[:63].strip("_").lower()
    if not name:
        name = "dataset"
    if name[0].isdigit():
        name = "t_" + name[:61]
    return name


def list_datasets_from_db(
    include_owner_only: bool = False,
    session_id: str | None = None,
    *,
    guest_max_age_hours: int | None = None,
) -> list[dict]:
    """
    include_owner_only=True  → owner is logged in, show demo + owner-uploaded datasets
    session_id               → guest session id, show demo + that session's uploads
    """
    with get_connection() as conn:
        if include_owner_only:
            # Owner sees demo + all owner-uploaded (not guest-session datasets)
            result = conn.execute(text("""
                SELECT id, name, slug, row_count, columns_json, is_demo, owner_only, session_id,
                       profile_json -> 'analysis_definition' AS analysis_definition
                FROM datasets
                WHERE is_demo = TRUE OR (owner_only = TRUE AND session_id IS NULL)
                ORDER BY is_demo DESC, uploaded_at DESC
            """))
        elif session_id:
            # Guest sees demo + their session uploads
            result = conn.execute(text("""
                SELECT id, name, slug, row_count, columns_json, is_demo, owner_only, session_id,
                       profile_json -> 'analysis_definition' AS analysis_definition
                FROM datasets
                WHERE is_demo = TRUE OR (owner_only = FALSE AND session_id = :sid
                    AND (CAST(:max_age_hours AS integer) IS NULL
                        OR uploaded_at > now() - INTERVAL '1 hour' * :max_age_hours))
                ORDER BY is_demo DESC, uploaded_at DESC
            """), {"sid": session_id, "max_age_hours": guest_max_age_hours})
        else:
            # No auth, no session — only demo
            result = conn.execute(text("""
                SELECT id, name, slug, row_count, columns_json, is_demo, owner_only, session_id,
                       profile_json -> 'analysis_definition' AS analysis_definition
                FROM datasets
                WHERE is_demo = TRUE
                ORDER BY uploaded_at DESC
            """))
        return [dict(r._mapping) for r in result.fetchall()]


def register_dataset(
    name: str,
    slug: str,
    df: pd.DataFrame,
    profile: dict,
    is_demo: bool = False,
    owner_only: bool = False,
    session_id: str | None = None,
    *,
    connection: Connection | None = None,
) -> None:
    columns_json = json.dumps([
        {"name": col, "dtype": str(df[col].dtype)} for col in df.columns
    ])
    profile_json = json.dumps(profile)
    insert_row = """
        INSERT INTO datasets (name, slug, row_count, columns_json, profile_json, is_demo, owner_only, session_id)
        VALUES (:name, :slug, :row_count, CAST(:columns_json AS jsonb), CAST(:profile_json AS jsonb),
                :is_demo, :owner_only, :session_id)
    """
    if connection is None:
        # The bootstrap loader can refresh its existing catalog entries.
        insert_row += """
            ON CONFLICT (slug) DO UPDATE SET
                row_count = EXCLUDED.row_count,
                columns_json = EXCLUDED.columns_json,
                profile_json = EXCLUDED.profile_json,
                owner_only = EXCLUDED.owner_only,
                session_id = EXCLUDED.session_id
        """
    with (nullcontext(connection) if connection is not None else get_engine().begin()) as conn:
        conn.execute(text(insert_row), {
            "name": name,
            "slug": slug,
            "row_count": len(df),
            "columns_json": columns_json,
            "profile_json": profile_json,
            "is_demo": is_demo,
            "owner_only": owner_only,
            "session_id": session_id,
        })


def delete_dataset(
    slug: str, *, owner: bool = False, session_id: str | None = None, remove_metadata: bool = True,
) -> None:
    """Remove dataset record, drop its PostgreSQL table, and purge Chroma entries."""
    if slug in {"datasets", "guest_usage", "comparison_runs"} or not (owner or session_id):
        raise PermissionError("This dataset cannot be deleted in this session.")
    with get_engine().begin() as conn:
        row = conn.execute(text("""
            DELETE FROM public.datasets
            WHERE slug = :slug AND is_demo = false
              AND ((:owner AND owner_only = true AND session_id IS NULL)
                   OR (NOT :owner AND owner_only = false AND session_id = :session_id))
            RETURNING columns_json
        """), {"slug": slug, "owner": owner, "session_id": session_id}).one_or_none()
        if row is None:
            raise PermissionError("This dataset cannot be deleted in this session.")
        conn.execute(DropTable(Table(slug, MetaData(), schema="public"), if_exists=True))
    cols = row[0] or []
    if isinstance(cols, str):
        cols = json.loads(cols)
    columns = [c["name"] for c in cols if isinstance(c, dict) and "name" in c]
    # Purge Chroma — failures here are non-fatal
    if columns and remove_metadata:
        try:
            from db.vector_store import remove_dataset_from_chroma
            remove_dataset_from_chroma(slug, columns)
        except Exception:
            pass


def delete_guest_session_datasets(session_id: str) -> None:
    """Clean up all datasets belonging to a guest session."""
    with get_connection() as conn:
        result = conn.execute(
            text("SELECT slug FROM datasets WHERE session_id = :sid"),
            {"sid": session_id},
        )
        slugs = [r[0] for r in result.fetchall()]
    for slug in slugs:
        try:
            delete_dataset(slug, session_id=session_id)
        except Exception:
            pass


def cleanup_old_guest_datasets(max_age_hours: int = 24) -> None:
    """Remove guest datasets older than max_age_hours. Run at app startup."""
    with get_connection() as conn:
        result = conn.execute(text("""
            SELECT slug, session_id FROM datasets
            WHERE session_id IS NOT NULL
              AND is_demo = FALSE
              AND owner_only = FALSE
              AND uploaded_at < NOW() - INTERVAL '1 hour' * :hours
        """), {"hours": max_age_hours})
        datasets = result.fetchall()
    for slug, session_id in datasets:
        try:
            delete_dataset(slug, session_id=session_id)
        except Exception:
            pass


def table_exists(slug: str) -> bool:
    with get_connection() as conn:
        result = conn.execute(text(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = :slug)"
        ), {"slug": slug})
        return result.scalar()


# ── Guest usage tracking ──────────────────────────────────────────────────────

def ensure_guest_usage_table() -> None:
    with get_connection() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS guest_usage (
                ip_hash     TEXT NOT NULL,
                usage_date  DATE NOT NULL DEFAULT (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::DATE,
                queries     INTEGER NOT NULL DEFAULT 0,
                uploads     INTEGER NOT NULL DEFAULT 0,
                upload_bytes BIGINT NOT NULL DEFAULT 0,
                PRIMARY KEY (ip_hash, usage_date)
            )
        """))
        conn.commit()


def get_guest_usage(ip_hash: str) -> dict:
    with get_connection() as conn:
        result = conn.execute(text("""
            SELECT queries, uploads, upload_bytes
            FROM guest_usage
            WHERE ip_hash = :h AND usage_date = (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::DATE
        """), {"h": ip_hash})
        row = result.fetchone()
        if row:
            return {"queries": row[0], "uploads": row[1], "upload_bytes": row[2]}
        return {"queries": 0, "uploads": 0, "upload_bytes": 0}


def reserve_guest_query(ip_hash: str, query_limit: int, *, connection: Connection | None = None) -> bool:
    if query_limit < 1:
        return False
    with (nullcontext(connection) if connection is not None else get_engine().begin()) as conn:
        admitted = conn.execute(text("""
            INSERT INTO public.guest_usage (ip_hash, usage_date, queries)
            VALUES (:h, (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::DATE, 1)
            ON CONFLICT (ip_hash, usage_date) DO UPDATE
            SET queries = guest_usage.queries + 1
            WHERE guest_usage.queries < :limit
            RETURNING true
        """), {"h": ip_hash, "limit": query_limit}).scalar_one_or_none()
        return admitted is True


def reserve_guest_upload(
    ip_hash: str, file_bytes: int, upload_limit: int, byte_limit: int, *, connection: Connection | None = None,
) -> bool:
    if upload_limit < 1 or not 0 <= file_bytes <= byte_limit:
        return False
    with (nullcontext(connection) if connection is not None else get_engine().begin()) as conn:
        admitted = conn.execute(text("""
            INSERT INTO public.guest_usage (ip_hash, usage_date, uploads, upload_bytes)
            VALUES (:h, (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::DATE, 1, :b)
            ON CONFLICT (ip_hash, usage_date) DO UPDATE
            SET uploads = guest_usage.uploads + 1,
                upload_bytes = guest_usage.upload_bytes + :b
            WHERE guest_usage.uploads < :uploads AND guest_usage.upload_bytes + :b <= :bytes
            RETURNING true
        """), {"h": ip_hash, "b": file_bytes, "uploads": upload_limit, "bytes": byte_limit}).scalar_one_or_none()
        return admitted is True
