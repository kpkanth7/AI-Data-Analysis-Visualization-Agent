#!/usr/bin/env python3
"""One-time setup: create catalog tables, load demo datasets.

Works against any Postgres connection string set in DATABASE_URL (local, Supabase, Neon, etc).
Does NOT issue CREATE DATABASE — assumes the database already exists.
"""
import os
import argparse
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
from core.guest_workspaces import GUEST_IDLE_MINUTES
from db.postgres import normalize_db_url

load_dotenv()

DB_URL = os.getenv("DATABASE_URL", "")
if not DB_URL:
    raise SystemExit(
        "DATABASE_URL is not set. Add it to .env (local) or your Streamlit Cloud secrets."
    )
DB_URL = normalize_db_url(DB_URL)


def create_tables():
    engine = create_engine(DB_URL, poolclass=NullPool)
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS datasets (
                id SERIAL PRIMARY KEY,
                name VARCHAR(255) NOT NULL,
                slug VARCHAR(63) NOT NULL UNIQUE,
                row_count INTEGER,
                columns_json JSONB,
                profile_json JSONB,
                uploaded_at TIMESTAMP DEFAULT NOW(),
                is_demo BOOLEAN DEFAULT FALSE,
                owner_only BOOLEAN DEFAULT FALSE,
                session_id TEXT
            )
        """))
        # Backfill columns for older DBs that already have the table
        for col_sql in (
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS owner_only BOOLEAN DEFAULT FALSE",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS session_id TEXT",
        ):
            try:
                conn.execute(text(col_sql))
            except Exception:
                pass

        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS guest_usage (
                ip_hash      TEXT NOT NULL,
                usage_date   DATE NOT NULL DEFAULT (CURRENT_TIMESTAMP AT TIME ZONE 'UTC')::DATE,
                queries      INTEGER NOT NULL DEFAULT 0,
                uploads      INTEGER NOT NULL DEFAULT 0,
                upload_bytes BIGINT  NOT NULL DEFAULT 0,
                PRIMARY KEY (ip_hash, usage_date)
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS public.comparison_runs (
                caller_scope TEXT NOT NULL,
                run_id UUID NOT NULL,
                request_hash CHAR(64) NOT NULL,
                actual_version INTEGER NOT NULL REFERENCES public.datasets(id) ON DELETE CASCADE,
                target_version INTEGER NOT NULL REFERENCES public.datasets(id) ON DELETE CASCADE,
                result JSONB,
                PRIMARY KEY (caller_scope, run_id)
            )
        """))
        conn.execute(text("CREATE INDEX IF NOT EXISTS comparison_runs_actual_idx ON public.comparison_runs(actual_version)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS comparison_runs_target_idx ON public.comparison_runs(target_version)"))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS public.portfolio_owner_sessions (
                token_hash CHAR(64) PRIMARY KEY,
                expires_at TIMESTAMPTZ NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS public.portfolio_guest_workspaces (
                workspace_key CHAR(64) PRIMARY KEY,
                quota_id CHAR(64) NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                expires_at TIMESTAMPTZ NOT NULL,
                revoked_at TIMESTAMPTZ
            )
        """))
        conn.execute(text("ALTER TABLE public.portfolio_guest_workspaces ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ"))
        conn.execute(text("""
            UPDATE public.portfolio_guest_workspaces
            SET expires_at = created_at + INTERVAL '1 minute' * :minutes WHERE expires_at IS NULL
        """), {"minutes": GUEST_IDLE_MINUTES})
        conn.execute(text("ALTER TABLE public.portfolio_guest_workspaces ALTER COLUMN expires_at SET NOT NULL"))
        conn.execute(text("""
            ALTER TABLE public.portfolio_guest_workspaces
            ADD COLUMN IF NOT EXISTS chat_memory JSONB NOT NULL DEFAULT '[]'::jsonb
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS public.portfolio_conversations (
                id UUID PRIMARY KEY,
                title TEXT NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS public.portfolio_chat_turns (
                position BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                turn_id UUID NOT NULL UNIQUE,
                conversation_id UUID NOT NULL REFERENCES public.portfolio_conversations(id) ON DELETE CASCADE,
                dataset_id INTEGER REFERENCES public.datasets(id) ON DELETE SET NULL,
                question TEXT NOT NULL,
                result JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
        """))
        conn.execute(text("ALTER TABLE public.portfolio_chat_turns ALTER COLUMN dataset_id DROP NOT NULL"))
        conn.execute(text("""
            ALTER TABLE public.portfolio_chat_turns ADD COLUMN IF NOT EXISTS answer_number INTEGER
        """))
        conn.execute(text("""
            WITH numbered AS (
                SELECT turn_id, row_number() OVER (PARTITION BY conversation_id ORDER BY position) AS number
                FROM public.portfolio_chat_turns
                WHERE result IS NOT NULL AND result->>'cancelled' IS DISTINCT FROM 'true'
            )
            UPDATE public.portfolio_chat_turns t SET answer_number = numbered.number
            FROM numbered WHERE t.turn_id = numbered.turn_id AND t.answer_number IS NULL
        """))
        conn.execute(text("""
            CREATE UNIQUE INDEX IF NOT EXISTS portfolio_chat_answer_number_idx
            ON public.portfolio_chat_turns(conversation_id, answer_number)
        """))
        conn.execute(text("""
            DO $$ BEGIN
                IF EXISTS (
                    SELECT FROM pg_constraint
                    WHERE conrelid = 'public.portfolio_chat_turns'::regclass
                      AND conname = 'portfolio_chat_turns_dataset_id_fkey' AND confdeltype = 'c'
                ) THEN
                    ALTER TABLE public.portfolio_chat_turns DROP CONSTRAINT portfolio_chat_turns_dataset_id_fkey;
                    ALTER TABLE public.portfolio_chat_turns ADD CONSTRAINT portfolio_chat_turns_dataset_id_fkey
                        FOREIGN KEY (dataset_id) REFERENCES public.datasets(id) ON DELETE SET NULL;
                END IF;
            END $$;
        """))
        conn.execute(text("CREATE INDEX IF NOT EXISTS portfolio_turns_conversation_idx ON public.portfolio_chat_turns(conversation_id, position)"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS portfolio_turns_dataset_idx ON public.portfolio_chat_turns(dataset_id)"))
        conn.commit()
    print("Tables ready.")
    engine.dispose()


def load_demo_data(*, index_metadata: bool = True):
    from db.postgres import slugify, register_dataset
    from core.dataset_profiler import profile_dataframe
    try:
        from db.vector_store import index_dataset_in_chroma
        _chroma_ok = True
    except Exception:
        _chroma_ok = False

    demo_dir = Path("data/demo")
    if not demo_dir.exists():
        print("No data/demo directory — skipping demo load.")
        return

    for csv_file in demo_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_file)
            for col in df.columns:
                if "date" in col.lower() or "time" in col.lower():
                    try:
                        df[col] = pd.to_datetime(df[col])
                    except Exception:
                        pass
            slug = slugify(csv_file.name)
            profile = profile_dataframe(df)
            engine = create_engine(DB_URL, poolclass=NullPool)
            df.to_sql(slug, engine, if_exists="replace", index=False)
            engine.dispose()
            register_dataset(csv_file.name, slug, df, profile, is_demo=True)
            if _chroma_ok and index_metadata:
                try:
                    index_dataset_in_chroma(slug, df.columns.tolist(), profile)
                except Exception as e:
                    print(f"  (Chroma index skipped for {slug}: {e})")
            print(f"Loaded demo: {csv_file.name} -> '{slug}' ({len(df)} rows)")
        except Exception as e:
            print(f"Failed to load {csv_file.name}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema-only", action="store_true", help="Create app tables without loading bundled demos.")
    parser.add_argument("--skip-vector-index", action="store_true", help="Load demos into PostgreSQL without embeddings.")
    options = parser.parse_args()
    create_tables()
    if not options.schema_only:
        load_demo_data(index_metadata=not options.skip_vector_index)
    print("\nSetup complete. Run: streamlit run app.py")
