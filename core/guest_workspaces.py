"""Durable revocation for temporary guest workspaces."""

import hashlib
import json
from datetime import datetime
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from db.postgres import GUEST_DATASET_MAX_AGE_HOURS

GUEST_IDLE_MINUTES = 30
CHAT_MEMORY_TURNS = 10


def workspace_key(handle: str) -> str:
    return hashlib.sha256(handle.encode()).hexdigest()


def open_workspace(engine: Engine, quota_id: str, previous: str | None) -> tuple[str, str, str | None, datetime]:
    handle = uuid4().hex + uuid4().hex
    key = workspace_key(handle)
    with engine.begin() as connection:
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        retired = None
        if previous:
            retired = connection.scalar(text("""
                UPDATE public.portfolio_guest_workspaces SET revoked_at = now(), chat_memory = '[]'::jsonb
                WHERE workspace_key = :key AND quota_id = :quota AND revoked_at IS NULL
                RETURNING workspace_key
            """), {"key": workspace_key(previous), "quota": quota_id})
        expires = connection.execute(text("""
            INSERT INTO public.portfolio_guest_workspaces (workspace_key, quota_id, expires_at)
            VALUES (:key, :quota, now() + INTERVAL '1 minute' * :idle_minutes)
            RETURNING expires_at
        """), {"key": key, "quota": quota_id, "idle_minutes": GUEST_IDLE_MINUTES}).scalar_one()
    return handle, key, retired, expires


def expires_at(connection: Connection, key: str, quota_id: str, *, lock: bool = False) -> datetime | None:
    lock_clause = "FOR SHARE" if lock else ""
    return connection.scalar(text(f"""
        SELECT expires_at FROM public.portfolio_guest_workspaces
        WHERE workspace_key = :key AND quota_id = :quota AND revoked_at IS NULL
          AND expires_at > statement_timestamp()
        {lock_clause}
    """), {"key": key, "quota": quota_id})


def is_active(connection: Connection, key: str, quota_id: str, *, lock: bool = False) -> bool:
    return expires_at(connection, key, quota_id, lock=lock) is not None


def record_activity(engine: Engine, key: str, quota_id: str) -> datetime | None:
    with engine.begin() as connection:
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        return connection.scalar(text("""
            UPDATE public.portfolio_guest_workspaces
            SET expires_at = GREATEST(expires_at, LEAST(
                statement_timestamp() + INTERVAL '1 minute' * :idle_minutes,
                created_at + INTERVAL '1 hour' * :max_hours
            ))
            WHERE workspace_key = :key AND quota_id = :quota AND revoked_at IS NULL
              AND expires_at > statement_timestamp()
            RETURNING expires_at
        """), {"key": key, "quota": quota_id, "idle_minutes": GUEST_IDLE_MINUTES,
               "max_hours": GUEST_DATASET_MAX_AGE_HOURS})


def chat_turns(engine: Engine, key: str, quota_id: str | None) -> list[dict]:
    with engine.connect() as connection:
        return connection.scalar(text("""
            SELECT chat_memory FROM public.portfolio_guest_workspaces
            WHERE workspace_key = :key AND quota_id = :quota AND revoked_at IS NULL
              AND expires_at > statement_timestamp()
        """), {"key": key, "quota": quota_id}) or []


def record_chat(engine: Engine, key: str, quota_id: str | None, turn_id: str, result: dict) -> int | None:
    with engine.begin() as connection:
        connection.exec_driver_sql("SET LOCAL statement_timeout = '3s'")
        scope = {"key": key, "quota": quota_id}
        turns = connection.scalar(text("""
            SELECT chat_memory FROM public.portfolio_guest_workspaces
            WHERE workspace_key = :key AND quota_id = :quota AND revoked_at IS NULL
              AND expires_at > statement_timestamp()
            FOR UPDATE
        """), scope)
        if turns is None:
            return None
        for turn in turns:
            if turn["id"] == turn_id:
                turn["result"] = result
                number = turn["answer_number"]
                break
        else:
            number = turns[-1]["answer_number"] + 1 if turns else 1
            turns.append({"id": turn_id, "answer_number": number, "result": result})
        connection.execute(text("""
            UPDATE public.portfolio_guest_workspaces SET chat_memory = CAST(:turns AS jsonb)
            WHERE workspace_key = :key AND quota_id = :quota
        """), {**scope, "turns": json.dumps(turns[-CHAT_MEMORY_TURNS:])})
        return number
