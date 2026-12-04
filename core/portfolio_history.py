"""Durable local owner transcripts. The API checks owner identity before use."""

import json
from concurrent.futures import CancelledError
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.engine import Engine

from core.comparison import ComparisonError

_OWNER_TURN_LEASE = timedelta(minutes=2)
_PAGE_SIZE = 100
_VISIBLE = """
    t.answer_number IS NOT NULL AND t.result->>'revoked' IS DISTINCT FROM 'true' AND NOT EXISTS (
        SELECT FROM jsonb_array_elements_text(COALESCE(
            t.result->'source_versions',
            jsonb_build_array(t.result->'source'->'version', t.result->'linked_source'->'version')
        )) AS source(version)
        WHERE source.version IS NOT NULL
          AND NOT EXISTS (SELECT FROM public.datasets d WHERE d.id = source.version::int
                          AND (d.is_demo OR (d.owner_only AND d.session_id IS NULL)))
    )
"""
_TURN = "t.turn_id AS id, t.answer_number, t.dataset_id, t.question, t.result"


def list_conversations(engine: Engine) -> list[dict]:
    with engine.connect() as connection:
        return [dict(row) for row in connection.execute(text(f"""
            SELECT c.id, left((array_agg(t.question ORDER BY t.answer_number))[1], 90) AS title,
                   max(t.created_at) AS updated_at, count(*) AS turns
            FROM public.portfolio_conversations c
            JOIN public.portfolio_chat_turns t ON c.id = t.conversation_id
            WHERE {_VISIBLE}
            GROUP BY c.id ORDER BY updated_at DESC, c.id LIMIT 50
        """)).mappings()]


def memory_turns(engine: Engine, conversation_id: UUID, count: int, addressed: set[int]) -> tuple[int, list[dict]]:
    with engine.connect() as connection:
        rows = connection.execute(text(f"""
            WITH boundary AS (
                SELECT COALESCE(max(answer_number), 0) AS latest
                FROM public.portfolio_chat_turns WHERE conversation_id = :conversation
            )
            SELECT latest, turn.*
            FROM boundary LEFT JOIN LATERAL (
                SELECT {_TURN} FROM public.portfolio_chat_turns t
                WHERE t.conversation_id = :conversation AND {_VISIBLE}
                  AND (t.answer_number > latest - :count OR t.answer_number = ANY(:addressed))
                ORDER BY t.answer_number
            ) AS turn ON true
        """), {"conversation": conversation_id, "count": count, "addressed": sorted(addressed)}).mappings().all()
    return rows[0]["latest"], [dict(row) for row in rows if row["id"] is not None]


def conversation_state(engine: Engine, conversation_id: UUID, before: int | None = None) -> dict:
    with engine.connect() as connection:
        pending = None
        if before is None:
            pending = connection.scalar(text("""
                SELECT turn_id FROM public.portfolio_chat_turns
                WHERE conversation_id = :conversation AND result IS NULL AND created_at > now() - :lease
                ORDER BY position DESC LIMIT 1
            """), {"conversation": conversation_id, "lease": _OWNER_TURN_LEASE})
        rows = connection.execute(text(f"""
            SELECT t.turn_id AS id, t.answer_number, t.dataset_id, t.question,
                   t.result || jsonb_build_object('answer_number', t.answer_number) AS result
            FROM public.portfolio_chat_turns t
            WHERE t.conversation_id = :conversation AND {_VISIBLE}
              AND (CAST(:before AS integer) IS NULL OR t.answer_number < :before)
            ORDER BY t.answer_number DESC LIMIT :limit
        """), {"conversation": conversation_id, "before": before, "limit": _PAGE_SIZE + 1}).mappings().all()
    turns = [dict(row) for row in reversed(rows[:_PAGE_SIZE])]
    state = {"turns": turns, "pending": pending is not None}
    if pending is not None:
        state["pending_turn_id"] = pending
    if len(rows) > _PAGE_SIZE:
        state["next_before"] = turns[0]["answer_number"]
    return state


def claim_turn(engine: Engine, conversation_id: UUID, turn_id: UUID, dataset_id: int | None,
               question: str) -> tuple[dict | None, datetime | None]:
    """Return the saved result or the timestamp identifying the current attempt."""
    parameters = {"conversation": conversation_id, "turn": turn_id, "dataset": dataset_id,
                  "question": question, "lease": _OWNER_TURN_LEASE}
    with engine.begin() as connection:
        connection.execute(text("""
            INSERT INTO public.portfolio_conversations (id, title)
            VALUES (:conversation, left(:question, 90)) ON CONFLICT DO NOTHING
        """), parameters)
        claimed_at = connection.execute(text("""
            INSERT INTO public.portfolio_chat_turns AS existing (turn_id, conversation_id, dataset_id, question)
            VALUES (:turn, :conversation, :dataset, :question)
            ON CONFLICT (turn_id) DO UPDATE SET created_at = now()
            WHERE existing.result IS NULL AND existing.created_at <= now() - :lease
              AND existing.conversation_id = EXCLUDED.conversation_id
              AND existing.dataset_id IS NOT DISTINCT FROM EXCLUDED.dataset_id
              AND existing.question = EXCLUDED.question
            RETURNING created_at
        """), parameters).scalar_one_or_none()
        if claimed_at is not None:
            return None, claimed_at
        existing = connection.execute(text("""
            SELECT conversation_id, dataset_id, question, result, answer_number
            FROM public.portfolio_chat_turns WHERE turn_id = :turn
        """), parameters).one()
        if (existing.result or {}).get("revoked"):
            raise ComparisonError("That earlier answer is unavailable.", 404)
        if (existing.conversation_id, existing.dataset_id, existing.question) != (conversation_id, dataset_id, question):
            raise ComparisonError("This message ID is already in use.", 409)
        if existing.result is None:
            raise ComparisonError("This question is still running. Refresh History shortly.", 409)
        if existing.result.get("cancelled"):
            raise CancelledError
        return {**existing.result, "answer_number": existing.answer_number}, None


def complete_turn(engine: Engine, turn_id: UUID, claimed_at: datetime, result: dict) -> int:
    with engine.begin() as connection:
        connection.execute(text("""
            SELECT c.id FROM public.portfolio_conversations c
            JOIN public.portfolio_chat_turns t ON t.conversation_id = c.id
            WHERE t.turn_id = :turn FOR UPDATE OF c
        """), {"turn": turn_id})
        number = connection.scalar(text("""
            UPDATE public.portfolio_chat_turns t
            SET result = CAST(:result AS jsonb), answer_number = (
                SELECT COALESCE(max(answer_number), 0) + 1 FROM public.portfolio_chat_turns
                WHERE conversation_id = t.conversation_id
            )
            WHERE t.turn_id = :turn AND t.created_at = :claimed_at AND t.result IS NULL
            RETURNING t.answer_number
        """), {"result": json.dumps(result, default=str), "turn": turn_id, "claimed_at": claimed_at})
        if number is None:
            existing = connection.execute(text("SELECT result FROM public.portfolio_chat_turns WHERE turn_id = :turn"),
                                          {"turn": turn_id}).one_or_none()
            if existing:
                if (existing.result or {}).get("cancelled"):
                    raise CancelledError
                raise ComparisonError("A newer attempt took over this question. Refresh History.", 409)
            raise ComparisonError("The source dataset is no longer available.", 404)
        return number


def abandon_turn(engine: Engine, turn_id: UUID, claimed_at: datetime) -> None:
    with engine.begin() as connection:
        connection.execute(text("""
            DELETE FROM public.portfolio_chat_turns
            WHERE turn_id = :turn AND created_at = :claimed_at AND result IS NULL
        """), {"turn": turn_id, "claimed_at": claimed_at})


def load_turn(engine: Engine, turn_id: UUID) -> dict | None:
    with engine.connect() as connection:
        return connection.scalar(text("""
            SELECT t.result FROM public.portfolio_chat_turns t
            WHERE t.turn_id = :turn AND t.answer_number IS NOT NULL
              AND t.result->>'revoked' IS DISTINCT FROM 'true'
        """), {"turn": turn_id})


def cancel_turn(engine: Engine, conversation_id: UUID, turn_id: UUID) -> None:
    parameters = {"conversation": conversation_id, "turn": turn_id}
    with engine.begin() as connection:
        updated = connection.execute(text("""
            UPDATE public.portfolio_chat_turns SET result = '{"cancelled": true}'::jsonb
            WHERE turn_id = :turn AND conversation_id = :conversation AND result IS NULL
        """), parameters)
        if updated.rowcount:
            return
        existing = connection.execute(text("""
            SELECT result FROM public.portfolio_chat_turns WHERE turn_id = :turn AND conversation_id = :conversation
        """), parameters).one_or_none()
        if existing is None:
            raise ComparisonError("This question is unavailable in this chat.", 404)
        if not (existing.result or {}).get("cancelled"):
            raise ComparisonError("This question has already finished.", 409)


def is_cancelled(engine: Engine, turn_id: UUID, claimed_at: datetime) -> bool:
    with engine.connect() as connection:
        active = connection.scalar(text("""
            SELECT true FROM public.portfolio_chat_turns
            WHERE turn_id = :turn AND created_at = :claimed_at AND result IS NULL
        """), {"turn": turn_id, "claimed_at": claimed_at})
        return active is not True


def revoke_version(engine: Engine, version: int) -> None:
    with engine.begin() as connection:
        connection.execute(text("""
            UPDATE public.portfolio_chat_turns
            SET result = '{"revoked": true}'::jsonb, question = '', dataset_id = NULL
            WHERE result->'source_versions' @> jsonb_build_array(CAST(:version AS integer))
               OR result->'source'->>'version' = CAST(:version AS text)
               OR result->'linked_source'->>'version' = CAST(:version AS text)
        """), {"version": version})
