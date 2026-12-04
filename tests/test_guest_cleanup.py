import json
from uuid import uuid4

import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from core import guest_workspaces
from core.comparison import CallerScope, CompareRequest, run_comparison
from core.dataset_profiler import ingest_dataframe
from scripts import cleanup_guest_uploads
from scripts.cleanup_guest_uploads import main


def test_cleanup_previews_and_deletes_only_expired_guest_uploads(postgres_owner, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", postgres_owner.url.render_as_string(hide_password=False))
    from scripts import setup_db

    monkeypatch.setattr(setup_db, "DB_URL", postgres_owner.url)
    setup_db.create_tables()
    capsys.readouterr()
    workspace = CallerScope("a" * 64)
    other = CallerScope("b" * 64)
    frame = pd.DataFrame({"region": ["North", "South"], "amount": [3, 7]})

    with postgres_owner.begin() as connection:
        def seed(name, *, age=0, **scope):
            slug = ingest_dataframe(frame, name, connection=connection, index_metadata=False, **scope)
            version = connection.scalar(text("""
                UPDATE public.datasets SET uploaded_at = now() - INTERVAL '1 hour' * :age
                WHERE slug = :slug RETURNING id
            """), {"slug": slug, "age": age})
            return slug, version

        busy = seed("busy.csv", age=72, session_id=workspace.session_id)
        expired = seed("expired.csv", age=48, session_id=other.session_id)
        fresh = seed("fresh.csv", session_id=workspace.session_id)
        demo = seed("demo.csv", age=72, is_demo=True)
        owner = seed("owner.csv", age=72, owner_only=True)
        legacy = seed("streamlit.csv", age=72, session_id="d" * 32)
        connection.exec_driver_sql("CREATE TABLE public.unmanaged_sample (value integer)")
        connection.execute(text("""
            INSERT INTO public.datasets (name, slug, session_id, uploaded_at)
            VALUES ('unmanaged', 'unmanaged_sample', :scope, now() - interval '72 hours')
        """), {"scope": workspace.session_id})
        # Prepare a real comparison while both its sources are visible.
        connection.execute(text("UPDATE public.datasets SET uploaded_at = now() WHERE id = :id"), {"id": busy[1]})

    run_id = uuid4()
    query = CompareRequest(
        actual={"version": busy[1], "group": "region", "measure": "amount"},
        target={"version": fresh[1], "group": "region", "measure": "amount"},
        unit="USD",
    )
    run_comparison(postgres_owner, workspace, run_id, request=query)
    with postgres_owner.begin() as connection:
        connection.execute(text("""
            UPDATE public.datasets SET uploaded_at = now() - interval '72 hours' WHERE id = :id
        """), {"id": busy[1]})

    def command(*args):
        assert main(list(args)) == 0
        return json.loads(capsys.readouterr().out)

    assert command("--limit", "1") == {
        "mode": "preview", "candidates": 1, "more_candidates": True,
        "deleted": 0, "skipped": 0, "deferred": 0, "failed": 0,
    }
    with postgres_owner.begin() as reader:
        locked_table = reader.dialect.identifier_preparer.quote(busy[0])
        reader.exec_driver_sql(f"LOCK TABLE public.{locked_table} IN ACCESS SHARE MODE")
        partial = command("--apply", "--limit", "2")
        assert partial["deleted"] == partial["deferred"] == 1
        assert partial["failed"] == 0
        assert reader.scalar(text("SELECT id FROM public.datasets WHERE id = :id"), {"id": busy[1]}) == busy[1]
        assert reader.scalar(text("SELECT to_regclass(:table)"), {"table": f"public.{expired[0]}"}) is None
        assert reader.scalar(text("SELECT run_id FROM public.comparison_runs WHERE run_id = :run"),
                             {"run": run_id}) == run_id

    assert command("--apply", "--limit", "1")["deleted"] == 1
    assert command("--apply")["candidates"] == 0
    with postgres_owner.connect() as connection:
        assert connection.scalar(text("SELECT to_regclass(:table)"), {"table": f"public.{busy[0]}"}) is None
        assert connection.scalar(text("SELECT run_id FROM public.comparison_runs WHERE run_id = :run"),
                                 {"run": run_id}) is None
        assert connection.scalar(text("SELECT queries FROM public.guest_usage WHERE ip_hash = :scope"),
                                 {"scope": workspace.key}) == 1
        for slug, version in (fresh, demo, owner, legacy):
            assert connection.scalar(text("SELECT id FROM public.datasets WHERE id = :id"), {"id": version}) == version
            assert connection.scalar(text("SELECT to_regclass(:table)"), {"table": f"public.{slug}"})
        assert connection.scalar(text("SELECT to_regclass('public.unmanaged_sample')"))


def test_cleanup_rejects_remote_database_without_printing_credentials(monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:disposable-secret@example.invalid/test")
    with pytest.raises(SystemExit) as denied:
        main(["--apply"])
    assert denied.value.code == 2
    output = capsys.readouterr()
    assert "requires a local PostgreSQL database" in output.err
    assert "disposable-secret" not in output.out + output.err


def test_scheduled_sweeps_defer_a_busy_workspace_and_retry(postgres_owner, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", postgres_owner.url.render_as_string(hide_password=False))
    from scripts import setup_db

    monkeypatch.setattr(setup_db, "DB_URL", postgres_owner.url)
    setup_db.create_tables()
    capsys.readouterr()
    _, key, _, _ = guest_workspaces.open_workspace(postgres_owner, "e" * 64, None)
    assert guest_workspaces.record_chat(postgres_owner, key, "e" * 64, str(uuid4()), {"sections": [{}]}) == 1
    with postgres_owner.begin() as connection:
        slug = ingest_dataframe(pd.DataFrame({"amount": [7]}), "idle-batch.csv", connection=connection,
                                session_id=key, index_metadata=False)
        connection.execute(text("""
            UPDATE public.portfolio_guest_workspaces SET expires_at = now() - interval '1 second'
            WHERE workspace_key = :key
        """), {"key": key})

    cleanup_batch = cleanup_guest_uploads.cleanup_batch
    # A renewal that has updated an otherwise expired row must resolve before deletion.
    with postgres_owner.begin() as writer:
        writer.execute(text("""
            UPDATE public.portfolio_guest_workspaces SET expires_at = now() + interval '30 minutes'
            WHERE workspace_key = :key
        """), {"key": key})
        assert cleanup_batch(postgres_owner, limit=20, apply=True)["deferred"] == 1
    assert cleanup_batch(postgres_owner, limit=20, apply=True)["candidates"] == 0
    with postgres_owner.begin() as connection:
        connection.execute(text("""
            UPDATE public.portfolio_guest_workspaces SET expires_at = now() - interval '1 second'
            WHERE workspace_key = :key
        """), {"key": key})

    waits = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            raise KeyboardInterrupt

    def swept(*args, **kwargs):
        if not waits:
            raise SQLAlchemyError("synthetic outage")
        return cleanup_batch(*args, **kwargs)

    monkeypatch.setattr(cleanup_guest_uploads, "sleep", wait)
    monkeypatch.setattr(cleanup_guest_uploads, "cleanup_batch", swept)
    assert main(["--apply", "--watch"]) == 0
    outage, applied, replay = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert waits == [300, 300, 300]
    assert outage == {"error": "SQLAlchemyError"}
    assert applied["deleted"] == 1 and replay["candidates"] == 0
    with postgres_owner.connect() as connection:
        assert connection.scalar(text("SELECT to_regclass(:table)"), {"table": f"public.{slug}"}) is None
        assert connection.scalar(text("""
            SELECT chat_memory FROM public.portfolio_guest_workspaces WHERE workspace_key = :key
        """), {"key": key}) == []
