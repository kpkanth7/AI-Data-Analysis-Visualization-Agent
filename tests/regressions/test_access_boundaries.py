"""Desired safety contracts, not assertions that vulnerabilities should persist.

Known gaps use strict xfail limited to AssertionError. Run with --runxfail to
see the failing acceptance assertions. SQL and file sinks are always mocked.
"""
from unittest.mock import MagicMock, mock_open

import pandas as pd
import pytest

from agent import tools
from agent.schema import AnalysisOutput, SubQueryResult
from core import dataset_profiler
from db import vector_store
from ui import auth, chat, cleaning_wizard_ui


@pytest.mark.parametrize("table,columns", [
    ("owner_private", None),
    ("guest_b_sales", None),
    ("guest_a_sales JOIN guest_b_sales USING (id)", None),
    ("guest_a_sales", ["unknown_column"]),
])
def test_unauthorized_dataset_reads_never_open_connection(monkeypatch, guest_catalog, table, columns):
    connection = MagicMock()
    monkeypatch.setattr(tools, "get_read_connection", connection)
    result = tools.read_dataset.invoke({"table": table, "columns": columns})
    assert result.startswith("Access denied:")
    connection.assert_not_called()


def test_raw_sql_export_is_unavailable_to_the_agent():
    assert "export_data" not in {tool.name for tool in tools.ALL_TOOLS}


def test_guarded_stats_reject_foreign_table(monkeypatch, guest_catalog):
    read = MagicMock()
    monkeypatch.setattr(pd, "read_sql", read)
    result = tools.compute_stats.invoke({"table": "guest_b_sales", "column": "amount"})
    assert result.startswith("Access denied:")
    read.assert_not_called()
    guest_catalog.assert_called_once_with(include_owner_only=False, session_id="guest_a")


@pytest.mark.parametrize("filename", ["sales.csv", "datasets.csv", "guest_usage.csv", "titanic.csv"])
def test_duplicate_filenames_do_not_replace_existing_data(monkeypatch, filename):
    writes = []
    engine = MagicMock()
    monkeypatch.setattr(dataset_profiler, "get_engine", lambda: engine)
    monkeypatch.setattr(pd.DataFrame, "to_sql", lambda df, name, engine, **kw: writes.append((name, kw)))
    monkeypatch.setattr(dataset_profiler, "register_dataset", MagicMock())
    monkeypatch.setattr(dataset_profiler, "index_dataset_in_chroma", MagicMock())
    for sid in ("guest_a", "guest_b"):
        dataset_profiler.ingest_dataframe(pd.DataFrame({"id": [1]}), filename, session_id=sid)
    assert writes[0][0] != writes[1][0], "Different workspaces selected the same physical table"
    assert all(name not in {"datasets", "guest_usage", "titanic"} for name, _ in writes)
    assert all(options["if_exists"] == "fail" for _, options in writes)


def test_foreign_metadata_is_not_returned(monkeypatch, guest_catalog):
    collection = MagicMock()
    collection.count.return_value = 1
    collection.query.return_value = {
        "documents": [["FOREIGN_CANARY column: salary"]],
        "metadatas": [[{"table": "guest_b_payroll", "column": "salary"}]],
    }
    monkeypatch.setattr(vector_store, "_get_collection", lambda: collection)
    result = tools.search_metadata_tool.invoke({"query": "salary"})
    assert "FOREIGN_CANARY" not in result
    collection.query.assert_not_called()


def test_metadata_search_uses_authorized_catalog(guest_catalog):
    guest_catalog.return_value[0]["columns_json"] = [{"name": "Net_amount", "dtype": "int64"}]
    result = tools.search_metadata_tool.invoke({"query": "amount"})
    assert result == "table: guest_a_sales, column: Net_amount, type: int64"
    guest_catalog.assert_called_once_with(include_owner_only=False, session_id="guest_a")


def test_model_expression_tool_is_unavailable():
    assert "query_pandas" not in {tool.name for tool in tools.ALL_TOOLS}


@pytest.mark.parametrize("path", ["/synthetic/unregistered.xlsx", "../../synthetic.xlsx"])
@pytest.mark.parametrize("multi", [False, True], ids=["single", "subquery"])
def test_unregistered_artifact_is_not_opened(monkeypatch, fake_st, path, multi):
    file_open = mock_open(read_data=b"SYNTHETIC_ONLY")
    monkeypatch.setattr(chat, "st", fake_st)
    monkeypatch.setattr(chat, "open", file_open, raising=False)
    analysis = AnalysisOutput(answer="Synthetic result", export_path=None if multi else path)
    if multi:
        analysis.sub_results = [SubQueryResult(index=1, question="Q", answer="A", export_path=path)]
    chat._render_result(analysis, "fixture", {})
    assert "export_path" not in analysis.model_dump()
    if multi:
        assert "export_path" not in analysis.sub_results[0].model_dump()
    file_open.assert_not_called()
    fake_st.download_button.assert_not_called()


def test_signout_discards_owner_results(monkeypatch, fake_st):
    monkeypatch.setattr(auth, "st", fake_st)
    monkeypatch.setattr(auth, "auto_save_if_nonempty", MagicMock())
    fake_st.session_state.update({
        "is_owner": True, "chat_history": [{"role": "assistant", "content": "OWNER_CANARY"}],
        "lc_history": ["OWNER_CANARY"], "chart_store": {"owner": "OWNER_CANARY"},
        "_cleaning": {"step": "commit"}, "_pdf_cache_1": b"OWNER_CANARY",
    })
    auth.switch_to_guest()
    assert not auth.is_owner()
    assert not fake_st.session_state.get("chat_history")
    assert not fake_st.session_state.get("lc_history")
    assert not fake_st.session_state.get("chart_store")
    assert not fake_st.session_state.get("_cleaning")
    assert "_pdf_cache_1" not in fake_st.session_state


def test_guest_cannot_commit_stale_owner_wizard(monkeypatch, fake_st):
    monkeypatch.setattr(auth, "st", fake_st)
    monkeypatch.setattr(cleaning_wizard_ui, "st", fake_st)
    ingest = MagicMock(return_value="synthetic")
    monkeypatch.setattr(cleaning_wizard_ui, "ingest_dataframe", ingest)
    state = {"df": pd.DataFrame({"id": [1]}), "filename": "synthetic.csv"}
    cleaning_wizard_ui._step_commit(state)
    ingest.assert_not_called()


def test_usage_outage_denies_new_query(monkeypatch, fake_st):
    monkeypatch.setattr(auth, "st", fake_st)
    fake_st.session_state["_fallback_queries"] = 100
    monkeypatch.setattr(auth, "get_guest_limits", MagicMock(side_effect=RuntimeError("synthetic outage")))
    assert auth.can_query() is False
