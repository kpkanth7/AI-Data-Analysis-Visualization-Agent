import pytest
import json
from unittest.mock import patch
import pandas as pd


def test_list_datasets_tool_returns_table_info():
    with patch("agent.tools.list_datasets_from_db") as mock_db:
        mock_db.return_value = [{
            "name": "sales.csv",
            "slug": "sales",
            "row_count": 100,
            "columns_json": [{"name": "revenue", "dtype": "float64"}],
            "is_demo": False,
        }]
        from agent.tools import list_datasets
        result = list_datasets.invoke({"dummy": ""})
        assert "sales" in result
        assert "revenue" in result


def test_list_datasets_empty():
    with patch("agent.tools.list_datasets_from_db") as mock_db:
        mock_db.return_value = []
        from agent.tools import list_datasets
        result = list_datasets.invoke({"dummy": ""})
        assert "No datasets" in result


def test_compute_stats_returns_json():
    mock_df = pd.DataFrame({"revenue": [100.0, 200.0, 300.0]})
    with patch("agent.tools.get_read_connection"), \
         patch("agent.tools.pd.read_sql", return_value=mock_df), \
         patch("agent.tools._accessible_datasets", return_value=[{
             "slug": "sales", "columns_json": [{"name": "revenue"}],
         }]):
        from agent.tools import compute_stats
        result = compute_stats.invoke({"table": "sales", "column": "revenue", "metrics": ["sum", "avg"]})
        parsed = json.loads(result)
        assert parsed["stats"]["sum"] == pytest.approx(600.0)
        assert parsed["stats"]["avg"] == pytest.approx(200.0)


def test_raw_sql_is_unavailable_to_agent():
    from agent.tools import ALL_TOOLS

    assert "query_sql" not in {tool.name for tool in ALL_TOOLS}


def test_model_budget_blocks_provider_call_when_limits_are_exhausted(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from agent import agent

    attempts = []

    def reserve(key, limit):
        attempts.append((key, limit))
        return len(attempts) == 1

    monkeypatch.setattr(agent, "reserve_guest_query", reserve)
    budget = agent.ModelBudget()
    model = FakeListChatModel(responses=["first", "second"], callbacks=[budget], cache=False)
    assert model.invoke("synthetic question").content == "first"
    with pytest.raises(agent.ModelBudgetExceeded, match="daily model-call limit"):
        model.invoke("synthetic follow-up")
    assert model.i == 1
    assert attempts == [(agent._MODEL_USAGE_KEY, 100)] * 2

    monkeypatch.setattr(agent, "_MAX_MODEL_CALLS_PER_RUN", 0)
    with pytest.raises(agent.ModelBudgetExceeded, match="analysis reached"):
        FakeListChatModel(responses=["unused"], callbacks=[agent.ModelBudget()], cache=False).invoke("synthetic")
    assert len(attempts) == 2


def test_create_visualization_returns_config():
    from agent.tools import create_visualization
    data = [{"date": "2024-01", "revenue": 100}]
    result = create_visualization.invoke({
        "chart_type": "line",
        "data": data,
        "x": "date",
        "y": "revenue",
        "title": "Test Chart",
    })
    parsed = json.loads(result)
    assert parsed["chart_type"] == "line"
    assert parsed["x"] == "date"


def test_save_session_creates_file(tmp_path):
    """save_session moved to core/session_manager. Verify it saves a JSON file."""
    from core.session_manager import save_session
    history = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
    ]
    import os, pathlib
    # Redirect SESSIONS_DIR to tmp_path
    import core.session_manager as sm
    orig_dir = sm.SESSIONS_DIR
    sm.SESSIONS_DIR = pathlib.Path(tmp_path)
    try:
        path = save_session(history, label="test")
        assert os.path.exists(path)
        data = json.loads(open(path).read())
        assert len(data["messages"]) == 2
    finally:
        sm.SESSIONS_DIR = orig_dir


def test_session_saves_keep_both_exchanges_and_legacy_labels(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from core import session_manager

    monkeypatch.setattr(session_manager, "SESSIONS_DIR", tmp_path)
    (tmp_path / "20260101_000000_old_label.json").write_text('{"messages": []}')
    with ThreadPoolExecutor(max_workers=2) as executor:
        paths = list(executor.map(
            lambda message: session_manager.save_session([{"role": "user", "content": message}], label="same"),
            ["first", "second"],
        ))
    assert len(set(paths)) == 2
    assert {session_manager.load_session(path)["messages"][0]["content"] for path in paths} == {"first", "second"}
    assert sorted(item["label"] for item in session_manager.list_sessions()) == ["old label", "same", "same"]
    assert len(list(tmp_path.iterdir())) == 3
