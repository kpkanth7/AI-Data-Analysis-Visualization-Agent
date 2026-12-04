"""Current supported journey with synthetic rows and mocked external services.

This is a component/AppTest baseline, not live model, DB, or browser coverage.
"""
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import openpyxl
import pandas as pd
from streamlit.testing.v1 import AppTest

from agent import tools
from agent.schema import AnalysisOutput
from core import dataset_profiler
from core.cleaning_wizard import run_cleaning_plan
from core.exporter import cleaned_csv_bytes, cleaned_excel_bytes
from ui import auth, chat, data_tab, explorer, topbar
from ui import cleaning_wizard_ui as wizard


APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


def test_upload_clean_query_inspect_export(monkeypatch, fake_st):
    upload = io.BytesIO(
        b"region,amount,order_date\nNorth,10,2026-01-02\nNorth,10,2026-01-02\nSouth,20,2026-01-03\n"
    )
    upload.name = "synthetic_sales.csv"
    monkeypatch.setattr(wizard, "st", fake_st)
    monkeypatch.setattr(auth, "st", fake_st)
    fake_st.session_state["is_owner"] = True
    wizard.start_wizard(upload)
    state = fake_st.session_state["_cleaning"]
    assert len(state["df_original"]) == 3
    assert dataset_profiler.profile_dataframe(state["df"])["amount"]["mean"] == 40 / 3

    state["plan"] = {"duplicates": "keep_first", "types": {"order_date": "keep"}}
    state["df"] = run_cleaning_plan(state["df_original"], state["plan"])
    assert state["df"]["amount"].tolist() == [10, 20]
    # Preview's existing clean-only downloads must not ingest anything.
    columns = []
    def make_columns(spec, **kwargs):
        result = [MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]
        for col in result:
            col.button.return_value = False
        columns.extend(result)
        return result
    fake_st.columns.side_effect = make_columns
    fake_st.checkbox.return_value = False
    ingest = MagicMock(return_value="synthetic_sales")
    monkeypatch.setattr(wizard, "ingest_dataframe", ingest)
    wizard._step_preview(state)
    downloads = [call for col in columns for call in col.download_button.call_args_list]
    assert len(downloads) == 2
    assert {call.kwargs["mime"] for call in downloads} == {
        "text/csv", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
    ingest.assert_not_called()

    writes, registered = [], MagicMock()
    engine = MagicMock()
    monkeypatch.setattr(dataset_profiler, "get_engine", lambda: engine)
    monkeypatch.setattr(pd.DataFrame, "to_sql", lambda df, name, engine, **kw: writes.append(df.copy()))
    monkeypatch.setattr(dataset_profiler, "register_dataset", registered)
    monkeypatch.setattr(dataset_profiler, "index_dataset_in_chroma", MagicMock())
    monkeypatch.setattr(wizard, "ingest_dataframe", dataset_profiler.ingest_dataframe)
    wizard._step_commit(state)
    assert len(writes) == 1
    pd.testing.assert_frame_equal(writes[0], state["df"])
    assert registered.call_args.kwargs == {
        "is_demo": False, "owner_only": True, "session_id": None,
        "connection": engine.begin.return_value.__enter__.return_value,
    }
    assert "_cleaning" not in fake_st.session_state

    rows = state["df"].to_dict(orient="records")
    slug = registered.call_args.args[1]
    connection = MagicMock()
    connection.return_value.__enter__.return_value.execute.return_value.mappings.return_value = rows
    monkeypatch.setattr(tools, "get_read_connection", connection)
    monkeypatch.setattr(tools, "list_datasets_from_db", lambda **kwargs: [{
        "slug": slug, "columns_json": [{"name": col} for col in state["df"].columns],
    }])
    result = json.loads(tools.read_dataset.invoke({"table": slug}))
    connection.return_value.__enter__.return_value.execute.assert_called_once()
    assert result["all_rows"] == rows and result["truncated"] is False
    monkeypatch.setattr(chat, "st", fake_st)
    chat._render_result(AnalysisOutput(answer="Synthetic answer", data_preview=rows), "flow", {})
    pd.testing.assert_frame_equal(fake_st.dataframe.call_args.args[0], state["df"].reset_index(drop=True))

    csv = pd.read_csv(io.BytesIO(cleaned_csv_bytes(state["df"])))
    pd.testing.assert_frame_equal(csv, state["df"].reset_index(drop=True))
    workbook = openpyxl.load_workbook(io.BytesIO(cleaned_excel_bytes(
        state["df"], state["df_original"], state["plan"], state["filename"],
    )))
    assert list(workbook["Cleaned Data"].values) == [
        ("region", "amount", "order_date"), ("North", 10, "2026-01-02"), ("South", 20, "2026-01-03"),
    ]
    assert json.loads(workbook["Cleaning Plan"]["A1"].value) == state["plan"]


def test_empty_guest_app_renders_without_external_services(monkeypatch):
    cleanup = MagicMock()
    monkeypatch.setattr(topbar, "cleanup_old_guest_datasets", cleanup)
    monkeypatch.setattr(auth, "get_guest_limits", lambda: {
        "queries_remaining": 10, "uploads_remaining": 5, "can_query": True, "can_upload": True,
    })
    monkeypatch.setattr(data_tab, "list_datasets_from_db", lambda **kwargs: [])
    monkeypatch.setattr(explorer, "list_datasets_from_db", lambda **kwargs: [])
    monkeypatch.setattr(chat, "list_datasets_from_db", lambda **kwargs: [])
    app = AppTest.from_file(str(APP_PATH)).run(timeout=15)
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["📁 Data", "🔍 Explorer", "💬 Chat", "📜 History"]
    assert len(app.get("file_uploader")) == 1
    assert len(app.chat_input) == 1
    assert app.session_state["is_owner"] is False
    cleanup.assert_called_once_with(max_age_hours=24)
