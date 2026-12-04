"""Synthetic output/cleaning contracts for open audit findings."""
import io
from unittest.mock import MagicMock

import openpyxl
import pandas as pd
import pytest

from core.cleaning_wizard import apply_nulls, apply_types, run_cleaning_plan
from core.exporter import cleaned_csv_bytes, cleaned_excel_bytes, export_to_excel
from core.pdf_export import dataframe_to_csv
from ui import cleaning_wizard_ui as wizard, history
from ui.charts import build_chart


def test_excel_keeps_formula_like_data_literal(tmp_path):
    df = pd.DataFrame({"=label": ["=1+1", "#N/A"], "amount": [-2.5, 1.25]})
    wb = openpyxl.load_workbook(io.BytesIO(cleaned_excel_bytes(df, df, {}, "=synthetic.csv")))
    explorer = openpyxl.load_workbook(export_to_excel(df, str(tmp_path / "explorer.xlsx")))
    for sheet in (wb["Cleaned Data"], explorer["Data"]):
        assert [cell.value for cell in sheet["A"]] == ["=label", "=1+1", "#N/A"]
        assert [cell.data_type for cell in sheet["A"]] == ["s", "s", "s"]
        assert sheet["B2"].value == -2.5
    assert wb["Cleaning Report"]["B2"].value == "=synthetic.csv"
    assert wb["Cleaning Report"]["B2"].data_type == "s"


def test_csv_neutralizes_formula_like_text():
    labels = ["=1+1", "+1+1", "@SUM(1,1)", "-1+1", "  =1+1", "\tlabel"]
    literal = "Line one\rLine two"
    df = pd.DataFrame({"=label": [*labels, literal], "amount": [-2.5] * (len(labels) + 1)})
    for payload in (cleaned_csv_bytes(df), dataframe_to_csv(df.to_dict("records"))):
        loaded = pd.read_csv(io.BytesIO(payload))
        assert loaded["'=label"].tolist() == [*("'" + label for label in labels), literal]
        assert loaded["amount"].tolist() == [-2.5] * len(df)


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_history_renders_message_html_as_content(monkeypatch, fake_st, role):
    marker = "<strong>SYNTHETIC_LITERAL</strong>"
    monkeypatch.setattr(history, "st", fake_st)
    monkeypatch.setattr(history, "is_owner", lambda: True)
    monkeypatch.setattr(history, "list_sessions", lambda: [{
        "label": "Synthetic", "ts_display": "Fixture", "message_count": 1,
        "filename": "synthetic.json", "path": "unused.json",
        "data": {"messages": [{"role": role, "content": marker}]},
    }])
    # A real delete action is never clicked by this renderer test.
    columns = [MagicMock(), MagicMock()]
    columns[1].button.return_value = False
    fake_st.columns.side_effect = None
    fake_st.columns.return_value = columns
    history.render_history_tab()
    calls = fake_st.markdown.call_args_list
    assert any("SYNTHETIC_LITERAL" in str(call.args) for call in calls)
    assert not any(marker in str(call.args) and call.kwargs.get("unsafe_allow_html") for call in calls)


def test_cleaning_replay_matches_wizard_preview():
    original = pd.DataFrame({"x": ["1", "bad", None]})
    plan = {"nulls": {"x": {"action": "fill_mode"}}, "types": {"x": "numeric"}}
    preview = apply_types(apply_nulls(original, plan["nulls"]), plan["types"])
    replay = run_cleaning_plan(original, plan)
    pd.testing.assert_frame_equal(preview, replay)


def test_back_then_skip_restores_original_rows(monkeypatch, fake_st):
    monkeypatch.setattr(wizard, "st", fake_st)
    original = pd.DataFrame({"x": [1, 1, 2]})
    state = {"step": "duplicates", "df_original": original.copy(), "df": original.copy(), "plan": {}}
    fake_st.session_state["_cleaning"] = state
    back_button, next_button = MagicMock(), MagicMock()
    back_button.button.return_value = False
    next_button.button.return_value = True
    fake_st.columns.side_effect = None
    fake_st.columns.return_value = [back_button, next_button]
    fake_st.radio.return_value = "keep_first"
    wizard._step_duplicates(state["df"])
    assert len(state["df"]) == 2
    wizard._back("nulls")
    assert state["step"] == "duplicates"
    assert state["plan"] == {}
    fake_st.radio.return_value = "skip"
    wizard._step_duplicates(state["df"])
    pd.testing.assert_frame_equal(state["df"], original)


def test_mixed_sign_bar_range_contains_all_values():
    fig = build_chart({"chart_type": "bar", "x": "label", "y": "amount",
                       "data": [{"label": "A", "amount": 12.5}, {"label": "B", "amount": -3.25}]})
    assert list(fig.data[0].y) == [12.5, -3.25]
    assert fig.data[0].texttemplate == "%{y:,}"
    bounds = fig.layout.yaxis.range
    assert bounds is None or (bounds[0] <= -3.25 and bounds[1] >= 12.5)
