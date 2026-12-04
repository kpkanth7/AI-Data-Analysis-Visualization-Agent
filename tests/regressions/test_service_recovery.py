"""Outages must remain recoverable without admitting new paid work."""
import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from streamlit.testing.v1 import AppTest

from agent.schema import AnalysisOutput
from ui import auth, chat, data_tab, explorer, topbar, history


APP_PATH = Path(__file__).resolve().parents[2] / "app.py"
CHAT_APP = """
from ui.auth import init_session_state
from ui.chat import render_chat_tab
init_session_state()
render_chat_tab()
"""
LIMITS = {"queries_remaining": 10, "uploads_remaining": 5, "can_query": True, "can_upload": True}
CATALOG = [{"name": "Synthetic sales", "slug": "synthetic_sales", "row_count": 2,
            "columns_json": [{"name": "amount", "dtype": "int64"}], "is_demo": True}]


@pytest.fixture
def services(monkeypatch):
    limits = MagicMock(return_value=LIMITS.copy())
    catalog = MagicMock(return_value=[])
    monkeypatch.setattr(auth, "get_guest_limits", limits)
    monkeypatch.setattr(topbar, "cleanup_old_guest_datasets", MagicMock())
    for module in (data_tab, explorer, chat):
        monkeypatch.setattr(module, "list_datasets_from_db", catalog)
    return limits, catalog


def test_missing_identity_denies_queries_and_uploads(monkeypatch, fake_st):
    fake_st.session_state.pop("guest_session_id")
    monkeypatch.setattr(auth, "st", fake_st)
    usage = MagicMock()
    monkeypatch.setattr(auth, "get_guest_limits", usage)
    assert not auth.can_query() and not auth.can_upload()
    assert auth.get_cached_limits()["queries_remaining"] is None
    usage.assert_not_called()


def test_app_outage_is_sanitized_and_retry_recovers(services):
    limits, catalog = services
    catalog.side_effect = ModuleNotFoundError("PRIVATE_CONNECTION_CANARY")
    limits.side_effect = RuntimeError("PRIVATE_USAGE_CANARY")
    app = AppTest.from_file(str(APP_PATH)).run(timeout=15)
    assert not app.exception
    assert len(app.error) == 3
    assert all("Datasets are temporarily unavailable" in item.value for item in app.error)
    visible = " ".join(item.value for group in (app.markdown, app.caption, app.error, app.warning) for item in group)
    assert "CANARY" not in visible and "10/10" not in visible
    assert "Usage unavailable" in visible
    assert len(app.get("file_uploader")) == 0
    assert app.chat_input[0].disabled

    catalog.side_effect = None
    limits.side_effect = None
    app.button(key="retry_data").click().run(timeout=15)
    assert not app.exception and not app.error
    assert len(app.get("file_uploader")) == 1


@pytest.mark.parametrize("outage", ["usage", "datasets", "admission"])
def test_queued_question_is_preserved_and_never_auto_replayed(monkeypatch, services, outage):
    limits, catalog = services
    catalog.return_value = CATALOG
    if outage == "usage":
        limits.side_effect = RuntimeError("synthetic outage")
    elif outage == "datasets":
        catalog.side_effect = RuntimeError("synthetic outage")
    admission = MagicMock(return_value=outage != "admission")
    monkeypatch.setattr(chat, "reserve_query", admission)
    agent = MagicMock()
    monkeypatch.setattr(chat, "run_agent", agent)
    monkeypatch.setattr(chat, "_render_pdf_export_button", lambda _: None)
    app = AppTest.from_string(CHAT_APP)
    saved = [{"role": "assistant", "content": "Previously computed result"}]
    app.session_state["chat_history"] = saved.copy()
    app.session_state["_pending_query"] = "Summarize synthetic sales"
    app.run(timeout=15)
    assert not app.exception
    assert app.session_state["chat_history"] == saved
    assert app.session_state["_unsent_query"] == "Summarize synthetic sales"
    assert app.button(key="retry_question").disabled == (outage != "admission")
    assert app.chat_input[0].disabled
    agent.assert_not_called()
    assert admission.call_count == (1 if outage == "admission" else 0)

    limits.side_effect = None
    catalog.side_effect = None
    admission.return_value = True
    app.run(timeout=15)
    assert not app.exception
    assert not app.button(key="retry_question").disabled
    agent.assert_not_called()  # Recovery requires an explicit Retry question click.

    analysis = AnalysisOutput(answer="Verified synthetic result")
    agent.return_value = (analysis, [], [])

    def check_saved_result(result, **kwargs):
        assert result is analysis
        assert chat.st.session_state["chat_history"][-1]["analysis"] is analysis

    monkeypatch.setattr(chat, "_render_result", check_saved_result)
    app.button(key="retry_question").click().run(timeout=15)
    assert not app.exception
    agent.assert_called_once()


def test_reset_chat_discards_queued_and_unsent_questions(monkeypatch, fake_st):
    monkeypatch.setattr(auth, "st", fake_st)
    fake_st.session_state.update({"_pending_query": "queued", "_unsent_query": "held"})
    auth.reset_chat_state()
    assert "_pending_query" not in fake_st.session_state
    assert "_unsent_query" not in fake_st.session_state


def test_pdf_export_waits_for_the_pending_answer(monkeypatch, fake_st):
    monkeypatch.setattr(chat, "st", fake_st)
    fake_st.session_state.update({
        "chat_history": [{"role": "assistant", "content": "Previous answer"}],
        "_pending_query": "New question",
    })
    build_pdf = MagicMock()
    monkeypatch.setattr(chat, "session_to_pdf", build_pdf)

    chat._render_pdf_export_button({})

    assert fake_st.button.call_args.kwargs["disabled"]
    fake_st.download_button.assert_not_called()
    build_pdf.assert_not_called()


def test_clear_chat_button_discards_active_conversation_without_running_pending_query(monkeypatch, services):
    _, catalog = services
    catalog.return_value = CATALOG
    agent = MagicMock()
    admission = MagicMock()
    monkeypatch.setattr(chat, "run_agent", agent)
    monkeypatch.setattr(chat, "reserve_query", admission)
    monkeypatch.setattr(chat, "_render_pdf_export_button", lambda _: None)
    app = AppTest.from_string(CHAT_APP)
    app.session_state["chat_history"] = [{"role": "user", "content": "Synthetic question"}]
    app.session_state["lc_history"] = ["Synthetic context"]
    app.session_state["_last_sub_questions"] = ["Synthetic sub-question"]
    app.session_state["chart_store"] = {"synthetic": {}}
    app.run(timeout=15)
    assert not app.exception
    assert not app.button(key="clear_chat").disabled

    app.session_state["_pending_query"] = "Do not run this question"
    app.button(key="clear_chat").click().run(timeout=15)
    assert not app.exception
    assert app.button(key="clear_chat").disabled
    assert app.session_state["chat_history"] == []
    assert app.session_state["lc_history"] == []
    assert app.session_state["chart_store"] == {}
    assert "_last_sub_questions" not in app.session_state
    assert "_pending_query" not in app.session_state
    agent.assert_not_called()
    admission.assert_not_called()


def test_guest_upload_rechecks_usage_before_ingestion(monkeypatch, fake_st):
    upload = io.BytesIO(b"amount\n1\n")
    upload.name = "synthetic.csv"
    monkeypatch.setattr(data_tab, "st", fake_st)
    monkeypatch.setattr(data_tab, "get_cached_limits", lambda: {"available": True})
    admission = MagicMock(return_value=False)
    monkeypatch.setattr(data_tab, "reserve_upload", admission)
    ingest = MagicMock()
    monkeypatch.setattr(data_tab, "ingest_dataframe", ingest)
    fake_st.file_uploader.return_value = upload
    fake_st.button.return_value = True
    data_tab._render_upload_section(False, "synthetic_guest", 0)
    ingest.assert_not_called()
    admission.assert_called_once_with(len(upload.getvalue()))


@pytest.mark.parametrize("entry", ["topbar", "history"])
def test_signin_entry_authenticates_and_clears_password(monkeypatch, services, entry):
    monkeypatch.setattr(auth, "try_owner_login", lambda password: password == "synthetic_password")
    monkeypatch.setattr(history, "list_sessions", lambda: [])
    app = AppTest.from_file(str(APP_PATH)).run(timeout=15)
    assert not app.exception
    password = app.text_input(key=f"{entry}_owner_pw")
    password.set_value("incorrect")
    submit = next(button for button in app.button if entry in (button.key or "") and button.label == "Sign in")
    submit.click().run(timeout=15)
    assert not app.exception
    assert not app.session_state["is_owner"]
    assert any("Incorrect password" in item.value for item in app.error)
    assert app.session_state[f"{entry}_owner_pw"] == ""

    app.text_input(key=f"{entry}_owner_pw").set_value("synthetic_password")
    next(button for button in app.button if entry in (button.key or "") and button.label == "Sign in").click().run(timeout=15)
    assert not app.exception
    assert app.session_state["is_owner"]
    assert any("No sessions saved yet" in item.value for item in app.info)
    password_key = f"{entry}_owner_pw"
    assert password_key not in app.session_state or app.session_state[password_key] == ""


def test_chat_empty_state_has_grounded_context_and_enabled_composer(services):
    _, catalog = services
    catalog.return_value = CATALOG
    app = AppTest.from_string(CHAT_APP).run(timeout=15)
    assert not app.exception
    assert not app.chat_input[0].disabled
    visible_text = " ".join(item.value for item in app.text)
    assert "Synthetic sales" in visible_text
    assert "How many rows are in synthetic_sales?" in visible_text


def test_chat_without_datasets_explains_disabled_composer(services):
    app = AppTest.from_string(CHAT_APP).run(timeout=15)
    assert not app.exception
    assert app.chat_input[0].disabled
    assert any("No datasets are available yet" in item.value for item in app.info)
