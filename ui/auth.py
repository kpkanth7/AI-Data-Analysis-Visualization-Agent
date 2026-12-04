"""Auth + session helpers. Single import surface for is_owner / get_session_id / limits."""
from uuid import uuid4

import streamlit as st

from core.rate_limiter import admit_guest_query, admit_guest_upload, get_guest_limits
from core.session_manager import auto_save_if_nonempty


def init_session_state() -> None:
    if "guest_session_id" not in st.session_state:
        st.session_state["guest_session_id"] = uuid4().hex

    defaults = {
        "is_owner": False,
        "chat_history": [],
        "lc_history": [],
        "active_dataset": None,
        "session_label": "",
        "_owner_pw_attempt": "",
        "_auth_mode": "guest",
        "_login_error": "",
        "chart_store": {},
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def is_owner() -> bool:
    return st.session_state.get("is_owner", False)


def get_session_id() -> str:
    return st.session_state.get("guest_session_id", "")


def can_query() -> bool:
    if is_owner():
        return True
    try:
        return get_cached_limits()["can_query"]
    except Exception:
        return False


def can_upload() -> bool:
    if is_owner():
        return True
    try:
        return get_cached_limits()["can_upload"]
    except Exception:
        return False


def reserve_query() -> bool:
    if is_owner():
        return True
    if not get_session_id():
        return False
    try:
        return admit_guest_query()
    except Exception:
        return False


def reserve_upload(file_bytes: int) -> bool:
    if is_owner():
        return True
    if not get_session_id():
        return False
    try:
        return admit_guest_upload(file_bytes)
    except Exception:
        return False


def get_cached_limits() -> dict:
    """Always-fresh DB read. No session-state caching — external resets propagate immediately."""
    unavailable = {
        "available": False, "queries_remaining": None, "uploads_remaining": None,
        "can_query": False, "can_upload": False,
    }
    if not st.session_state.get("guest_session_id"):
        return unavailable
    try:
        return {**get_guest_limits(), "available": True}
    except Exception:
        return unavailable


def invalidate_limits_cache() -> None:
    pass


def try_owner_login(pw: str) -> bool:
    try:
        expected = st.secrets.get("owner_password", "")
    except Exception:
        expected = ""
    return bool(pw and pw == expected)


def switch_to_owner(pw: str) -> bool:
    """Password gate. Returns True on success. Preserves chat + datasets."""
    if try_owner_login(pw):
        st.session_state["is_owner"] = True
        st.session_state["_auth_mode"] = "owner"
        st.session_state["_login_error"] = ""
        return True
    st.session_state["_login_error"] = "Incorrect password."
    return False


def switch_to_guest() -> None:
    """Drop owner privileges before discarding private session state."""
    was_owner = is_owner()
    st.session_state["is_owner"] = False
    st.session_state["_auth_mode"] = "guest"
    st.session_state["_login_error"] = ""
    if was_owner:
        history = st.session_state.get("chat_history", [])
        reset_chat_state()
        for key in ("_cleaning", "active_dataset", "session_label", "data_uploader"):
            st.session_state.pop(key, None)
        for key in list(st.session_state.keys()):
            if key.startswith(("clean_", "_explorer_", "explorer_", "_del_confirm_")):
                del st.session_state[key]
        try:
            auto_save_if_nonempty(history)
        except (OSError, TypeError, ValueError):
            st.warning("Signed out. The owner session could not be saved.")


def reset_chat_state() -> None:
    st.session_state["chat_history"] = []
    st.session_state["lc_history"] = []
    st.session_state["chart_store"] = {}
    st.session_state.pop("_last_sub_questions", None)
    st.session_state.pop("_pending_query", None)
    st.session_state.pop("_unsent_query", None)
    for k in list(st.session_state.keys()):
        if k.startswith("_pdf_cache_"):
            del st.session_state[k]
