"""Owner session persistence: save/load/list JSON sessions."""
import json
import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

SESSIONS_DIR = Path("logs/sessions")


def _ensure_dir() -> None:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def save_session(chat_history: list, label: str = "") -> str:
    """Save chat_history to a JSON file. Returns the file path."""
    _ensure_dir()
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(c for c in label if c.isalnum() or c in "-_ ")[:40].strip()
    fname = f"{ts}_{uuid4().hex}.json"
    path = SESSIONS_DIR / fname

    # Serialise: store role + text + analysis metadata (no plotly fig objects)
    serialisable = []
    for msg in chat_history:
        entry = {"role": msg["role"], "content": msg["content"]}
        if msg.get("analysis"):
            a = msg["analysis"]
            entry["analysis"] = {
                "answer": a.answer,
                "chart_config": a.chart_config,
                "data_preview": a.data_preview,
                "sql_used": a.sql_used,
                "datasets_used": a.datasets_used,
                "sub_results": [
                    {
                        "index": s.index,
                        "question": s.question,
                        "answer": s.answer,
                        "chart_config": s.chart_config,
                        "sql_used": s.sql_used,
                        "data_preview": s.data_preview,
                    }
                    for s in (a.sub_results or [])
                ],
            }
        serialisable.append(entry)

    payload = json.dumps({"saved_at": ts, "label": safe_label, "messages": serialisable}, indent=2)
    with NamedTemporaryFile(dir=SESSIONS_DIR, mode="w", encoding="utf-8", delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(payload)
            temporary.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return str(path)


def load_session(path: str) -> dict:
    return json.loads(Path(path).read_text())


def list_sessions() -> list[dict]:
    """Return sessions sorted newest first, with metadata."""
    _ensure_dir()
    sessions = []
    for p in sorted(SESSIONS_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text())
            ts_raw = data.get("saved_at", p.stem[:15])
            try:
                dt = datetime.datetime.strptime(ts_raw, "%Y%m%d_%H%M%S")
                ts_display = dt.strftime("%b %d %Y, %H:%M")
            except Exception:
                ts_display = ts_raw
            msg_count = len(data.get("messages", []))
            # Older sessions stored their label only in the filename.
            stem = p.stem
            legacy_label = stem[16:].replace("_", " ").strip() if len(stem) > 16 else ""
            label = data.get("label", legacy_label)
            sessions.append({
                "path": str(p),
                "filename": p.name,
                "ts_display": ts_display,
                "label": label,
                "message_count": msg_count,
                "data": data,
            })
        except Exception:
            continue
    return sessions[:50]


def delete_session(path: str) -> None:
    Path(path).unlink(missing_ok=True)


def auto_save_if_nonempty(chat_history: list) -> str | None:
    """Auto-save only if there's at least one exchange. Returns path or None."""
    user_msgs = [m for m in chat_history if m["role"] == "user"]
    if not user_msgs:
        return None
    return save_session(chat_history, label="autosave")
