"""Prepare uploads once and hold a short-lived, scoped publication choice."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import BoundedSemaphore, Lock, Timer
from time import monotonic
from uuid import UUID, uuid4

import pandas as pd

from core.comparison import ComparisonError
from core.upload_worker import MAX_SIGNATURE_AGE_DAYS
from scripts.inspect_upload import MAX_CELLS, MAX_COLUMNS, MAX_PREPARED_BYTES, MAX_ROWS, UPLOAD_ARTIFACTS

UPLOAD_TYPES = (".csv", ".xlsx")
UPLOAD_WORKERS = BoundedSemaphore(2)
_WORKER = Path(__file__).resolve().parents[1] / "scripts" / "inspect_upload.py"
_STAGE_SECONDS = 300
_STAGE_LIMIT = 12
_PARSE_ERROR = "The file could not be parsed within upload limits."
_INVALID_ARTIFACT = "The isolated parser returned an invalid upload review. Please retry."
_SCALAR_TYPES = {str, int, float, bool, type(None)}
_lock = Lock()
_stages: dict[UUID, "Stage"] = {}


@dataclass
class Prepared:
    directory: tempfile.TemporaryDirectory
    filename: str
    size: int
    review: dict


@dataclass
class Stage:
    scope: str
    prepared: Prepared
    expires: float
    busy: bool = False
    clean: bool | None = None
    result: dict | None = None


def _scan(path: Path, environment: dict[str, str]) -> None:
    if os.getenv("UPLOAD_SCAN_REQUIRED", "").strip().lower() not in {"1", "true", "yes"}:
        return
    scanner = shutil.which("clamscan")
    if scanner is None:
        raise ComparisonError("Upload scanning is unavailable. Try again when the scanner is ready.", 503)
    try:
        result = subprocess.run([
            scanner, "--no-summary", "--max-filesize=10M", "--max-scansize=64M",
            "--alert-exceeds-max=yes", "--alert-encrypted=yes", "--official-db-only=yes",
            f"--fail-if-cvd-older-than={MAX_SIGNATURE_AGE_DAYS}", f"--tempdir={path.parent}", str(path),
        ], env=environment, cwd=path.parent, stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
    except (OSError, subprocess.TimeoutExpired):
        raise ComparisonError("Upload scanning could not finish. Please retry.", 503) from None
    if result.returncode == 1:
        raise ComparisonError("The upload did not pass the malware scan.")
    if result.returncode:
        raise ComparisonError("Upload scanning is unavailable. Try again when the scanner is ready.", 503)


def _read_artifact(root: Path, index: int):
    name, limit = UPLOAD_ARTIFACTS[index]
    artifact = root / name
    if not artifact.is_file() or artifact.stat().st_size > limit:
        raise ValueError("Missing or oversized artifact")
    return json.loads(artifact.read_bytes())


def _cell_matches(value, dtype: str) -> bool:
    if type(value) not in _SCALAR_TYPES or isinstance(value, float) and not math.isfinite(value):
        return False
    if type(value) is int and not -(2**63) <= value < 2**64:
        return False
    if isinstance(value, str):
        value.encode("utf-8")
        if "\0" in value:
            return False
    if dtype == "object":
        return True
    if dtype == "bool":
        return type(value) is bool
    if dtype == "int64":
        return type(value) is int and value < 2**63
    if dtype == "uint64":
        return type(value) is int and value >= 0
    if dtype == "float64":
        return value is None or type(value) in {int, float}
    if value is None:
        return True
    if not isinstance(value, str) or len(value) > 64:
        return False
    datetime.fromisoformat(value)
    return True


def _valid_dtype(dtype) -> bool:
    if not isinstance(dtype, str) or len(dtype) > 64:
        return False
    if dtype in {"object", "bool", "int64", "uint64", "float64"}:
        return True
    return dtype.startswith("datetime64[") and pd.api.types.pandas_dtype(dtype).kind == "M"


def _validate_review(root: Path, review: dict) -> None:
    schema, rows = _read_artifact(root, 1), _read_artifact(root, 2)
    if not isinstance(schema, dict) or set(schema) != {"columns", "dtypes", "clean_indices"}:
        raise ValueError("Invalid schema")
    columns, dtypes, kept = schema["columns"], schema["dtypes"], schema["clean_indices"]
    if (not isinstance(columns, list) or not 1 <= len(columns) <= MAX_COLUMNS
            or not all(isinstance(column, str) and column.strip() and "\0" not in column
                       and len(column.encode()) <= 63 for column in columns)
            or len(set(columns)) != len(columns) or not isinstance(dtypes, list)
            or len(dtypes) != len(columns) or not all(_valid_dtype(dtype) for dtype in dtypes)):
        raise ValueError("Invalid columns")
    if (not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS or len(rows) * len(columns) > MAX_CELLS
            or not isinstance(kept, list) or len(kept) > len(rows)
            or not all(type(index) is int and 0 <= index < len(rows) for index in kept)
            or any(a >= b for a, b in zip(kept, kept[1:]))):
        raise ValueError("Invalid rows")
    missing = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != len(columns)
                or not all(_cell_matches(value, dtype) for value, dtype in zip(row, dtypes, strict=True))):
            raise ValueError("Invalid values")
        missing.append(row.count(None))

    def preview(indices):
        return [[value[:180] if isinstance(value, str) else value for value in rows[index]] for index in indices]

    blank = missing.count(len(columns))
    expected = {"columns": columns, "original_rows": len(rows), "cleaned_rows": len(kept),
                "blank_rows": blank, "duplicates": len(rows) - len(kept) - blank,
                "missing_before": sum(missing), "missing_after": sum(missing[index] for index in kept),
                "preview": preview(range(min(6, len(rows)))), "clean_preview": preview(kept[:6])}
    if expected["duplicates"] < 0 or any(missing[index] == len(columns) for index in kept) or review != expected:
        raise ValueError("Review doesn't match its data")
    review.update(expected)


def prepare_upload(raw: bytes, filename: str, *, worker: Callable[[Path, str], None] | None = None) -> Prepared:
    directory = tempfile.TemporaryDirectory(prefix="daa-upload-")
    root = Path(directory.name)
    suffix = Path(filename).suffix.lower()
    source = root / ("upload" + suffix)
    environment = {
        "PATH": os.defpath, "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
    }
    try:
        source.write_bytes(raw)
        try:
            if worker is not None:
                worker(source, suffix)
            else:
                _scan(source, environment)
                result = subprocess.run([sys.executable, "-I", str(_WORKER), str(source), suffix],
                                        cwd=root, env=environment, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                if result.returncode:
                    raise ComparisonError(_PARSE_ERROR)
        except (OSError, subprocess.TimeoutExpired):
            raise ComparisonError(_PARSE_ERROR) from None
        finally:
            source.unlink(missing_ok=True)
        try:
            review = _read_artifact(root, 0)
            if not isinstance(review, dict):
                raise ValueError("Invalid review")
            if set(review) == {"error"} and isinstance(review["error"], str) and 0 < len(review["error"]) <= 180:
                raise ComparisonError(review["error"])
            if worker is not None:
                _validate_review(root, review)
        except ComparisonError:
            raise
        except (OSError, ValueError, TypeError, RecursionError):
            error = ComparisonError(_INVALID_ARTIFACT, 503) if worker is not None else ComparisonError(_PARSE_ERROR)
            raise error from None
        return Prepared(directory, filename, len(raw), review)
    except Exception:
        directory.cleanup()
        raise


def prepared_frame(prepared: Prepared, clean: bool) -> pd.DataFrame:
    root = Path(prepared.directory.name)
    rows_path = root / "rows.json"
    if rows_path.stat().st_size > MAX_PREPARED_BYTES:
        raise ComparisonError("The parsed dataset exceeds upload limits.")
    schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    if clean:
        rows = [rows[i] for i in schema["clean_indices"]]
        if not rows:
            raise ComparisonError("Cleaning leaves no rows. Choose Upload as-is to keep the parsed rows.")
    return pd.DataFrame({
        column: pd.Series([row[index] for row in rows], dtype=dtype)
        for index, (column, dtype) in enumerate(zip(schema["columns"], schema["dtypes"], strict=True))
    })


def _remove(token: UUID) -> None:
    entry = _stages.pop(token, None)
    if entry:
        entry.prepared.directory.cleanup()


def _expire(token: UUID) -> None:
    with _lock:
        if token in _stages and not _stages[token].busy:
            _remove(token)


def stage_upload(scope: str, prepared: Prepared) -> dict:
    with _lock:
        if len(_stages) >= _STAGE_LIMIT:
            prepared.directory.cleanup()
            raise ComparisonError("The upload review queue is full. Try again shortly.", 503)
        token = uuid4()
        _stages[token] = Stage(scope, prepared, monotonic() + _STAGE_SECONDS)
    timer = Timer(_STAGE_SECONDS, _expire, args=[token])
    timer.daemon = True
    timer.start()
    return {"id": token, "filename": prepared.filename, **prepared.review}


def discard_upload(scope: str, token: UUID) -> None:
    with _lock:
        entry = _stages.get(token)
        if entry and entry.scope == scope and not entry.busy:
            _remove(token)


def revoke_workspace(scope: str) -> None:
    with _lock:
        for token, entry in list(_stages.items()):
            if entry.scope == scope:
                if entry.busy:
                    entry.expires = monotonic()
                else:
                    _remove(token)


def publish_stage(scope: str, token: UUID, clean: bool, publish: Callable[[Prepared, pd.DataFrame], dict]) -> dict:
    with _lock:
        entry = _stages.get(token)
        if not entry or entry.scope != scope or entry.expires <= monotonic():
            raise ComparisonError("This upload review expired or is unavailable.", 404)
        if entry.result is not None:
            if entry.clean != clean:
                raise ComparisonError("This review was already published with a different choice.", 409)
            return entry.result
        if entry.busy:
            raise ComparisonError("This upload is already being published.", 409)
        entry.busy = True
    try:
        result = publish(entry.prepared, prepared_frame(entry.prepared, clean))
        with _lock:
            entry.result, entry.clean = result, clean
            entry.prepared.directory.cleanup()
        return result
    finally:
        with _lock:
            entry.busy = False
            if entry.expires <= monotonic():
                _remove(token)
