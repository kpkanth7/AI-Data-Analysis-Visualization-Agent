"""Short-lived guest responses for safe retries in the local workspace."""

from concurrent.futures import CancelledError
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from uuid import UUID

from core.comparison import ComparisonError
from core.rate_limiter import GUEST_QUERY_LIMIT
from db.postgres import reserve_guest_query

_TTL_SECONDS = 300
_MAX_RECEIPTS = 256
_lock = Lock()


@dataclass
class Receipt:
    fingerprint: str
    expires: float
    running: bool = True
    result: dict | None = None
    cancelled: bool = False


_receipts: dict[tuple[str, UUID], Receipt] = {}


def _expire() -> None:
    now = monotonic()
    for key, receipt in list(_receipts.items()):
        if not receipt.running and receipt.expires <= now:
            del _receipts[key]


def claim(scope: str, turn: UUID, fingerprint: str, *, quota_key: str) -> tuple[dict | None, Receipt | None]:
    with _lock:
        _expire()
        key = (scope, turn)
        if (receipt := _receipts.get(key)) is not None:
            if receipt.fingerprint != fingerprint:
                raise ComparisonError("This message ID is already in use.", 409)
            if receipt.cancelled:
                raise CancelledError
            if receipt.running:
                raise ComparisonError("This question is still running. Retry shortly.", 409)
            if receipt.result is not None:
                return receipt.result, None
            receipt.running = True
            return None, receipt
        if len(_receipts) >= _MAX_RECEIPTS:
            raise ComparisonError("Chat is busy. Please retry shortly.", 503)
        if not reserve_guest_query(quota_key, GUEST_QUERY_LIMIT):
            raise ComparisonError("This workspace has reached its daily question limit.", 429)
        receipt = Receipt(fingerprint, monotonic() + _TTL_SECONDS)
        _receipts[key] = receipt
        return None, receipt


def settle(receipt: Receipt, result: dict | None, publish: Callable[[], int] | None = None) -> bool:
    with _lock:
        if receipt.cancelled:
            return False
        if publish is not None and result is not None:
            result["answer_number"] = publish()
        receipt.result = result
        receipt.running = False
        receipt.expires = monotonic() + _TTL_SECONDS
        return True


def cancel(scope: str, turn: UUID) -> None:
    with _lock:
        _expire()
        receipt = _receipts.get((scope, turn))
        if receipt is None:
            raise ComparisonError("This question is unavailable in this chat.", 404)
        if receipt.cancelled:
            return
        if not receipt.running:
            raise ComparisonError("This question has already finished.", 409)
        receipt.cancelled = True
        receipt.running = False
        receipt.expires = monotonic() + _TTL_SECONDS


def is_cancelled(receipt: Receipt) -> bool:
    with _lock:
        return receipt.cancelled


def load(scope: str, turn: UUID) -> dict | None:
    with _lock:
        _expire()
        receipt = _receipts.get((scope, turn))
        return receipt.result if receipt else None


def revoke_workspace(scope: str) -> None:
    with _lock:
        for key in [key for key in _receipts if key[0] == scope]:
            _receipts.pop(key).cancelled = True


def revoke(version: int) -> None:
    with _lock:
        for key, receipt in list(_receipts.items()):
            if receipt.result and version in receipt.result.get("source_versions", []):
                del _receipts[key]
