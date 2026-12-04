"""Optional chart choice using Cloudflare Workers AI."""

import math
import os
import re
from dataclasses import dataclass, field

import httpx

from core.analysis_workflow import ChartKind, ChartShape

_LABELS = {
    "bar": "Compare values between distinct groups",
    "line": "Show change along an ordered time axis",
    "pie": "Show positive parts of an additive total",
    "table": "Show precise values without a graphic",
}


@dataclass(frozen=True)
class ClefSettings:
    account_id: str
    api_token: str = field(repr=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[0-9a-fA-F]{32}", self.account_id):
            raise ValueError("Set CLOUDFLARE_ACCOUNT_ID to the 32-character account ID.")
        if not self.api_token or not self.api_token.isascii() or any(ch.isspace() for ch in self.api_token):
            raise ValueError("Set CLOUDFLARE_API_TOKEN to your Workers AI API token.")


def configured_clef() -> ClefSettings:
    return ClefSettings(os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(), os.getenv("CLOUDFLARE_API_TOKEN", "").strip())


def select_charts(settings: ClefSettings, shapes: dict[str, ChartShape], *,
                  raise_on_error: bool = False) -> dict[str, ChartKind]:
    if not shapes:
        return {}
    questions = {
        name: {"type": "choice",
               "instructions": f"Choose a display for {name} using its result shape and display intent.",
               "criteria": {kind: _LABELS[kind] for kind in shape["options"]}}
        for name, shape in shapes.items()
    }
    try:
        url = f"https://api.cloudflare.com/client/v4/accounts/{settings.account_id}/ai/run/@cf/cloudflare/clef-flash"
        response = httpx.post(
            url, headers={"Authorization": f"Bearer {settings.api_token}"},
            json={"model": "clef-flash", "state": shapes, "questions": questions},
            timeout=1.5, follow_redirects=False, trust_env=False,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise ValueError
        result = payload.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("answers"), dict):
            raise ValueError
        answers = result["answers"]
    except httpx.HTTPStatusError as error:
        if raise_on_error:
            raise RuntimeError(f"Workers AI returned HTTP {error.response.status_code}. "
                               "Check the account ID, token permissions, and Workers AI usage.") from None
        return {}
    except (httpx.HTTPError, ValueError):
        if raise_on_error:
            raise RuntimeError("Clef Flash timed out or returned an unreadable response.") from None
        return {}
    choices = {}
    for name, shape in shapes.items():
        answer = answers.get(name)
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            continue
        choice = answer.get("choice")
        confidence = answer.get("confidence")
        probabilities = answer.get("probabilities")
        if choice not in shape["options"] or not (type(confidence) in (int, float) and 0.65 <= confidence <= 1):
            continue
        if (isinstance(probabilities, dict) and probabilities.keys() == set(shape["options"])
                and all(type(value) in (int, float) and 0 <= value <= 1 for value in probabilities.values())
                and math.isclose(sum(probabilities.values()), 1, abs_tol=0.001)
                and probabilities[choice] == max(probabilities.values())):
            choices[name] = choice
    return choices
