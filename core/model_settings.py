"""Server-side adapter settings for the existing LangChain chat interface."""

import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI


@dataclass(frozen=True)
class ModelSettings:
    provider: str
    name: str
    base_url: str
    key: str = field(repr=False)


def _get(name: str) -> str:
    value = os.getenv(name, "").strip()
    return "" if value in {"sk-...", "...", "your-key"} else value


def configured_model(legacy_openai_key: str = "") -> ModelSettings | None:
    provider = _get("MODEL_PROVIDER").lower()
    model = _get("MODEL_NAME")
    if provider == "off" or not provider and not legacy_openai_key:
        return None
    if not provider:
        return ModelSettings("openai", model or "gpt-4o-mini", "https://api.openai.com/v1", legacy_openai_key)
    if provider == "openai":
        key = _get("OPENAI_API_KEY") or legacy_openai_key
        return ModelSettings(provider, model or "gpt-6-luna", "https://api.openai.com/v1", key) if key else None
    if provider == "deepseek":
        key = _get("DEEPSEEK_API_KEY")
        return ModelSettings(provider, model or "deepseek-flash", "https://api.deepseek.com", key) if key else None
    if provider != "compatible":
        raise ValueError("Choose a supported MODEL_PROVIDER in .env.")
    base_url, key = _get("MODEL_BASE_URL"), _get("MODEL_API_KEY")
    if not (model and base_url and key):
        return None
    try:
        url = urlsplit(base_url)
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        permitted = url.hostname and (url.scheme == "https" or (loopback and url.scheme == "http"))
        if not permitted or url.username or url.password or url.query or url.fragment:
            raise ValueError
    except ValueError:
        raise ValueError("Use an HTTPS model endpoint or an HTTP loopback endpoint without embedded credentials.") from None
    return ModelSettings(provider, model, base_url, key)


def chat_model(settings: ModelSettings, callbacks: list, max_tokens: int) -> ChatOpenAI:
    options = {}
    temperature = 0
    if settings.provider == "openai":
        options["max_tokens"] = max_tokens
        if settings.name.startswith("gpt-6"):
            options["reasoning_effort"] = "none"
            temperature = None
    else:
        # ChatOpenAI maps its max_tokens field to OpenAI's max_completion_tokens.
        # Most compatible Chat Completions endpoints expect max_tokens.
        options["extra_body"] = {"max_tokens": max_tokens}
        if settings.provider == "deepseek":
            options["extra_body"]["thinking"] = {"type": "disabled"}
    return ChatOpenAI(
        model=settings.name, api_key=settings.key, base_url=settings.base_url, use_responses_api=False,
        timeout=20, temperature=temperature, max_retries=0, callbacks=callbacks, **options,
    )
