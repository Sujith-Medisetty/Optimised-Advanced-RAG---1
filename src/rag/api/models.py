"""Chat models for the agent, built with LangChain so any supported provider can be used.

Each person brings their own provider, key and model (see settings.py); this module turns that choice into a LangChain
chat model, lists the models an account can use, and turns provider errors into messages that are safe to show (they
never contain the key or the provider's raw text).
"""

from __future__ import annotations

from urllib.parse import urlsplit

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from rag.api.settings import ANSWER_EFFORTS, ModelSetup


class LLMError(Exception):
    """A model call failed in a way worth showing the user (never contains a key)."""


NEEDS_URL = ("Add the server URL for your OpenAI-compatible provider in Settings (for example "
             "https://api.minimax.io/v1). Without it the key is sent to OpenAI, which rejects it.")
_HOSTS = {"anthropic": "api.anthropic.com", "openai": "api.openai.com", "google": "generativelanguage.googleapis.com"}


def endpoint_host(provider: str, base_url: str = "") -> str:
    """Where calls for this setup go (a host name only, safe to show)."""
    if provider == "openai_compatible":
        return urlsplit(base_url).hostname or ""
    return _HOSTS.get(provider, "")


def effort_body(setup: ModelSetup) -> dict[str, str] | None:
    """The thinking-depth field, only for MiniMax (other servers may refuse a field they do not know). The default
    sends nothing, so the model keeps its own (max). MiniMax-M3 ignores the field."""
    host = endpoint_host(setup.provider, setup.base_url)
    if setup.thinking_effort in ANSWER_EFFORTS[1:] and "minimax" in host:
        return {"reasoning_effort": setup.thinking_effort}
    return None


# Models that answer with thinking switched off ("none"); MiniMax-M4 and M3.1-Flash refuse it
# (platform.minimax.io, 2026-12-15)
THINKING_OPTIONAL = ("deepseek-flash", "minimax-m3")


def can_skip_thinking(setup: ModelSetup) -> bool:
    """Whether this model may be asked not to think: only through MiniMax's server, for the models above."""
    return "minimax" in endpoint_host(setup.provider, setup.base_url) and setup.model.lower() in THINKING_OPTIONAL


# Output tokens a check or the judge may use, hidden reasoning included: a reasoning model can spend a smaller limit
# thinking and return nothing (DeepSeek-Flash spent all 4,096 on a 12-sentence citation check, 2026-12-15).
ROOM_TO_THINK = 16000


def build_chat_model(setup: ModelSetup, model: str | None = None) -> BaseChatModel:
    name = model or setup.model
    provider = setup.provider
    if provider == "openai_compatible" and not setup.base_url:
        raise LLMError(NEEDS_URL)
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model_name=name, api_key=SecretStr(setup.api_key),
                             max_tokens_to_sample=setup.max_output_tokens, max_retries=2, timeout=90.0, streaming=True)  # type: ignore[call-arg]
    if provider in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        url = setup.base_url if provider == "openai_compatible" and setup.base_url else None
        return ChatOpenAI(model=name, api_key=SecretStr(setup.api_key), base_url=url,
                          max_completion_tokens=setup.max_output_tokens, max_retries=2, timeout=90.0,
                          stream_usage=True, extra_body=effort_body(setup))
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=name, google_api_key=setup.api_key,
                                      max_output_tokens=setup.max_output_tokens, max_retries=2, timeout=90.0)
    raise LLMError(f"Unknown provider {provider!r}.")


def explain_error(exc: Exception, host: str = "") -> str:
    """A safe, plain message for a failed model call. `host` = where the call went, so a wrong address is obvious."""
    at = f" ({host})" if host else ""
    if isinstance(exc, LLMError):
        return str(exc)
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    status = status or getattr(exc, "code", None)
    name = type(exc).__name__.lower()
    if status in (401, 403) or "authentication" in name or "permissiondenied" in name:
        return (f"The model provider{at} rejected your API key. Check the key, and that it belongs to this provider "
                "and region.")
    if status == 404 or "notfound" in name:
        return f"The server{at} does not know that model or address. Check the model name and server URL in Settings."
    if status == 429 or "ratelimit" in name:
        return "The model is rate limited right now. Try again in a moment."
    if "timeout" in name:
        return f"The model provider{at} took too long to answer. Try again."
    if "connection" in name or "connect" in name:
        return f"Could not reach the model provider{at}."
    if isinstance(status, int) and status >= 500:  # 500-503, and 529 when the provider is overloaded
        return f"The model provider{at} is busy or having problems right now ({status}). Try again in a moment."
    if isinstance(status, int):
        return f"The model provider{at} returned an error ({status})."
    return f"The model call failed ({type(exc).__name__})."


def list_models(provider: str, api_key: str, base_url: str = "") -> list[str]:
    """The model ids this account can use (so people pick instead of typing). Raises LLMError with a safe message."""
    if provider == "openai_compatible" and not base_url:
        raise LLMError(NEEDS_URL)
    host = endpoint_host(provider, base_url)
    try:
        if provider == "anthropic":
            import anthropic

            return sorted(m.id for m in anthropic.Anthropic(api_key=api_key, timeout=20.0).models.list(limit=100))
        if provider in ("openai", "openai_compatible"):
            import openai

            url = base_url if provider == "openai_compatible" and base_url else None
            return sorted(m.id for m in openai.OpenAI(api_key=api_key, base_url=url, timeout=20.0).models.list())
        if provider == "google":
            from google import genai

            found: list[str] = []
            for m in genai.Client(api_key=api_key).models.list():
                if "generateContent" in (getattr(m, "supported_actions", None) or []):
                    found.append(str(getattr(m, "name", "")).removeprefix("models/"))
            return sorted(found)
    except Exception as exc:
        if provider == "openai_compatible" and getattr(exc, "status_code", None) in (404, 405):
            raise LLMError(f"{host} does not offer a model list. Type the model name yourself (check the "
                           "provider's docs for the exact id).") from exc
        raise LLMError(explain_error(exc, host)) from exc
    raise LLMError(f"Unknown provider {provider!r}.")
