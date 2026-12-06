"""Chat models for the agent, built with LangChain so any supported provider can be used.

Each person brings their own provider, key and model (see settings.py); this module turns that choice into a LangChain
chat model, lists the models an account can use, and turns provider errors into messages that are safe to show (they
never contain the key or the provider's raw text).
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from rag.api.settings import ModelSetup


class LLMError(Exception):
    """A model call failed in a way worth showing the user (never contains a key)."""


def build_chat_model(setup: ModelSetup, model: str | None = None) -> BaseChatModel:
    name = model or setup.model
    provider = setup.provider
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model_name=name, api_key=SecretStr(setup.api_key),
                             max_tokens_to_sample=setup.max_output_tokens, max_retries=2, timeout=90.0, streaming=True)  # type: ignore[call-arg]
    if provider in ("openai", "openai_compatible"):
        from langchain_openai import ChatOpenAI

        url = setup.base_url if provider == "openai_compatible" and setup.base_url else None
        return ChatOpenAI(model=name, api_key=SecretStr(setup.api_key), base_url=url,
                          max_completion_tokens=setup.max_output_tokens, max_retries=2, timeout=90.0,
                          stream_usage=True)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=name, google_api_key=setup.api_key,
                                      max_output_tokens=setup.max_output_tokens, max_retries=2, timeout=90.0)
    raise LLMError(f"Unknown provider {provider!r}.")


def explain_error(exc: Exception) -> str:
    """A safe, plain message for a failed model call."""
    if isinstance(exc, LLMError):
        return str(exc)
    status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    status = status or getattr(exc, "code", None)
    name = type(exc).__name__.lower()
    if status in (401, 403) or "authentication" in name or "permissiondenied" in name:
        return "The model provider rejected your API key. Check it in Settings."
    if status == 404 or "notfound" in name:
        return "That model was not found for your key. Choose another one in Settings."
    if status == 429 or "ratelimit" in name:
        return "The model is rate limited right now. Try again in a moment."
    if "timeout" in name or "connection" in name or "connect" in name:
        return "Could not reach the model provider."
    if isinstance(status, int):
        return f"The model provider returned an error ({status})."
    return f"The model call failed ({type(exc).__name__})."


def list_models(provider: str, api_key: str, base_url: str = "") -> list[str]:
    """The model ids this account can use (so people pick instead of typing). Raises LLMError with a safe message."""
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
        raise LLMError(explain_error(exc)) from exc
    raise LLMError(f"Unknown provider {provider!r}.")
