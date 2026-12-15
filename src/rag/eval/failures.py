"""Say why a model call failed in words a person can act on, without ever repeating the provider's own message
(it can carry a host, an account id or part of a request). Only the error's type and HTTP status are read."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Failure:
    kind: str  # key | quota | busy | down | timeout | refused | other
    text: str  # what happened, for a person
    retry: bool  # worth trying again after a pause (busy, down, timeout, and an error not recognised)


_TEXT = {
    "key": ("the model provider rejected the API key (check it on the Settings page)", False),
    "quota": ("the model provider says the account is out of credit or over its plan's limit", False),
    "busy": ("the model provider is rate-limiting requests (too many at once)", True),
    "down": ("the model provider is not responding or had a server error (it may be down)", True),
    "timeout": ("the model call timed out", True),
    "refused": ("the model provider refused the request (model name or request not accepted)", False),
    "other": ("the model call failed", True),
}


def _status(exc: BaseException) -> int | None:
    for obj in (exc, getattr(exc, "response", None)):
        for attr in ("status_code", "status", "code", "http_status"):
            v = getattr(obj, attr, None)
            if isinstance(v, int) and 100 <= v <= 599:
                return v
    return None


def explain(exc: BaseException) -> Failure:
    name = type(exc).__name__.lower()
    status = _status(exc)
    # only the class name and a few fixed words of the message are looked at; the message itself is never kept
    hint = str(exc)[:400].lower()
    if status in (401, 403) or "authentication" in name or "permissiondenied" in name:
        kind = "key"
    elif status == 402 or "insufficient" in hint or "quota" in hint or "billing" in hint or "credit" in hint:
        kind = "quota"
    elif status == 429 or "ratelimit" in name or "rate limit" in hint or "overloaded" in hint:
        kind = "busy"
    elif "timeout" in name or "timedout" in name or "timed out" in hint:
        kind = "timeout"
    elif (status is not None and status >= 500) or "connection" in name or "internalserver" in name \
            or "serviceunavailable" in name or "overloaded" in name:
        kind = "down"
    elif status is not None and 400 <= status < 500:
        kind = "refused"
    else:
        kind = "other"
    text, retry = _TEXT[kind]
    detail = f" ({type(exc).__name__}{f', HTTP {status}' if status else ''})"
    return Failure(kind, text + detail, retry)
