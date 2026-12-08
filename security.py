"""Small helpers for keeping provider credentials and response bodies out of errors."""

from __future__ import annotations


def safe_error_message(error: BaseException | None) -> str:
    """Return an error type and optional HTTP status, never its raw message.

    Provider exceptions can contain credentials, private endpoint URLs, or
    request/response bodies. Pattern-based redaction cannot cover every provider's
    credential format, so persisted diagnostics deliberately omit those messages.
    """
    if error is None:
        return "UnknownError"
    summary = type(error).__name__
    status = getattr(error, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599:
        summary += f" (HTTP {status})"
    return summary
