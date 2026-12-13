"""PII redaction middleware executed before any external LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{2,4}\)?[-\s]?)\d{3,4}[-\s]?\d{3,4}(?!\d)"
)
_STUDENT_ID_PATTERN = re.compile(
    r"\b(?:ID|StudentID|学籍番号)[:：\s#-]*[A-Za-z0-9-]{4,16}\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RedactionResult:
    """Sanitized text and the number of redacted PII tokens."""

    sanitized_text: str
    redacted_count: int


def redact_pii(text: str) -> RedactionResult:
    """Mask common PII patterns (email, phone number, student ID) before inference."""
    count = 0

    def _replace(pattern: re.Pattern[str], token: str, value: str) -> str:
        nonlocal count
        replaced, n = pattern.subn(token, value)
        count += n
        return replaced

    sanitized = _replace(_EMAIL_PATTERN, "[REDACTED_EMAIL]", text)
    sanitized = _replace(_STUDENT_ID_PATTERN, "[REDACTED_ID]", sanitized)
    sanitized = _replace(_PHONE_PATTERN, "[REDACTED_PHONE]", sanitized)
    return RedactionResult(sanitized_text=sanitized, redacted_count=count)
