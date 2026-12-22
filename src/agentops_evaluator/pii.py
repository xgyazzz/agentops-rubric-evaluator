"""PII redaction middleware executed before any external LLM call."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
)
_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[-\s]?)?(?:\(?\d{2,4}\)?[-\s]?)\d{3,4}[-\s]?\d{3,4}(?!\d)"
)
_STUDENT_ID_PATTERN = re.compile(
    r"(?:(?<![A-Za-z0-9])(?:ID|StudentID|Student_ID)|学籍番号)"
    r"[:：\s#-]*[A-Za-z0-9-]{4,16}(?![A-Za-z0-9-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RedactionResult:
    """Sanitized text, total redactions, and per-category redaction counts."""

    sanitized_text: str
    redacted_count: int
    counts_by_type: dict[str, int] = field(default_factory=dict)


def redact_pii(text: str) -> RedactionResult:
    """Mask common PII patterns (email, phone number, student ID) before inference."""
    counts = {"email": 0, "student_id": 0, "phone": 0}

    def _replace(pattern: re.Pattern[str], token: str, category: str, value: str) -> str:
        replaced, n = pattern.subn(token, value)
        counts[category] += n
        return replaced

    sanitized = _replace(_EMAIL_PATTERN, "[REDACTED_EMAIL]", "email", text)
    sanitized = _replace(_STUDENT_ID_PATTERN, "[REDACTED_ID]", "student_id", sanitized)
    sanitized = _replace(_PHONE_PATTERN, "[REDACTED_PHONE]", "phone", sanitized)
    return RedactionResult(
        sanitized_text=sanitized,
        redacted_count=sum(counts.values()),
        counts_by_type=counts,
    )
