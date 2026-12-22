"""Unit tests for PII redaction patterns and mixed-language edge cases."""

from __future__ import annotations

import pytest

from agentops_evaluator.pii import redact_pii


@pytest.mark.parametrize(
    ("raw_text", "expected_token"),
    [
        ("StudentID: AB-9921", "[REDACTED_ID]"),
        ("Student_ID#S202601", "[REDACTED_ID]"),
        ("学生ID: S-2026001です。", "[REDACTED_ID]"),
        ("私の学籍番号：2026-0001を確認してください。", "[REDACTED_ID]"),
    ],
)
def test_redact_pii_masks_mixed_language_student_ids(
    raw_text: str, expected_token: str
) -> None:
    result = redact_pii(raw_text)

    assert expected_token in result.sanitized_text
    assert result.redacted_count == 1
    assert result.counts_by_type == {"email": 0, "student_id": 1, "phone": 0}


def test_redact_pii_masks_japanese_adjacent_email_and_phone_formats() -> None:
    raw = (
        "連絡先はlearner.one@example.co.jpです。"
        "電話は +81-90-1234-5678 または (03) 5555-0199 にお願いします。"
    )
    result = redact_pii(raw)

    assert "learner.one@example.co.jp" not in result.sanitized_text
    assert "+81-90-1234-5678" not in result.sanitized_text
    assert "(03) 5555-0199" not in result.sanitized_text
    assert result.redacted_count == 3
    assert result.counts_by_type == {"email": 1, "student_id": 0, "phone": 2}


def test_redact_pii_avoids_false_positives_on_plain_words_and_dates() -> None:
    raw = "VALID: 12345 and ANDROID: 9876 on 2026-12-22 should remain intact."
    result = redact_pii(raw)

    assert result.sanitized_text == raw
    assert result.redacted_count == 0
    assert result.counts_by_type == {"email": 0, "student_id": 0, "phone": 0}
