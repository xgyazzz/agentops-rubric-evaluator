"""Unit tests for OpenAICompatibleProvider error handling and PII redaction."""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from agentops_evaluator.pipeline import EvaluationPipeline, load_rubric
from agentops_evaluator.providers import OpenAICompatibleProvider

ROOT = Path(__file__).resolve().parents[1]


class _FakeHTTPResponse:
    """Minimal context-manager mock for urllib.request.urlopen responses."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _chat_completion_bytes(results: list[dict[str, Any]]) -> bytes:
    payload = {"choices": [{"message": {"content": json.dumps({"results": results})}}]}
    return json.dumps(payload).encode("utf-8")


def test_openai_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTOPS_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Missing API key"):
        OpenAICompatibleProvider()


def test_openai_provider_clamps_scores_and_ignores_unknown_criteria() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    response_bytes = _chat_completion_bytes(
        [
            {"criterion_id": "thesis", "score": 99, "feedback": " Clear position. "},
            {"criterion_id": "evidence", "score": -2, "feedback": "Missing examples."},
            {"criterion_id": "unknown", "score": 5, "feedback": "Should be ignored."},
        ]
    )

    provider = OpenAICompatibleProvider(api_key="test-secret-key")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(response_bytes)):
        results = provider.evaluate("Sample sanitized text.", rubric)

    assert len(results) == 2
    assert results[0].criterion_id == "thesis"
    assert results[0].score == 4
    assert results[0].feedback == "Clear position."
    assert results[1].criterion_id == "evidence"
    assert results[1].score == 0


def test_pipeline_redacts_pii_before_openai_provider_call() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    submission = (
        "StudentID: ZX-4096\n"
        "Email: learner@example.org\n"
        "Phone: 080-5555-0199\n"
        "I believe clear evidence supports this position."
    )
    captured_requests: list[Any] = []

    def _fake_urlopen(req: Any, timeout: int = 30) -> _FakeHTTPResponse:
        captured_requests.append(req)
        return _FakeHTTPResponse(
            _chat_completion_bytes(
                [{"criterion_id": "thesis", "score": 3, "feedback": "Solid claim."}]
            )
        )

    pipeline = EvaluationPipeline(provider=OpenAICompatibleProvider(api_key="test-secret-key"))
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        report = pipeline.run(submission, rubric)

    assert report.provider == "openai-compatible"
    assert report.redacted_pii_count == 3
    assert len(captured_requests) == 1

    outbound_body = json.loads(captured_requests[0].data.decode("utf-8"))
    user_prompt = outbound_body["messages"][1]["content"]
    assert "learner@example.org" not in user_prompt
    assert "080-5555-0199" not in user_prompt
    assert "ZX-4096" not in user_prompt
    assert "[REDACTED_EMAIL]" in user_prompt
    assert "[REDACTED_PHONE]" in user_prompt
    assert "[REDACTED_ID]" in user_prompt


def test_openai_provider_handles_http_errors_without_leaking_key() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    secret = "sk-do-not-leak-this-key"
    provider = OpenAICompatibleProvider(api_key=secret)
    http_error = urllib.error.HTTPError(
        url="https://api.openai.com/v1/chat/completions",
        code=502,
        msg="Bad Gateway",
        hdrs=None,  # type: ignore[arg-type]
        fp=io.BytesIO(b"upstream error"),
    )

    with (
        patch("urllib.request.urlopen", side_effect=http_error),
        pytest.raises(RuntimeError, match="HTTP 502") as exc_info,
    ):
        provider.evaluate("Sanitized text.", rubric)

    assert secret not in str(exc_info.value)


def test_openai_provider_handles_url_error() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    provider = OpenAICompatibleProvider(api_key="test-secret-key")
    url_error = urllib.error.URLError("connection timed out")

    with (
        patch("urllib.request.urlopen", side_effect=url_error),
        pytest.raises(RuntimeError, match="connection timed out"),
    ):
        provider.evaluate("Sanitized text.", rubric)


@pytest.mark.parametrize(
    ("raw_body", "expected_message"),
    [
        (b"{not-json", "invalid JSON response"),
        (b'{"choices": []}', "missing completion content"),
        (b'{"choices": [{"message": {"content": "not-json"}}]}', "not valid JSON"),
        (
            _chat_completion_bytes([{"criterion_id": "thesis"}]),
            "Malformed criterion entry",
        ),
        (
            _chat_completion_bytes([{"criterion_id": "thesis", "score": True}]),
            "Invalid criterion score",
        ),
    ],
)
def test_openai_provider_rejects_malformed_responses(
    raw_body: bytes, expected_message: str
) -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    provider = OpenAICompatibleProvider(api_key="test-secret-key")

    with (
        patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(raw_body)),
        pytest.raises(RuntimeError, match=expected_message),
    ):
        provider.evaluate("Sanitized text.", rubric)


@pytest.mark.parametrize("bad_url", ["file:///etc/passwd", "not-a-url", "ftp://example.com/v1"])
def test_openai_provider_rejects_invalid_base_url(bad_url: str) -> None:
    with pytest.raises(ValueError, match="Invalid base_url"):
        OpenAICompatibleProvider(api_key="test-secret-key", base_url=bad_url)


@pytest.mark.parametrize("bad_timeout", [0, -5, True])
def test_openai_provider_rejects_invalid_timeout(bad_timeout: Any) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        OpenAICompatibleProvider(api_key="test-secret-key", timeout_seconds=bad_timeout)


def test_openai_provider_handles_read_timeout_without_leaking_key() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    secret = "sk-do-not-leak-timeout-key"
    provider = OpenAICompatibleProvider(api_key=secret, timeout_seconds=15)

    with (
        patch("urllib.request.urlopen", side_effect=TimeoutError("read timed out")),
        pytest.raises(RuntimeError, match="timed out after 15s") as exc_info,
    ):
        provider.evaluate("Sanitized text.", rubric)

    assert secret not in str(exc_info.value)


def test_openai_provider_rejects_duplicate_criterion_ids() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    response_bytes = _chat_completion_bytes(
        [
            {"criterion_id": "thesis", "score": 3, "feedback": "First pass."},
            {"criterion_id": "thesis", "score": 4, "feedback": "Duplicate entry."},
        ]
    )
    provider = OpenAICompatibleProvider(api_key="test-secret-key")

    with (
        patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(response_bytes)),
        pytest.raises(RuntimeError, match="Duplicate criterion_id"),
    ):
        provider.evaluate("Sanitized text.", rubric)
