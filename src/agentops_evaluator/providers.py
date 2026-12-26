"""Pluggable evaluation providers (deterministic local mock & OpenAI-compatible API)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from typing import Any

from agentops_evaluator.domain import Criterion, CriterionResult, Rubric


class EvaluationProvider(ABC):
    """Abstract interface for rubric evaluation backends."""

    name: str = "base"

    @abstractmethod
    def evaluate(self, text: str, rubric: Rubric) -> list[CriterionResult]:
        """Evaluate sanitized text against a rubric."""


class RuleBasedMockProvider(EvaluationProvider):
    """Deterministic local provider for offline demos, unit tests, and CI."""

    name = "rule-based-mock"

    def evaluate(self, text: str, rubric: Rubric) -> list[CriterionResult]:
        lowered = text.lower()
        word_count = len(text.split())
        results: list[CriterionResult] = []

        for criterion in rubric.criteria:
            score, feedback = self._score_criterion(lowered, word_count, criterion)
            results.append(
                CriterionResult(
                    criterion_id=criterion.id,
                    criterion_name=criterion.name,
                    score=score,
                    max_score=criterion.max_score,
                    feedback=feedback,
                )
            )
        return results

    @staticmethod
    def _score_criterion(
        lowered_text: str, word_count: int, criterion: Criterion
    ) -> tuple[int, str]:
        if criterion.keywords:
            matched = [kw for kw in criterion.keywords if kw.lower() in lowered_text]
            ratio = len(matched) / len(criterion.keywords)
            score = min(criterion.max_score, max(0, round(criterion.max_score * ratio)))
            if matched:
                feedback = f"Matched key indicators: {', '.join(matched)}."
            else:
                feedback = "No expected rubric indicators found; consider addressing this point."
            return score, feedback

        # Fallback length/completeness heuristic when no keywords are specified.
        if word_count >= 60:
            return criterion.max_score, "Sufficient depth and clarity for this criterion."
        if word_count >= 25:
            half = max(1, criterion.max_score // 2)
            return half, "Partially addressed; expand supporting details."
        return 0, "Response is too brief to evaluate this criterion."


class OpenAICompatibleProvider(EvaluationProvider):
    """Calls an OpenAI-compatible Chat Completions endpoint using environment credentials."""

    name = "openai-compatible"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: int = 30,
    ) -> None:
        self.api_key = api_key or os.getenv("AGENTOPS_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = (
            base_url
            or os.getenv("AGENTOPS_BASE_URL")
            or "https://api.openai.com/v1/chat/completions"
        )
        self.model = model or os.getenv("AGENTOPS_MODEL") or "gpt-4o-mini"
        self.timeout_seconds = timeout_seconds

        if not self.api_key:
            raise RuntimeError(
                "Missing API key. Set AGENTOPS_API_KEY or OPENAI_API_KEY in your environment."
            )
        parsed_url = urllib.parse.urlparse(self.base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("Invalid base_url: expected an http:// or https:// URL.")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, int)
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive integer.")

    def evaluate(self, text: str, rubric: Rubric) -> list[CriterionResult]:
        rubric_spec = [
            {
                "id": c.id,
                "name": c.name,
                "description": c.description,
                "max_score": c.max_score,
            }
            for c in rubric.criteria
        ]
        prompt = (
            "Evaluate the following sanitized submission strictly according to the rubric.\n"
            "Return valid JSON with key 'results' as a list of objects containing "
            "'criterion_id', 'score' (integer), and 'feedback' (string).\n\n"
            f"Rubric:\n{json.dumps(rubric_spec, ensure_ascii=False)}\n\n"
            f"Submission:\n{text}"
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict, consistent rubric evaluator.",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")

        raw = self._post_chat_completion(body)
        return self._parse_response(raw, rubric)

    def _post_chat_completion(self, body: bytes) -> dict[str, Any]:
        """Send a chat completion request and decode the JSON response."""
        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                payload = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"LLM API request failed with HTTP {exc.code}.") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"LLM API request failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RuntimeError(
                f"LLM API request timed out after {self.timeout_seconds}s."
            ) from exc
        except UnicodeDecodeError as exc:
            raise RuntimeError("LLM API returned undecodable response bytes.") from exc

        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise RuntimeError("LLM API returned invalid JSON response.") from exc

        if not isinstance(decoded, dict):
            raise RuntimeError("LLM API response must be a JSON object.")
        return decoded

    @staticmethod
    def _parse_response(raw: dict[str, Any], rubric: Rubric) -> list[CriterionResult]:
        """Parse and clamp criterion scores from a chat completion response."""
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM API response is missing completion content.") from exc

        if not isinstance(content, str):
            raise RuntimeError("LLM API completion content must be a JSON string.")

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise RuntimeError("LLM API completion content is not valid JSON.") from exc

        if not isinstance(parsed, dict):
            raise RuntimeError("LLM API completion payload must be a JSON object.")

        entries = parsed.get("results", [])
        if not isinstance(entries, list):
            raise RuntimeError("LLM API 'results' field must be a list.")

        by_id = {c.id: c for c in rubric.criteria}
        seen_ids: set[str] = set()
        results: list[CriterionResult] = []
        for entry in entries:
            if not isinstance(entry, dict) or "criterion_id" not in entry or "score" not in entry:
                raise RuntimeError("Malformed criterion entry in LLM API response.")

            cid = str(entry["criterion_id"])
            if cid not in by_id:
                continue
            if cid in seen_ids:
                raise RuntimeError(f"Duplicate criterion_id in LLM API response: '{cid}'.")
            seen_ids.add(cid)

            raw_score = entry["score"]
            if isinstance(raw_score, bool):
                raise RuntimeError("Invalid criterion score in LLM API response.")
            try:
                parsed_score = int(raw_score)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("Invalid criterion score in LLM API response.") from exc

            criterion = by_id[cid]
            clamped = max(0, min(criterion.max_score, parsed_score))
            results.append(
                CriterionResult(
                    criterion_id=criterion.id,
                    criterion_name=criterion.name,
                    score=clamped,
                    max_score=criterion.max_score,
                    feedback=str(entry.get("feedback", "")).strip(),
                )
            )
        return results
