"""Pluggable evaluation providers (deterministic local mock & OpenAI-compatible API)."""

from __future__ import annotations

import json
import os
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

        req = urllib.request.Request(
            self.base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw: dict[str, Any] = json.loads(resp.read().decode("utf-8"))

        content = raw["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        by_id = {c.id: c for c in rubric.criteria}

        results: list[CriterionResult] = []
        for entry in parsed.get("results", []):
            cid = str(entry["criterion_id"])
            if cid not in by_id:
                continue
            criterion = by_id[cid]
            clamped = max(0, min(criterion.max_score, int(entry["score"])))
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
