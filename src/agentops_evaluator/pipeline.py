"""Core AgentOps evaluation pipeline orchestrating PII redaction and observability."""

from __future__ import annotations

import json
import time
from pathlib import Path

from agentops_evaluator.domain import EvaluationReport, Rubric
from agentops_evaluator.pii import redact_pii
from agentops_evaluator.providers import EvaluationProvider, RuleBasedMockProvider


class EvaluationPipeline:
    """Runs PII redaction -> provider inference -> structured report aggregation."""

    def __init__(self, provider: EvaluationProvider | None = None) -> None:
        self.provider = provider or RuleBasedMockProvider()

    def run(self, submission_text: str, rubric: Rubric) -> EvaluationReport:
        start = time.perf_counter()
        redaction = redact_pii(submission_text)
        criterion_results = self.provider.evaluate(redaction.sanitized_text, rubric)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        total_score = sum(item.score for item in criterion_results)
        return EvaluationReport(
            rubric_id=rubric.rubric_id,
            rubric_title=rubric.title,
            provider=self.provider.name,
            total_score=total_score,
            max_total_score=rubric.max_total_score,
            redacted_pii_count=redaction.redacted_count,
            latency_ms=elapsed_ms,
            results=criterion_results,
        )


def load_rubric(path: Path) -> Rubric:
    """Load a rubric JSON file from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return Rubric.from_dict(data)
