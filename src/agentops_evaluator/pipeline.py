"""Core AgentOps evaluation pipeline orchestrating PII redaction and observability."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from agentops_evaluator.domain import EvaluationReport, Rubric
from agentops_evaluator.pii import redact_pii
from agentops_evaluator.providers import EvaluationProvider, RuleBasedMockProvider


@dataclass(frozen=True)
class BatchSummary:
    """Aggregated summary across multiple evaluated submissions."""

    rubric_id: str
    submission_count: int
    average_score: float
    total_redacted_pii: int
    reports: dict[str, EvaluationReport]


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

    def run_batch(self, submissions: dict[str, str], rubric: Rubric) -> BatchSummary:
        """Evaluate multiple named submissions and compute aggregate metrics."""
        if not submissions:
            raise ValueError("submissions must not be empty.")
        reports = {name: self.run(text, rubric) for name, text in submissions.items()}
        avg = round(sum(r.total_score for r in reports.values()) / len(reports), 2)
        total_pii = sum(r.redacted_pii_count for r in reports.values())
        return BatchSummary(
            rubric_id=rubric.rubric_id,
            submission_count=len(reports),
            average_score=avg,
            total_redacted_pii=total_pii,
            reports=reports,
        )


def load_rubric(path: Path) -> Rubric:
    """Load a rubric JSON file from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return Rubric.from_dict(data)
