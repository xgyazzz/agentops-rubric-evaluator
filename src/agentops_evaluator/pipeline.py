"""Core AgentOps evaluation pipeline orchestrating PII redaction and observability."""

from __future__ import annotations

import csv
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentops_evaluator.domain import (
    EvaluationReport,
    Rubric,
    _escape_markdown_cell,
    _format_pii_breakdown,
)
from agentops_evaluator.pii import redact_pii
from agentops_evaluator.providers import EvaluationProvider, RuleBasedMockProvider

_BATCH_SUBMISSION_EXTENSIONS = {".txt", ".md"}


@dataclass(frozen=True)
class BatchSummary:
    """Aggregated summary across multiple evaluated submissions."""

    rubric_id: str
    submission_count: int
    average_score: float
    total_redacted_pii: int
    reports: dict[str, EvaluationReport]
    total_redacted_pii_by_type: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize batch summary and per-submission reports to a JSON-ready dict."""
        return {
            "rubric_id": self.rubric_id,
            "submission_count": self.submission_count,
            "average_score": self.average_score,
            "total_redacted_pii": self.total_redacted_pii,
            "total_redacted_pii_by_type": dict(self.total_redacted_pii_by_type),
            "reports": {name: report.to_dict() for name, report in self.reports.items()},
        }

    def to_markdown(self) -> str:
        """Render the batch summary and per-submission breakdown as Markdown."""
        pii_detail = _format_pii_breakdown(self.total_redacted_pii_by_type)
        lines = [
            "# Batch Evaluation Summary",
            "",
            f"- **Rubric ID**: `{self.rubric_id}`",
            f"- **Submissions**: {self.submission_count}",
            f"- **Average Score**: {self.average_score:.2f}",
            f"- **Total Redacted PII Entities**: {self.total_redacted_pii}{pii_detail}",
            "",
            "## Submission Breakdown",
            "",
            "| Submission | Score | Ratio | Redacted PII | Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for name, report in self.reports.items():
            escaped_name = _escape_markdown_cell(name)
            lines.append(
                f"| {escaped_name} | {report.total_score} / {report.max_total_score} | "
                f"{report.score_ratio * 100:.1f}% | {report.redacted_pii_count} | "
                f"{report.latency_ms:.2f} |"
            )
        return "\n".join(lines) + "\n"

    def to_csv(self) -> str:
        """Render the batch summary as RFC 4180 CSV with one row per submission."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "rubric_id",
                "submission_id",
                "provider",
                "total_score",
                "max_total_score",
                "score_ratio",
                "redacted_pii_count",
                "latency_ms",
            ]
        )
        for name, report in self.reports.items():
            writer.writerow(
                [
                    self.rubric_id,
                    name,
                    report.provider,
                    report.total_score,
                    report.max_total_score,
                    report.score_ratio,
                    report.redacted_pii_count,
                    f"{report.latency_ms:.2f}",
                ]
            )
        return buffer.getvalue()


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
            redacted_pii_by_type=dict(redaction.counts_by_type),
        )

    def run_batch(self, submissions: dict[str, str], rubric: Rubric) -> BatchSummary:
        """Evaluate multiple named submissions and compute aggregate metrics."""
        if not submissions:
            raise ValueError("submissions must not be empty.")
        reports = {name: self.run(text, rubric) for name, text in submissions.items()}
        avg = round(sum(r.total_score for r in reports.values()) / len(reports), 2)
        total_pii = sum(r.redacted_pii_count for r in reports.values())
        total_pii_by_type: dict[str, int] = {}
        for report in reports.values():
            for category, count in report.redacted_pii_by_type.items():
                total_pii_by_type[category] = total_pii_by_type.get(category, 0) + count
        return BatchSummary(
            rubric_id=rubric.rubric_id,
            submission_count=len(reports),
            average_score=avg,
            total_redacted_pii=total_pii,
            reports=reports,
            total_redacted_pii_by_type=total_pii_by_type,
        )


def load_rubric(path: Path) -> Rubric:
    """Load a rubric JSON file from disk."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return Rubric.from_dict(data)


def load_submissions_dir(directory: Path) -> dict[str, str]:
    """Load sorted .txt and .md submission files from a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Submissions directory does not exist: {directory}")
    if not directory.is_dir():
        raise ValueError(f"Submissions path is not a directory: {directory}")

    files = sorted(
        (
            entry
            for entry in directory.iterdir()
            if entry.is_file() and entry.suffix.lower() in _BATCH_SUBMISSION_EXTENSIONS
        ),
        key=lambda entry: entry.name,
    )
    if not files:
        raise ValueError(f"No .txt or .md submission files found in: {directory}")
    return {entry.name: entry.read_text(encoding="utf-8") for entry in files}
