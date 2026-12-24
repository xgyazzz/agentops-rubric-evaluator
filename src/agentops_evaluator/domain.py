"""Domain models for rubric-based evaluation."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, field
from typing import Any


def _require_non_empty_str(data: dict[str, Any], key: str, context: str) -> str:
    """Extract a required non-empty scalar string field from a mapping."""
    if key not in data:
        raise ValueError(f"{context} is missing required field '{key}'.")
    raw = data[key]
    if raw is None or isinstance(raw, (bool, dict, list)):
        raise ValueError(f"{context} field '{key}' must be a non-empty string.")
    value = str(raw).strip()
    if not value:
        raise ValueError(f"{context} field '{key}' must be a non-empty string.")
    return value


def _escape_markdown_cell(value: str) -> str:
    """Escape pipe characters and line breaks inside Markdown table cells."""
    return value.replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def _format_pii_breakdown(counts: dict[str, int]) -> str:
    """Format non-zero per-category PII counts for Markdown observability summaries."""
    parts = [f"{category}: {count}" for category, count in counts.items() if count > 0]
    return f" ({', '.join(parts)})" if parts else ""


@dataclass(frozen=True)
class Criterion:
    """Single evaluation criterion inside a rubric."""

    id: str
    name: str
    description: str
    max_score: int
    keywords: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Criterion:
        if not isinstance(data, dict):
            raise ValueError("Criterion entry must be a JSON object.")

        criterion_id = _require_non_empty_str(data, "id", "Criterion")
        name = _require_non_empty_str(data, "name", "Criterion")
        description = _require_non_empty_str(data, "description", "Criterion")

        if "max_score" not in data:
            raise ValueError("Criterion is missing required field 'max_score'.")
        raw_max = data["max_score"]
        if isinstance(raw_max, bool):
            raise ValueError("Criterion max_score must be a positive integer.")
        try:
            max_score = int(raw_max)
        except (TypeError, ValueError) as exc:
            raise ValueError("Criterion max_score must be a positive integer.") from exc
        if max_score <= 0:
            raise ValueError("Criterion max_score must be a positive integer.")

        raw_keywords = data.get("keywords", [])
        if isinstance(raw_keywords, str) or not isinstance(raw_keywords, (list, tuple)):
            raise ValueError("Criterion keywords must be a list of strings.")

        return cls(
            id=criterion_id,
            name=name,
            description=description,
            max_score=max_score,
            keywords=tuple(str(k) for k in raw_keywords),
        )


@dataclass(frozen=True)
class Rubric:
    """Structured rubric containing one or more criteria."""

    rubric_id: str
    title: str
    criteria: tuple[Criterion, ...]

    @property
    def max_total_score(self) -> int:
        return sum(c.max_score for c in self.criteria)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rubric:
        if not isinstance(data, dict):
            raise ValueError("Rubric payload must be a JSON object.")

        rubric_id = _require_non_empty_str(data, "rubric_id", "Rubric")
        title = _require_non_empty_str(data, "title", "Rubric")

        raw_criteria = data.get("criteria")
        if not isinstance(raw_criteria, list) or not raw_criteria:
            raise ValueError("Rubric must contain at least one criterion.")

        criteria = tuple(Criterion.from_dict(item) for item in raw_criteria)
        seen_ids: set[str] = set()
        for criterion in criteria:
            if criterion.id in seen_ids:
                raise ValueError(f"Duplicate criterion id in rubric: '{criterion.id}'.")
            seen_ids.add(criterion.id)

        return cls(
            rubric_id=rubric_id,
            title=title,
            criteria=criteria,
        )


@dataclass(frozen=True)
class CriterionResult:
    """Evaluation outcome for a single criterion."""

    criterion_id: str
    criterion_name: str
    score: int
    max_score: int
    feedback: str


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated evaluation report with observability metadata."""

    rubric_id: str
    rubric_title: str
    provider: str
    total_score: int
    max_total_score: int
    redacted_pii_count: int
    latency_ms: float
    results: list[CriterionResult] = field(default_factory=list)
    redacted_pii_by_type: dict[str, int] = field(default_factory=dict)

    @property
    def score_ratio(self) -> float:
        if self.max_total_score == 0:
            return 0.0
        return round(self.total_score / self.max_total_score, 4)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score_ratio"] = self.score_ratio
        return payload

    def to_markdown(self) -> str:
        pii_detail = _format_pii_breakdown(self.redacted_pii_by_type)
        lines = [
            f"# Evaluation Report: {self.rubric_title}",
            "",
            f"- **Rubric ID**: `{self.rubric_id}`",
            f"- **Provider**: `{self.provider}`",
            f"- **Total Score**: **{self.total_score} / {self.max_total_score}** "
            f"({self.score_ratio * 100:.1f}%)",
            f"- **Redacted PII Entities**: {self.redacted_pii_count}{pii_detail}",
            f"- **Latency**: {self.latency_ms:.2f} ms",
            "",
            "## Criterion Breakdown",
            "",
            "| Criterion | Score | Feedback |",
            "| :--- | :---: | :--- |",
        ]
        for item in self.results:
            name = _escape_markdown_cell(item.criterion_name)
            feedback = _escape_markdown_cell(item.feedback)
            lines.append(
                f"| {name} (`{item.criterion_id}`) | "
                f"{item.score} / {item.max_score} | {feedback} |"
            )
        return "\n".join(lines) + "\n"

    def to_csv(self) -> str:
        """Render the evaluation report as RFC 4180 CSV with one row per criterion."""
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(
            [
                "rubric_id",
                "provider",
                "criterion_id",
                "criterion_name",
                "score",
                "max_score",
                "feedback",
                "total_score",
                "max_total_score",
                "score_ratio",
                "redacted_pii_count",
                "latency_ms",
            ]
        )
        for item in self.results:
            writer.writerow(
                [
                    self.rubric_id,
                    self.provider,
                    item.criterion_id,
                    item.criterion_name,
                    item.score,
                    item.max_score,
                    item.feedback,
                    self.total_score,
                    self.max_total_score,
                    self.score_ratio,
                    self.redacted_pii_count,
                    f"{self.latency_ms:.2f}",
                ]
            )
        return buffer.getvalue()
