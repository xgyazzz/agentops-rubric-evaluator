"""Domain models for rubric-based evaluation."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, field
from typing import Any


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
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data["description"]),
            max_score=int(data["max_score"]),
            keywords=tuple(str(k) for k in data.get("keywords", [])),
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
        criteria = tuple(Criterion.from_dict(item) for item in data["criteria"])
        if not criteria:
            raise ValueError("Rubric must contain at least one criterion.")
        return cls(
            rubric_id=str(data["rubric_id"]),
            title=str(data["title"]),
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
        lines = [
            f"# Evaluation Report: {self.rubric_title}",
            "",
            f"- **Rubric ID**: `{self.rubric_id}`",
            f"- **Provider**: `{self.provider}`",
            f"- **Total Score**: **{self.total_score} / {self.max_total_score}** "
            f"({self.score_ratio * 100:.1f}%)",
            f"- **Redacted PII Entities**: {self.redacted_pii_count}",
            f"- **Latency**: {self.latency_ms:.2f} ms",
            "",
            "## Criterion Breakdown",
            "",
            "| Criterion | Score | Feedback |",
            "| :--- | :---: | :--- |",
        ]
        for item in self.results:
            lines.append(
                f"| {item.criterion_name} (`{item.criterion_id}`) | "
                f"{item.score} / {item.max_score} | {item.feedback} |"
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
