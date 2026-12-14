"""Unit tests for PII redaction, pipeline execution, and CLI rendering."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

from agentops_evaluator.cli import main
from agentops_evaluator.domain import CriterionResult, EvaluationReport, Rubric
from agentops_evaluator.pii import redact_pii
from agentops_evaluator.pipeline import EvaluationPipeline, load_rubric

ROOT = Path(__file__).resolve().parents[1]


def test_redact_pii_masks_email_phone_and_student_id() -> None:
    raw = "StudentID: AB-9921, email: alice@example.com, tel: 090-1234-5678."
    result = redact_pii(raw)

    assert "alice@example.com" not in result.sanitized_text
    assert "090-1234-5678" not in result.sanitized_text
    assert "AB-9921" not in result.sanitized_text
    assert result.redacted_count == 3


def test_pipeline_evaluates_sample_submission_with_pii_redaction() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    submission = (ROOT / "examples" / "sample_submission.txt").read_text(encoding="utf-8")

    report = EvaluationPipeline().run(submission, rubric)

    assert report.rubric_id == "essay-v1"
    assert report.max_total_score == 10
    assert 0 < report.total_score <= report.max_total_score
    assert report.redacted_pii_count == 3
    assert report.latency_ms >= 0.0
    assert len(report.results) == 3


def test_cli_outputs_valid_json(tmp_path: Path) -> None:
    out_file = tmp_path / "report.json"
    exit_code = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submission",
            str(ROOT / "examples" / "sample_submission.txt"),
            "--format",
            "json",
            "--output",
            str(out_file),
        ]
    )

    assert exit_code == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["rubric_id"] == "essay-v1"
    assert payload["redacted_pii_count"] == 3
    assert 0.0 <= payload["score_ratio"] <= 1.0


def test_rubric_requires_criteria() -> None:
    try:
        Rubric.from_dict({"rubric_id": "empty", "title": "Empty", "criteria": []})
    except ValueError as exc:
        assert "at least one criterion" in str(exc)
    else:
        raise AssertionError("Expected ValueError for empty criteria.")


def test_pipeline_batch_evaluation_aggregates_scores_and_pii() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    sample = (ROOT / "examples" / "sample_submission.txt").read_text(encoding="utf-8")
    summary = EvaluationPipeline().run_batch(
        {
            "sub_a": sample,
            "sub_b": "I believe research shows clear evidence. In conclusion, we should act.",
        },
        rubric,
    )

    assert summary.submission_count == 2
    assert summary.total_redacted_pii == 3
    assert summary.average_score > 0
    assert set(summary.reports.keys()) == {"sub_a", "sub_b"}


def test_report_to_csv_escapes_special_characters() -> None:
    report = EvaluationReport(
        rubric_id="essay-v1",
        rubric_title="Argumentative Essay",
        provider="rule-based-mock",
        total_score=4,
        max_total_score=5,
        redacted_pii_count=1,
        latency_ms=1.25,
        results=[
            CriterionResult(
                criterion_id="c1",
                criterion_name="Evidence",
                score=4,
                max_score=5,
                feedback='Strong claim, clear "evidence" cited.',
            )
        ],
    )

    rows = list(csv.DictReader(io.StringIO(report.to_csv())))
    assert len(rows) == 1
    assert rows[0]["rubric_id"] == "essay-v1"
    assert rows[0]["criterion_id"] == "c1"
    assert rows[0]["score"] == "4"
    assert rows[0]["max_score"] == "5"
    assert rows[0]["feedback"] == 'Strong claim, clear "evidence" cited.'
    assert rows[0]["redacted_pii_count"] == "1"
    assert rows[0]["latency_ms"] == "1.25"


def test_cli_outputs_valid_csv(tmp_path: Path) -> None:
    out_file = tmp_path / "report.csv"
    exit_code = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submission",
            str(ROOT / "examples" / "sample_submission.txt"),
            "--format",
            "csv",
            "--output",
            str(out_file),
        ]
    )

    assert exit_code == 0
    rows = list(csv.DictReader(io.StringIO(out_file.read_text(encoding="utf-8"))))
    assert len(rows) == 3
    assert all(row["rubric_id"] == "essay-v1" for row in rows)
    assert all(row["redacted_pii_count"] == "3" for row in rows)
