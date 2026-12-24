"""Unit tests for PII redaction, pipeline execution, and CLI rendering."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import pytest

from agentops_evaluator.cli import main
from agentops_evaluator.domain import CriterionResult, EvaluationReport, Rubric
from agentops_evaluator.pii import redact_pii
from agentops_evaluator.pipeline import (
    BatchSummary,
    EvaluationPipeline,
    load_rubric,
    load_submissions_dir,
)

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


def test_rubric_rejects_duplicate_criterion_ids() -> None:
    payload = {
        "rubric_id": "dup-v1",
        "title": "Duplicate Test",
        "criteria": [
            {"id": "c1", "name": "First", "description": "Desc 1", "max_score": 3},
            {"id": "c1", "name": "Second", "description": "Desc 2", "max_score": 2},
        ],
    }

    with pytest.raises(ValueError, match="Duplicate criterion id"):
        Rubric.from_dict(payload)


@pytest.mark.parametrize(
    ("criterion_patch", "expected_message"),
    [
        ({"max_score": 0}, "positive integer"),
        ({"max_score": -3}, "positive integer"),
        ({"max_score": True}, "positive integer"),
        ({"keywords": "believe"}, "list of strings"),
        ({"id": "   "}, "non-empty string"),
    ],
)
def test_rubric_validates_criterion_fields(
    criterion_patch: dict[str, Any], expected_message: str
) -> None:
    criterion: dict[str, Any] = {
        "id": "c1",
        "name": "Clarity",
        "description": "Clear writing.",
        "max_score": 4,
    }
    criterion.update(criterion_patch)
    payload = {"rubric_id": "val-v1", "title": "Validation", "criteria": [criterion]}

    with pytest.raises(ValueError, match=expected_message):
        Rubric.from_dict(payload)


def test_report_to_markdown_escapes_pipes_and_newlines() -> None:
    report = EvaluationReport(
        rubric_id="md-v1",
        rubric_title="Markdown Escaping",
        provider="rule-based-mock",
        total_score=3,
        max_total_score=5,
        redacted_pii_count=0,
        latency_ms=0.5,
        results=[
            CriterionResult(
                criterion_id="c1",
                criterion_name="Logic | Flow",
                score=3,
                max_score=5,
                feedback="Good claim.\nAdd A | B comparison.",
            )
        ],
    )

    markdown = report.to_markdown()
    assert r"Logic \| Flow (`c1`)" in markdown
    assert r"Good claim. Add A \| B comparison." in markdown


def test_cli_returns_error_exit_code_for_missing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = main(
        [
            "--rubric",
            str(tmp_path / "missing_rubric.json"),
            "--submission",
            str(ROOT / "examples" / "sample_submission.txt"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err


def test_cli_returns_error_exit_code_for_invalid_rubric_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_rubric = tmp_path / "bad_rubric.json"
    bad_rubric.write_text("{invalid json", encoding="utf-8")

    exit_code = main(
        [
            "--rubric",
            str(bad_rubric),
            "--submission",
            str(ROOT / "examples" / "sample_submission.txt"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err


def test_cli_returns_error_exit_code_for_provider_runtime_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AGENTOPS_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    exit_code = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submission",
            str(ROOT / "examples" / "sample_submission.txt"),
            "--provider",
            "openai",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error: Missing API key." in captured.err


def test_batch_summary_exports_dict_markdown_and_csv() -> None:
    report = EvaluationReport(
        rubric_id="essay-v1",
        rubric_title="Essay",
        provider="rule-based-mock",
        total_score=8,
        max_total_score=10,
        redacted_pii_count=2,
        latency_ms=1.5,
    )
    summary = BatchSummary(
        rubric_id="essay-v1",
        submission_count=1,
        average_score=8.0,
        total_redacted_pii=2,
        reports={"sub | 1\n.txt": report},
    )

    payload = summary.to_dict()
    assert payload["rubric_id"] == "essay-v1"
    assert payload["submission_count"] == 1
    assert payload["reports"]["sub | 1\n.txt"]["score_ratio"] == 0.8

    markdown = summary.to_markdown()
    assert "# Batch Evaluation Summary" in markdown
    assert r"sub \| 1 .txt" in markdown

    rows = list(csv.DictReader(io.StringIO(summary.to_csv())))
    assert len(rows) == 1
    assert rows[0]["submission_id"] == "sub | 1\n.txt"
    assert rows[0]["total_score"] == "8"
    assert rows[0]["redacted_pii_count"] == "2"


def test_load_submissions_dir_loads_sorted_text_and_markdown_files(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("Second submission", encoding="utf-8")
    (tmp_path / "a.txt").write_text("First submission", encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    loaded = load_submissions_dir(tmp_path)
    assert list(loaded.keys()) == ["a.txt", "b.md"]
    assert loaded["a.txt"] == "First submission"
    assert loaded["b.md"] == "Second submission"


def test_load_submissions_dir_rejects_missing_non_dir_or_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_submissions_dir(tmp_path / "missing")

    single_file = tmp_path / "file.txt"
    single_file.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        load_submissions_dir(single_file)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No .txt or .md"):
        load_submissions_dir(empty_dir)


def test_cli_batch_mode_outputs_json_and_csv(tmp_path: Path) -> None:
    submissions_dir = tmp_path / "subs"
    submissions_dir.mkdir()
    sample = (ROOT / "examples" / "sample_submission.txt").read_text(encoding="utf-8")
    (submissions_dir / "01_sample.txt").write_text(sample, encoding="utf-8")
    (submissions_dir / "02_brief.md").write_text(
        "I believe research shows evidence. Therefore, we should act.",
        encoding="utf-8",
    )

    json_out = tmp_path / "batch.json"
    exit_json = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submissions-dir",
            str(submissions_dir),
            "--format",
            "json",
            "--output",
            str(json_out),
        ]
    )
    assert exit_json == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["submission_count"] == 2
    assert payload["total_redacted_pii"] == 3
    assert set(payload["reports"].keys()) == {"01_sample.txt", "02_brief.md"}

    csv_out = tmp_path / "batch.csv"
    exit_csv = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submissions-dir",
            str(submissions_dir),
            "--format",
            "csv",
            "--output",
            str(csv_out),
        ]
    )
    assert exit_csv == 0
    rows = list(csv.DictReader(io.StringIO(csv_out.read_text(encoding="utf-8"))))
    assert [row["submission_id"] for row in rows] == ["01_sample.txt", "02_brief.md"]


def test_cli_batch_mode_returns_error_for_empty_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    exit_code = main(
        [
            "--rubric",
            str(ROOT / "examples" / "rubric_essay.json"),
            "--submissions-dir",
            str(empty_dir),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error: No .txt or .md" in captured.err


def test_pipeline_records_redacted_pii_by_type_in_report_and_markdown() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    sample = (ROOT / "examples" / "sample_submission.txt").read_text(encoding="utf-8")

    report = EvaluationPipeline().run(sample, rubric)

    assert report.redacted_pii_by_type == {"email": 1, "student_id": 1, "phone": 1}
    assert report.to_dict()["redacted_pii_by_type"] == {"email": 1, "student_id": 1, "phone": 1}
    assert (
        "- **Redacted PII Entities**: 3 (email: 1, student_id: 1, phone: 1)"
        in report.to_markdown()
    )


def test_pipeline_batch_aggregates_redacted_pii_by_type() -> None:
    rubric = load_rubric(ROOT / "examples" / "rubric_essay.json")
    sample = (ROOT / "examples" / "sample_submission.txt").read_text(encoding="utf-8")
    extra = "Contact me at peer@example.org for more evidence."

    summary = EvaluationPipeline().run_batch(
        {"sub_a": sample, "sub_b": extra},
        rubric,
    )

    assert summary.total_redacted_pii == 4
    assert summary.total_redacted_pii_by_type == {"email": 2, "student_id": 1, "phone": 1}
    assert summary.to_dict()["total_redacted_pii_by_type"] == {
        "email": 2,
        "student_id": 1,
        "phone": 1,
    }
    assert (
        "- **Total Redacted PII Entities**: 4 (email: 2, student_id: 1, phone: 1)"
        in summary.to_markdown()
    )


def test_report_markdown_omits_pii_breakdown_when_zero_or_empty() -> None:
    report = EvaluationReport(
        rubric_id="zero-pii",
        rubric_title="Zero PII",
        provider="rule-based-mock",
        total_score=5,
        max_total_score=5,
        redacted_pii_count=0,
        latency_ms=0.2,
        redacted_pii_by_type={"email": 0, "student_id": 0, "phone": 0},
    )

    assert "- **Redacted PII Entities**: 0\n" in report.to_markdown()
