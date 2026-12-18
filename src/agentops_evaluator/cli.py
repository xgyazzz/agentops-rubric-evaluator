"""Command-line interface for agentops-rubric-evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentops_evaluator.domain import EvaluationReport
from agentops_evaluator.pipeline import EvaluationPipeline, load_rubric
from agentops_evaluator.providers import (
    EvaluationProvider,
    OpenAICompatibleProvider,
    RuleBasedMockProvider,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentops-eval",
        description="Evaluate a text submission against a JSON rubric with PII redaction.",
    )
    parser.add_argument("--rubric", type=Path, required=True, help="Path to rubric JSON file.")
    parser.add_argument(
        "--submission", type=Path, required=True, help="Path to text submission file."
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "openai"],
        default="mock",
        help="Evaluation backend provider (default: mock).",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json", "csv"],
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument("--output", type=Path, help="Optional file path to save the report.")
    return parser


def _resolve_provider(name: str) -> EvaluationProvider:
    if name == "mock":
        return RuleBasedMockProvider()
    if name == "openai":
        return OpenAICompatibleProvider()
    raise ValueError(f"Unsupported provider: {name}")


def _render_report(report: EvaluationReport, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n"
    if fmt == "csv":
        return report.to_csv()
    if fmt == "markdown":
        return report.to_markdown()
    raise ValueError(f"Unsupported output format: {fmt}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        rubric = load_rubric(args.rubric)
        submission_text = args.submission.read_text(encoding="utf-8")
        pipeline = EvaluationPipeline(provider=_resolve_provider(args.provider))
        report = pipeline.run(submission_text, rubric)
        rendered = _render_report(report, args.format)

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered, encoding="utf-8", newline="")
        else:
            sys.stdout.write(rendered)
    except (OSError, ValueError, RuntimeError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
