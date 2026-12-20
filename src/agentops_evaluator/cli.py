"""Command-line interface for agentops-rubric-evaluator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentops_evaluator.domain import EvaluationReport
from agentops_evaluator.pipeline import (
    BatchSummary,
    EvaluationPipeline,
    load_rubric,
    load_submissions_dir,
)
from agentops_evaluator.providers import (
    EvaluationProvider,
    OpenAICompatibleProvider,
    RuleBasedMockProvider,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentops-eval",
        description="Evaluate text submissions against a JSON rubric with PII redaction.",
    )
    parser.add_argument("--rubric", type=Path, required=True, help="Path to rubric JSON file.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--submission", type=Path, help="Path to a single text submission file."
    )
    input_group.add_argument(
        "--submissions-dir",
        type=Path,
        help="Path to a directory of .txt/.md submissions for batch evaluation.",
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


def _render_output(result: EvaluationReport | BatchSummary, fmt: str) -> str:
    if fmt == "json":
        return json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"
    if fmt == "csv":
        return result.to_csv()
    if fmt == "markdown":
        return result.to_markdown()
    raise ValueError(f"Unsupported output format: {fmt}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        rubric = load_rubric(args.rubric)
        pipeline = EvaluationPipeline(provider=_resolve_provider(args.provider))
        if args.submissions_dir is not None:
            submissions = load_submissions_dir(args.submissions_dir)
            result: EvaluationReport | BatchSummary = pipeline.run_batch(submissions, rubric)
        else:
            submission_text = args.submission.read_text(encoding="utf-8")
            result = pipeline.run(submission_text, rubric)
        rendered = _render_output(result, args.format)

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
