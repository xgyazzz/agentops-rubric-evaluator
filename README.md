# agentops-rubric-evaluator

[![CI](https://github.com/xgyazzz/agentops-rubric-evaluator/actions/workflows/ci.yml/badge.svg)](https://github.com/xgyazzz/agentops-rubric-evaluator/actions/workflows/ci.yml)

A lightweight, modular **AgentOps** pipeline for rubric-based document evaluation with pre-inference **PII redaction**, pluggable LLM providers, **Docker** containerization, and **GitHub Actions CI**.

## Why This Project Exists

Automating rubric-based evaluation with LLMs introduces three engineering challenges:
1. **Privacy & Security**: Raw text often contains personally identifiable information (emails, phone numbers, IDs) that must never reach external LLM APIs.
2. **Testability & Reproducibility**: Pipelines tightly coupled to external APIs are hard to test in CI. Decoupling the provider interface enables deterministic local testing alongside production API calls.
3. **Operational Visibility**: Teams need structured reports, latency tracking, and automated CI checks on every change.

## Architecture

```mermaid
flowchart LR
    A["Submission Text + Rubric JSON"] --> B["PII Redaction Middleware"]
    B --> C{"EvaluationProvider Interface"}
    C --> D["RuleBasedMockProvider (Offline / CI)"]
    C --> E["OpenAICompatibleProvider (Env API Key)"]
    D --> F["EvaluationReport (Markdown / JSON / CSV + Latency & Redaction Metrics)"]
    E --> F
```

## Key Features
- **PII Redaction Middleware** (`src/agentops_evaluator/pii.py`): Automatically masks emails, phone numbers, and student IDs before inference and records the redacted count in the report.
- **Pluggable Provider Architecture** (`src/agentops_evaluator/providers.py`): Swap between deterministic offline evaluation (`mock`) and any OpenAI-compatible Chat Completions endpoint (`openai`) via environment variables—no secrets hardcoded.
- **Containerized Execution** (`Dockerfile`, `docker-compose.yml`): Runs as a non-root user (`appuser`) on `python:3.12-slim`.
- **Automated CI Pipeline** (`.github/workflows/ci.yml`): Runs Ruff lint, `pytest` unit tests, CLI smoke test, and Docker image build/run on every push and Pull Request.

## Quick Start

### 1. Local Python Setup
```bash
pip install -e ".[dev]"
pytest -v
```

Run the CLI against the included sample files (`--format` supports `markdown`, `json`, or `csv`):
```bash
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --format markdown
```

### 2. Using an OpenAI-Compatible API
```bash
export AGENTOPS_API_KEY="your-api-key"
export AGENTOPS_MODEL="gpt-4o-mini"
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --provider openai
```

### 3. Docker Execution
```bash
docker build -t agentops-rubric-evaluator .
docker run --rm agentops-rubric-evaluator
```

## Development Workflow
This repository follows a standard team development workflow:
1. Open an **Issue** describing the feature or bug.
2. Create a topic branch (`feat/...` or `fix/...`).
3. Commit changes and open a **Pull Request** targeting `main`.
4. Verify that **GitHub Actions CI** (lint, tests, Docker build) passes before merging.

## License
MIT
