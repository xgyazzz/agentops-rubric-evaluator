# agentops-rubric-evaluator

[![CI](https://github.com/xgyazzz/agentops-rubric-evaluator/actions/workflows/ci.yml/badge.svg)](https://github.com/xgyazzz/agentops-rubric-evaluator/actions/workflows/ci.yml)

[日本語](#日本語) | [English](#english)

---

## 日本語

推論前の **PII（個人情報）マスキング**、差し替え可能なLLMプロバイダ、**Docker** コンテナ実行、**GitHub Actions CI** を備えた、軽量でモジュラーなルーブリック評価向け **AgentOps** パイプラインです。

### 開発の背景（Why）

LLMを用いたルーブリック評価の自動化には、実務上3つの技術的課題があります。
1. **プライバシーとセキュリティ**: 生の提出テキストにはメールアドレス・電話番号・学籍番号などの個人情報が含まれることがあり、外部LLM APIへそのまま送信してはなりません。
2. **テスト容易性と再現性**: 外部APIに密結合したパイプラインはCIでテストしにくくなります。プロバイダ層をインターフェースで分離することで、本番API呼び出しと決定論的なローカル／CIテストを両立できます。
3. **運用の可視性**: チーム運用には構造化レポート（Markdown / JSON / CSV）、レイテンシ計測、変更ごとの自動CIチェックが不可欠です。

### アーキテクチャ

```mermaid
flowchart LR
    A["提出テキスト + ルーブリックJSON"] --> B["PIIマスキング・ミドルウェア"]
    B --> C{"EvaluationProvider インターフェース"}
    C --> D["RuleBasedMockProvider (オフライン / CI)"]
    C --> E["OpenAICompatibleProvider (環境変数APIキー)"]
    D --> F["EvaluationReport (Markdown / JSON / CSV + レイテンシ・マスク件数)"]
    E --> F
```

### 主な機能
- **PIIマスキング・ミドルウェア** (`src/agentops_evaluator/pii.py`): 推論前にメールアドレス・電話番号・学籍番号を自動で伏せ字化し、マスク件数をレポートに記録します。
- **差し替え可能なプロバイダ設計** (`src/agentops_evaluator/providers.py`): 環境変数のみで決定論的オフライン評価（`mock`）とOpenAI互換 Chat Completions エンドポイント（`openai`）を切り替え可能。シークレットのハードコードを防ぎます。
- **コンテナ実行対応** (`Dockerfile`, `docker-compose.yml`): `python:3.12-slim` 上で非rootユーザー（`appuser`）として安全に実行します。
- **自動CIパイプライン** (`.github/workflows/ci.yml`): すべての push / Pull Request で Ruff lint、`pytest` ユニットテスト、CLIスモークテスト、Dockerイメージのビルド＆実行を自動検証します。

### クイックスタート

#### 1. ローカル Python 環境
```bash
pip install -e ".[dev]"
pytest -v
```

同梱のサンプルファイルに対してCLIを実行（`--format` は `markdown` / `json` / `csv` に対応、`--submissions-dir` でフォルダ一括評価も可能）：
```bash
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --format markdown
```

#### 2. OpenAI互換APIを使う場合
```bash
export AGENTOPS_API_KEY="your-api-key"
export AGENTOPS_MODEL="gpt-4o-mini"
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --provider openai
```

#### 3. Docker で実行
```bash
docker build -t agentops-rubric-evaluator .
docker run --rm agentops-rubric-evaluator
```

### 開発ワークフロー
本リポジトリでは標準的なチーム開発フローを採用しています。
1. 機能追加や不具合内容を **Issue** として起票
2. トピックブランチ（`feat/...` または `fix/...`）を作成
3. 変更をコミットし、`main` 宛ての **Pull Request** を作成
4. **GitHub Actions CI**（lint・テスト・Dockerビルド）の通過を確認してからマージ

### ライセンス
MIT

---

## English

A lightweight, modular **AgentOps** pipeline for rubric-based document evaluation with pre-inference **PII redaction**, pluggable LLM providers, **Docker** containerization, and **GitHub Actions CI**.

### Why This Project Exists

Automating rubric-based evaluation with LLMs introduces three engineering challenges:
1. **Privacy & Security**: Raw text often contains personally identifiable information (emails, phone numbers, IDs) that must never reach external LLM APIs.
2. **Testability & Reproducibility**: Pipelines tightly coupled to external APIs are hard to test in CI. Decoupling the provider interface enables deterministic local testing alongside production API calls.
3. **Operational Visibility**: Teams need structured reports, latency tracking, and automated CI checks on every change.

### Architecture

```mermaid
flowchart LR
    A["Submission Text + Rubric JSON"] --> B["PII Redaction Middleware"]
    B --> C{"EvaluationProvider Interface"}
    C --> D["RuleBasedMockProvider (Offline / CI)"]
    C --> E["OpenAICompatibleProvider (Env API Key)"]
    D --> F["EvaluationReport (Markdown / JSON / CSV + Latency & Redaction Metrics)"]
    E --> F
```

### Key Features
- **PII Redaction Middleware** (`src/agentops_evaluator/pii.py`): Automatically masks emails, phone numbers, and student IDs before inference and records the redacted count in the report.
- **Pluggable Provider Architecture** (`src/agentops_evaluator/providers.py`): Swap between deterministic offline evaluation (`mock`) and any OpenAI-compatible Chat Completions endpoint (`openai`) via environment variables—no secrets hardcoded.
- **Containerized Execution** (`Dockerfile`, `docker-compose.yml`): Runs as a non-root user (`appuser`) on `python:3.12-slim`.
- **Automated CI Pipeline** (`.github/workflows/ci.yml`): Runs Ruff lint, `pytest` unit tests, CLI smoke test, and Docker image build/run on every push and Pull Request.

### Quick Start

#### 1. Local Python Setup
```bash
pip install -e ".[dev]"
pytest -v
```

Run the CLI against the included sample files (`--format` supports `markdown`, `json`, or `csv`; use `--submissions-dir` for batch directory evaluation):
```bash
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --format markdown
```

#### 2. Using an OpenAI-Compatible API
```bash
export AGENTOPS_API_KEY="your-api-key"
export AGENTOPS_MODEL="gpt-4o-mini"
agentops-eval \
  --rubric examples/rubric_essay.json \
  --submission examples/sample_submission.txt \
  --provider openai
```

#### 3. Docker Execution
```bash
docker build -t agentops-rubric-evaluator .
docker run --rm agentops-rubric-evaluator
```

### Development Workflow
This repository follows a standard team development workflow:
1. Open an **Issue** describing the feature or bug.
2. Create a topic branch (`feat/...` or `fix/...`).
3. Commit changes and open a **Pull Request** targeting `main`.
4. Verify that **GitHub Actions CI** (lint, tests, Docker build) passes before merging.

### License
MIT
