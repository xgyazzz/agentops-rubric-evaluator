FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Create non-root user for safer container execution
RUN useradd --create-home --shell /bin/bash appuser

COPY pyproject.toml README.md ./
COPY src ./src
COPY examples ./examples

RUN pip install --no-cache-dir . && chown -R appuser:appuser /app

USER appuser

ENTRYPOINT ["agentops-eval"]
CMD ["--rubric", "examples/rubric_essay.json", "--submission", "examples/sample_submission.txt"]
