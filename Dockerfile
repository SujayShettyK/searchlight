# Searchlight web server (dashboard, family page, Twilio webhooks, search engine).
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# Dependencies first, so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY data/towns/sf_big ./data/towns/sf_big
RUN uv sync --frozen --no-dev

ENV SEARCHLIGHT_TOWN=data/towns/sf_big SEARCHLIGHT_DATA=/tmp/profiles
# Cloud Run sets PORT.
CMD ["sh", "-c", "exec .venv/bin/uvicorn searchlight.live.server:app --host 0.0.0.0 --port ${PORT:-8080} --log-level warning"]
