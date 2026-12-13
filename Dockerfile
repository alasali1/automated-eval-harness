# Automated Eval Harness: Streamlit dashboard (default), eval harness, and test suite in one image.
#
#   docker build -t eval-harness .
#   docker run --rm -p 8501:8501 -v "$PWD/results:/app/results" eval-harness            # dashboard
#   docker run --rm --env-file .env -v "$PWD/results:/app/results" eval-harness \
#       python -m src.harness                                                           # benchmark + gate
#   docker run --rm eval-harness pytest                                                 # offline tests
#
# Secrets are never baked into the image: pass OPENAI_API_KEY at runtime (--env-file .env or -e).

FROM python:3.11-slim AS base

# uv pinned to the version that produced uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1) Dependencies only (cached layer; reinstalls only when pyproject.toml / uv.lock change).
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

# 2) Application code, benchmark data, and tests.
COPY src/ ./src/
COPY data/ ./data/
COPY tests/ ./tests/
COPY .env.example README.md ./

# Non-root runtime user; results/ is the only writable path (mount a volume there to keep reports).
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/results/history \
    && chown -R app:app /app/results
USER app

# Streamlit runtime config (no browser, bind all interfaces, no telemetry).
ENV STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501
VOLUME ["/app/results"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "src/app.py"]
