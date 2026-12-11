FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp/thyroid \
    HF_HOME=/tmp/thyroid/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends git=1:2.39.5-0+deb12u3 libgomp1=12.2.0-14+deb12u1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 thyroid \
    && useradd --uid 1000 --gid thyroid --home-dir /tmp/thyroid --no-create-home --shell /usr/sbin/nologin thyroid

COPY requirements-runtime.txt requirements-linux-cpu.lock /requirements/
RUN python -m pip --isolated install --no-cache-dir --only-binary=:all: \
        -c /requirements/requirements-linux-cpu.lock -r /requirements/requirements-runtime.txt \
    && python -m pip check

COPY app.py /app/
COPY src/ /app/src/

FROM base AS runtime
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

USER 1000:1000
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]

FROM base AS preparation
COPY requirements-prepare.txt /requirements/
RUN python -m pip --isolated install --no-cache-dir --only-binary=:all: \
        -c /requirements/requirements-linux-cpu.lock -r /requirements/requirements-prepare.txt \
    && python -m pip check

USER 1000:1000
ENTRYPOINT ["python", "-m", "src.search.prepare_artifacts"]
