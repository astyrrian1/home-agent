FROM python:3.12.11-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    XDG_CACHE_HOME=/tmp \
    HOME_AGENT_HOST=127.0.0.1 \
    HOME_AGENT_PORT=8193 \
    HOME_AGENT_DB_PATH=/data/home_agent.db \
    HOME_AGENT_OVERLAY_DIR=/overlay

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 homeagent \
    && useradd --system --uid 10001 --gid homeagent --home-dir /nonexistent --shell /usr/sbin/nologin homeagent \
    && mkdir -p /data /overlay \
    && chown 10001:10001 /data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY config/home-agent.example.yaml ./config/home-agent.example.yaml

RUN pip install --no-cache-dir .

USER 10001:10001

EXPOSE 8193

HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=20s \
  CMD ["python", "-m", "home_agent.healthcheck"]

CMD ["python", "-m", "home_agent"]
