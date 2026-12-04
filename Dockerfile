FROM python:3.15-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 flume \
    && useradd --uid 10001 --gid flume --no-create-home --shell /usr/sbin/nologin flume

COPY pyproject.toml README.md LICENSE CHANGELOG.md ./
COPY src ./src
COPY examples/demo.py examples/policy.txt ./examples/

RUN pip install --no-cache-dir . \
    && mkdir -p /data \
    && chown flume:flume /data

USER 10001:10001

EXPOSE 8080

STOPSIGNAL SIGTERM

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/livez', timeout=2)"]

CMD ["flume", "serve", "--host", "0.0.0.0", "--port", "8080"]
