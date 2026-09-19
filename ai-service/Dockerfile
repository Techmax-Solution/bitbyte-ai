# The AI service, as one image running two different processes.
#
# The API and the queue worker share all their code and differ only in how they
# are started, so they share an image too. Building them separately would mean
# two things to keep in step and a real chance of deploying a worker whose
# handlers no longer match the API that enqueues for them.
#
#   API     docker run <image>                      (the default CMD)
#   Worker  docker run <image> python -m app.jobs
#
# Multi-stage, because the build needs compilers and pip and the runtime needs
# neither. Shipping them means a larger image and a much larger attack surface
# for no benefit.

# --- build ------------------------------------------------------------------------

FROM python:3.12-slim AS build

# Kept together: each RUN is a layer, and a separate cleanup layer cannot shrink
# what an earlier one already wrote.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Dependencies are installed into their own prefix so the runtime stage can copy
# exactly that and nothing else.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# Only the manifest first, so the dependency layer is reused whenever
# application code changes but dependencies do not - which is most rebuilds.
COPY pyproject.toml ./

# `.[dev]` is deliberately not installed. Test tooling in a production image is
# dead weight and one more thing to patch.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install .

# --- runtime ----------------------------------------------------------------------

FROM python:3.12-slim AS runtime

# curl is for the container healthcheck and nothing else. libpq is not needed:
# psycopg[binary] ships its own.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 bitbyte

COPY --from=build /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    # Keeps .pyc files out of the image and logs unbuffered, so container logs
    # appear when they happen rather than when a buffer fills.
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app
COPY --chown=bitbyte:bitbyte app ./app

# Non-root. Nothing here needs to write to disk or bind a privileged port, so
# there is no reason to run as root and every reason not to.
USER bitbyte

EXPOSE 8000

# Liveness only. `/health` says the process is up and deliberately checks
# nothing else - a probe that fails during a brief database blip would restart
# a container that was working fine. Readiness is `/ready`, and the platform
# should be pointed at that separately.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT}/health" || exit 1

# One worker process per container. Scaling is the platform's job, and letting
# uvicorn fork workers as well means two schedulers disagreeing about how much
# concurrency exists.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
