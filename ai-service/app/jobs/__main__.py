"""Worker entrypoint: python -m app.jobs"""

import logging

import structlog

from app.jobs import handlers  # noqa: F401 - registers handlers on import
from app.jobs.dependencies import get_job_store
from app.jobs.worker import run_worker


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ]
    )
    run_worker(get_job_store(), idle_sleep_seconds=0.5)


if __name__ == "__main__":
    main()
