"""Rewrite Laravel localhost URLs so Docker containers can reach the host."""

from __future__ import annotations


def rewrite_laravel_url(url: str | None) -> str | None:
    if not url:
        return url
    replacements = (
        ("http://127.0.0.1:", "http://host.docker.internal:"),
        ("https://127.0.0.1:", "https://host.docker.internal:"),
        ("http://localhost:", "http://host.docker.internal:"),
        ("https://localhost:", "https://host.docker.internal:"),
    )
    for old, new in replacements:
        if url.startswith(old):
            return new + url[len(old) :]
    return url
