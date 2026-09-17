"""Verify the Azure Document Intelligence credentials and see what it returns.

    python check_azure.py                     # credentials only
    python check_azure.py "C:/path/file.pdf"  # read a real document

Deliberately separate from the extraction pipeline: this answers "do my keys
work and is the output any good" before any of it is wired in.
"""

from __future__ import annotations

import sys
from pathlib import Path

GREEN, YELLOW, RED, DIM, BOLD, RESET = (
    "\033[32m",
    "\033[33m",
    "\033[31m",
    "\033[2m",
    "\033[1m",
    "\033[0m",
)


def colour(text: str, code: str) -> str:
    return f"{code}{text}{RESET}"


def load_settings() -> tuple[str, str] | None:
    """Read the endpoint and key, explaining precisely what is missing."""
    import os

    from dotenv import load_dotenv

    load_dotenv()
    endpoint = os.getenv("AZURE_DOCINT_ENDPOINT", "").strip()
    key = os.getenv("AZURE_DOCINT_KEY", "").strip()

    missing = [
        name
        for name, value in [
            ("AZURE_DOCINT_ENDPOINT", endpoint),
            ("AZURE_DOCINT_KEY", key),
        ]
        if not value
    ]
    if missing:
        print(colour(f"Missing in .env: {', '.join(missing)}", RED))
        print()
        print("Add to ai-service/.env, from Keys and Endpoint in the Azure portal:")
        print("  AZURE_DOCINT_ENDPOINT=https://<resource>.cognitiveservices.azure.com/")
        print("  AZURE_DOCINT_KEY=<your key>")
        return None

    if not endpoint.startswith("https://"):
        print(colour(f"Endpoint looks wrong: {endpoint}", RED))
        print("It should start with https:// and end with .azure.com/")
        return None

    print(f"endpoint: {DIM}{endpoint}{RESET}")
    print(f"key     : {DIM}{key[:6]}...{key[-4:]} ({len(key)} chars){RESET}")
    return endpoint, key


def analyse(endpoint: str, key: str, path: Path) -> int:
    """Run one document through the Read model and summarise what came back."""
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
    from azure.core.credentials import AzureKeyCredential
    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
    )

    client = DocumentIntelligenceClient(endpoint, AzureKeyCredential(key))

    print(f"\nreading {BOLD}{path.name}{RESET} ...")
    try:
        poller = client.begin_analyze_document(
            "prebuilt-read",
            AnalyzeDocumentRequest(bytes_source=path.read_bytes()),
        )
        result = poller.result()
    except ClientAuthenticationError:
        print(colour("  Authentication failed: the key is wrong for this endpoint.", RED))
        return 1
    except HttpResponseError as exc:
        print(colour(f"  Azure rejected the request: {exc.status_code}", RED))
        print(f"  {exc.message.splitlines()[0] if exc.message else ''}")
        if exc.status_code == 404:
            print("  A 404 usually means the endpoint URL is not a Document")
            print("  Intelligence resource. Check it in the portal.")
        return 1

    pages = result.pages or []
    print(colour(f"  OK - {len(pages)} page(s) read", GREEN))

    for page in pages:
        lines = page.lines or []
        words = page.words or []
        confidences = [w.confidence for w in words if w.confidence is not None]
        mean = sum(confidences) / len(confidences) if confidences else 0.0

        marker = GREEN if mean >= 0.75 else YELLOW if mean >= 0.5 else RED
        print(
            f"\n  page {page.page_number}: {len(lines)} lines, "
            f"{len(words)} words, mean confidence "
            f"{colour(f'{mean:.3f}', marker)}"
        )
        for line in lines[:4]:
            print(f"    {DIM}{line.content[:88]}{RESET}")
        if len(lines) > 4:
            print(f"    {DIM}... {len(lines) - 4} more lines{RESET}")

    # Whether this material could back a graded question is the number that
    # matters downstream, so surface it here rather than burying it.
    all_words = [w for page in pages for w in (page.words or [])]
    low = [w for w in all_words if (w.confidence or 0) < 0.75]
    if all_words:
        print(
            f"\n  {len(low)}/{len(all_words)} words below the 0.75 "
            "assessment threshold"
        )
    return 0


def main() -> int:
    settings = load_settings()
    if settings is None:
        return 1
    endpoint, key = settings

    if len(sys.argv) < 2:
        print(colour("\nCredentials present. Pass a file to test a real read:", GREEN))
        print('  python check_azure.py "C:/Users/.../interview.pdf"')
        return 0

    path = Path(sys.argv[1])
    if not path.is_file():
        print(colour(f"Not found: {path}", RED))
        return 1
    return analyse(endpoint, key, path)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    sys.exit(main())
