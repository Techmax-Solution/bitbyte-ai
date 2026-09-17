"""Try extraction on a real file, without Laravel or the job queue.

    python extract.py "C:/path/to/lecture.pdf"
    python extract.py "C:/path/to/deck.pptx" --full
    python extract.py "C:/path/to/notes.docx" --page 6
    python extract.py "C:/folder/of/materials" --summary

Material type is inferred from the extension. The point of this script is to
see what the system actually read from your own course materials, so the
default view shows one line per page with a text preview, and the flags open
up the detail.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from uuid import uuid4

from app.core.config import get_settings
from app.core.enums import MaterialType
from app.documents.pipeline import process_and_describe, summarise
from app.extraction.base import ExtractionError

EXTENSIONS = {
    ".pdf": MaterialType.PDF,
    ".pptx": MaterialType.PPTX,
    ".docx": MaterialType.DOCX,
}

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


def confidence_marker(value: float) -> str:
    """Show whether a unit may back a graded question."""
    threshold = get_settings().assessment_confidence_threshold
    if value >= threshold:
        return colour(f"{value:.2f}", GREEN)
    if value >= threshold * 0.6:
        return colour(f"{value:.2f}", YELLOW)
    return colour(f"{value:.2f}", RED)


def preview(text: str, width: int) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 3] + "..."


def unit_label(material_type: MaterialType) -> str:
    return {
        MaterialType.PPTX: "slide",
        MaterialType.DOCX: "section",
    }.get(material_type, "page")


def run_one(path: Path, args: argparse.Namespace) -> bool:
    """Extract one file and print what came out. Returns False on failure."""
    material_type = EXTENSIONS.get(path.suffix.lower())
    if material_type is None:
        print(colour(f"! {path.name}: unsupported type {path.suffix}", RED))
        return False

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n{BOLD}{path.name}{RESET} {DIM}({size_mb:.1f} MB, {material_type.value}){RESET}")

    try:
        units, document, result = process_and_describe(
            data=path.read_bytes(),
            material_type=material_type,
            course_uuid=uuid4(),
            material_uuid=uuid4(),
        )
    except ExtractionError as exc:
        print(colour(f"  REFUSED  {exc.code}", RED))
        if exc.detail:
            print(f"           {exc.detail}")
        return False

    summary = summarise(document, result)
    state = summary["processing_status"]
    state_colour = {"ready": GREEN, "partial": YELLOW}.get(state, RED)
    noun = unit_label(material_type)

    print(
        f"  state={colour(state, state_colour)}  "
        f"units={summary['total_source_units']}  "
        f"reliable={summary['reliable_source_units']}  "
        f"confidence={summary['overall_extraction_confidence']}  "
        f"ocr={'yes' if summary['ocr_used'] else 'no'}"
    )

    if summary["failed_locators"]:
        # Name the gaps where a number means nothing to the reader.
        descriptions = summary.get("gap_descriptions") or []
        print(colour(f"  {len(descriptions)} gap(s):", YELLOW))
        for line in descriptions:
            print(colour(f"    - {line}", YELLOW))

    if args.summary:
        return True

    print()
    for unit in units:
        if args.page and unit.locator_value != args.page:
            continue

        heading = unit.heading_path or ""
        print(
            f"  {unit.citation():<14} "
            f"conf {confidence_marker(unit.extraction_confidence)}  "
            f"{unit.content_type.value:<9} "
            f"{colour(preview(heading, 34), BOLD) if heading else ''}"
        )
        body = (
            unit.normalized_text
            if args.full
            else preview(unit.normalized_text, 96)
        )
        for line in body.split(chr(10)) if args.full else [body]:
            print(f"      {DIM}{line}{RESET}")
        if args.full:
            print()


    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract a real course file and show what was read."
    )
    parser.add_argument("path", help="File or folder to extract")
    parser.add_argument(
        "--full", action="store_true", help="Print complete text, not a preview"
    )
    parser.add_argument(
        "--page", type=int, help="Show only this page/slide/section number"
    )
    parser.add_argument(
        "--summary", action="store_true", help="Counts only, no text"
    )
    args = parser.parse_args()

    target = Path(args.path)
    if not target.exists():
        print(colour(f"Not found: {target}", RED))
        return 1

    if target.is_dir():
        files = sorted(
            p for p in target.iterdir() if p.suffix.lower() in EXTENSIONS
        )
        if not files:
            print(f"No PDF, PPTX or DOCX files in {target}")
            return 1
        failures = sum(not run_one(f, args) for f in files)
        print(f"\n{len(files) - failures}/{len(files)} extracted")
        return 1 if failures else 0

    return 0 if run_one(target, args) else 1


def _force_utf8_output() -> None:
    """Print UTF-8 regardless of the console's code page.

    Windows terminals default to cp1252, which cannot represent bullets, en
    dashes or curly quotes. Without this the tool renders correctly extracted
    text as "?" and makes a working extractor look broken.
    """
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass


def _silence_logs() -> None:
    """Extraction logs are noise here; the printed output is the point."""
    import logging

    import structlog

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING)
    )


if __name__ == "__main__":
    _force_utf8_output()
    _silence_logs()
    sys.exit(main())
