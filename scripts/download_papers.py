"""Download curated open-access research papers from data/catalogue.json into data/papers/."""

from __future__ import annotations

import sys
from pathlib import Path

import requests

# Allow running directly as `python scripts/download_papers.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.catalogue import CatalogueEntry, load_catalogue
from src.config import PAPERS_DIR, ensure_directories
from src.security import PDF_MAGIC_BYTES


def download_paper(entry: CatalogueEntry, timeout: int = 30) -> tuple[bool, str]:
    """Fetch a single open-access paper PDF and verify its PDF header."""
    ensure_directories()
    dest = PAPERS_DIR / entry.local_filename
    if dest.exists() and dest.stat().st_size > 1024:
        return True, f"Already present: {entry.local_filename}"

    headers = {"User-Agent": "ResearchIQ-Academic-Assistant/1.0"}
    try:
        resp = requests.get(entry.pdf_url, headers=headers, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        if not resp.content[:1024].lstrip().startswith(PDF_MAGIC_BYTES):
            return False, f"Skipped {entry.paper_id}: URL did not return a valid PDF."
        dest.write_bytes(resp.content)
        size_kb = len(resp.content) // 1024
        return True, f"Downloaded {entry.paper_id} -> {entry.local_filename} ({size_kb} KB)"
    except requests.RequestException as exc:
        return False, f"Failed {entry.paper_id} ({entry.pdf_url}): {exc}"


def download_all() -> list[tuple[str, bool, str]]:
    """Download all papers listed in data/catalogue.json."""
    topic, entries = load_catalogue()
    print(f"Topic: {topic} ({len(entries)} papers)")
    results: list[tuple[str, bool, str]] = []
    for entry in entries:
        ok, msg = download_paper(entry)
        print(f"[{'OK' if ok else 'ERR'}] {msg}")
        results.append((entry.paper_id, ok, msg))
    return results


if __name__ == "__main__":
    download_all()
