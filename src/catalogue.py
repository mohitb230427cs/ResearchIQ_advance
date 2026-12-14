"""Paper catalogue management and metadata lookup."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from src.config import CATALOGUE_PATH, PAPERS_DIR


@dataclass
class CatalogueEntry:
    """Metadata record for a curated or user-uploaded research paper."""

    paper_id: str
    title: str
    authors: str
    year: int
    source_website: str
    identifier: str
    paper_type: str
    pdf_url: str
    abstract_url: str
    license: str
    local_filename: str
    has_visuals: bool = True
    visual_notes: str = ""

    def local_path(self) -> Path:
        return PAPERS_DIR / self.local_filename

    def is_downloaded(self) -> bool:
        path = self.local_path()
        return path.exists() and path.stat().st_size > 1024

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["downloaded"] = self.is_downloaded()
        return data


def load_catalogue(path: Path = CATALOGUE_PATH) -> tuple[str, list[CatalogueEntry]]:
    """Load the research topic and paper catalogue from disk."""
    if not path.exists():
        return "1. Advanced Retrieval-Augmented Generation (RAG)", []
    raw = json.loads(path.read_text(encoding="utf-8"))
    topic = raw.get("topic", "1. Advanced Retrieval-Augmented Generation (RAG)")
    entries = [CatalogueEntry(**item) for item in raw.get("papers", [])]
    return topic, entries


def match_catalogue_by_filename(filename: str, entries: list[CatalogueEntry]) -> CatalogueEntry | None:
    """Find a catalogue entry matching a local filename."""
    lower = filename.lower()
    for entry in entries:
        if entry.local_filename.lower() == lower:
            return entry
    return None
