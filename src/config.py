"""Central configuration loader using environment variables only (no hardcoded secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = Path(os.getenv("RESEARCHIQ_DATA_DIR", str(BASE_DIR / "data"))).expanduser().resolve()
PAPERS_DIR = DATA_DIR / "papers"
FIGURES_DIR = DATA_DIR / "figures"
INDEX_DIR = DATA_DIR / "index"
CATALOGUE_PATH = BASE_DIR / "data" / "catalogue.json"


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for directory in (DATA_DIR, PAPERS_DIR, FIGURES_DIR, INDEX_DIR):
        directory.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    """Runtime settings read from environment variables with safe defaults."""

    gemini_api_key: str = field(repr=False, default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "").strip() or "gemini-2.5-flash")
    openai_api_key: str = field(repr=False, default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").strip())
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini")
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower())
    gemini_fallback_model: str = field(default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "").strip())
    allow_corpus_changes: bool = field(default_factory=lambda: os.getenv("ALLOW_CORPUS_CHANGES", "false").lower() in {"true", "1", "yes"})
    chunk_size_words: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE_WORDS", "320")))
    chunk_overlap_words: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_WORDS", "60")))
    top_k_chunks: int = field(default_factory=lambda: int(os.getenv("TOP_K_CHUNKS", "6")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "25")))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def active_provider_name(self) -> str:
        """Determine which LLM provider will be used without exposing secret values."""
        if self.llm_provider == "offline":
            return "offline"
        if self.llm_provider == "gemini" and self.gemini_api_key and not self.gemini_api_key.startswith("your_"):
            return "gemini"
        if self.llm_provider == "openai" and self.openai_api_key:
            return "openai"
        if self.llm_provider != "auto":
            return "offline"
        if self.gemini_api_key and not self.gemini_api_key.startswith("your_"):
            return "gemini"
        if self.openai_api_key:
            return "openai"
        return "offline"


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings()
