from dataclasses import replace
from pathlib import Path
import json
from src.config import get_settings
from src.ingestion import load_corpus, save_corpus
from src.runtime import current_engine
from src.security import sanitize_filename, safe_user_error

def test_portable_index(tmp_path):
    papers, chunks, figures = load_corpus()
    assert papers and chunks and figures
    target = tmp_path / "corpus.json"
    save_corpus(papers, chunks, figures, target)
    data = json.loads(target.read_text())
    assert all("/" not in f["image_path"] and chr(92) not in f["image_path"] for f in data["figures"])
    assert all(Path(f.image_path).is_file() for f in load_corpus(target)[2])
    assert not any(p.filename in {"12th_marksheet.pdf", "mohit_cv.pdf"} for p in papers)

def test_settings_and_cache():
    cfg = get_settings()
    a = current_engine(replace(cfg, gemini_api_key="session-one", llm_provider="gemini"))
    b = current_engine(replace(cfg, gemini_api_key="session-two", llm_provider="gemini"))
    assert a.retriever is b.retriever
    assert a.settings.gemini_api_key != b.settings.gemini_api_key
    assert replace(cfg, llm_provider="gemini", gemini_api_key="", openai_api_key="other").active_provider_name() == "offline"

def test_no_error_secret_and_windows_filename():
    assert sanitize_filename(r"C:\\private\\sample.pdf") == "sample.pdf"
    assert "secret-value" not in safe_user_error(ValueError("secret-value"))
