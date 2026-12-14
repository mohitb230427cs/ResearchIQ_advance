# ResearchIQ corrected edition

## Start (Windows PowerShell)
Open this extracted folder in VS Code. Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
python -m streamlit run app.py
```

Set `GEMINI_API_KEY` to your newly issued key, and `GEMINI_MODEL` to a model available to your account. `GEMINI_FALLBACK_MODEL` is optional. With no key the app works in offline extractive mode (no AI synthesis). Do not share `.env`. The old key has been omitted; revoke it yourself in your provider dashboard.

The nine original curated PDFs and their 767 text chunks and 116 referenced visual files are included. The original index was filtered to remove personal documents and its image paths converted to portable basenames. You do not have to re-ingest for the first run. To rebuild, use `python scripts/build_index.py`. To enable library uploads and re-ingestion through the UI, set `ALLOW_CORPUS_CHANGES=true` only on a trusted local/private instance and restart.

## Changes
- Removed the old `.env`, virtual environment, personal PDFs, and their indexed entries; removed stale evaluation results.
- Portable image paths and atomic JSON index writes; configurable data directory.
- Session-scoped provider and API key settings, without changes to process environment.
- Cached corpus and hybrid retrieval index, invalidated when corpus file changes; credentials not cached.
- Configurable Gemini fallback and retries on transient errors; sanitized error messages.
- Shared corpus read-only by default; prevent duplicate-name uploads and invalid extensions; bound API upload reads.
- Improved document metadata and prompt delimiter sanitization; scanned pages remain limited without OCR.
- Preserved Streamlit UI, FastAPI, BM25, TF-IDF/SVD, RRF and caption-based visual retrieval.
- Added fresh index build command and regression tests.

## Test and deploy
`python -m pytest -q` runs the tests. `python eval/run_eval.py` regenerates the evaluation metrics. For Streamlit Cloud, set main file `app.py`, configure root-level secrets, and keep the corpus read-only. Ensure you have redistribution rights before committing data/index and figures publicly. If you cannot redistribute them, obtain the papers and build the index on the target host using the scripts instead. Git excludes PDFs and secrets by default.

## Verification and limitations
Backend tests were run in offline mode, using the installed test environment and the original pure-Python rank-bm25 dependency. The original index was cleaned rather than regenerated from PDFs. Live Streamlit, Gemini/OpenAI requests, actual API quotas, and cloud deployment were not verified. The API has no authentication or rate limiting; do not expose it publicly without adding both, and do not allow corpus changes on untrusted multi-user deployments. Prompt-injection filtering is heuristic, not a guarantee. Figure selection/cropping is caption-based, not CLIP image embedding. No third-party paper licenses were independently verified.
