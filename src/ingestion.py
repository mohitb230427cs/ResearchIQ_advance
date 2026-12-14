"""PDF ingestion, multi-column text extraction, figure/table linking, and section-aware chunking."""

from __future__ import annotations

import json
import os
import tempfile
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from src.catalogue import CatalogueEntry, load_catalogue, match_catalogue_by_filename
from src.config import FIGURES_DIR, INDEX_DIR, PAPERS_DIR, ensure_directories, get_settings

SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,70}|Abstract|Introduction|Related Work|"
    r"Methodology|Method|Approach|Architecture|Experiments?|Evaluation|Results|"
    r"Discussion|Limitations?|Conclusion|References|Appendix)\b",
    re.I,
)
CAPTION_RE = re.compile(
    r"^(Figure|Fig\.?|Table|Tab\.?)\s+(\d+[A-Za-z]?)\s*[:.\-]?\s*(.*)",
    re.I | re.S,
)
REF_MENTION_RE = re.compile(r"\b(Figure|Fig\.?|Table|Tab\.?)\s+(\d+[A-Za-z]?)\b", re.I)


class IngestionError(Exception):
    """Safe user-facing exception for malformed or unreadable PDFs."""


@dataclass
class TextChunk:
    """Searchable text chunk with full provenance and figure cross-references."""

    chunk_id: str
    paper_id: str
    paper_title: str
    page_number: int
    section: str
    text: str
    figure_refs: list[str] = field(default_factory=list)
    needs_ocr: bool = False


@dataclass
class FigureRecord:
    """Visual artifact (figure, diagram, chart, or table) linked to its caption and paper context."""

    figure_id: str
    paper_id: str
    paper_title: str
    page_number: int
    kind: str  # "Figure" or "Table"
    label: str  # e.g. "Figure 2" or "Table 1"
    caption: str
    image_path: str
    table_markdown: str = ""
    nearby_text: str = ""


@dataclass
class PaperRecord:
    """Summary metadata of an ingested PDF document."""

    paper_id: str
    title: str
    authors: str
    year: int
    source_website: str
    identifier: str
    filename: str
    page_count: int
    chunk_count: int
    figure_count: int
    scanned_pages: list[int] = field(default_factory=list)


def _normalize_label(kind_raw: str, num: str) -> tuple[str, str]:
    kind = "Table" if kind_raw.lower().startswith("tab") else "Figure"
    return kind, f"{kind} {num}"


def _sort_blocks_reading_order(blocks: list[tuple[Any, ...]], page_width: float) -> list[tuple[Any, ...]]:
    """Order text blocks cleanly across single-column headers and two-column paper layouts."""
    text_blocks = [b for b in blocks if len(b) >= 5 and str(b[4]).strip()]
    mid = page_width * 0.5
    left, right, spanning = [], [], []

    for blk in text_blocks:
        x0, y0, x1, _y1 = blk[0], blk[1], blk[2], blk[3]
        width = x1 - x0
        if width > page_width * 0.58 or (x0 < mid - 20 and x1 > mid + 20):
            spanning.append(blk)
        elif x1 <= mid + 25:
            left.append(blk)
        else:
            right.append(blk)

    # Top spanning blocks (title/abstract) before columns, bottom spanning (footnotes) after
    top_span = sorted([b for b in spanning if b[1] < 220], key=lambda b: (round(b[1], 1), b[0]))
    mid_span = sorted([b for b in spanning if b[1] >= 220], key=lambda b: (round(b[1], 1), b[0]))
    left.sort(key=lambda b: (round(b[1], 1), b[0]))
    right.sort(key=lambda b: (round(b[1], 1), b[0]))
    return top_span + left + right + mid_span


def _extract_tables_markdown(page: fitz.Page) -> list[str]:
    """Extract structured tables as Markdown using PyMuPDF when available."""
    markdown_tables: list[str] = []
    try:
        finder = page.find_tables()
        for table in getattr(finder, "tables", []):
            rows = table.extract()
            if not rows or len(rows) < 2:
                continue
            cleaned_rows = [
                [str(cell or "").replace("\n", " ").strip() for cell in row]
                for row in rows
            ]
            header = "| " + " | ".join(cleaned_rows[0]) + " |"
            sep = "| " + " | ".join("---" for _ in cleaned_rows[0]) + " |"
            body = ["| " + " | ".join(r) + " |" for r in cleaned_rows[1:]]
            markdown_tables.append("\n".join([header, sep, *body]))
    except Exception:
        # Table heuristic failure should never abort ingestion of a page
        return []
    return markdown_tables


def _render_region_png(
    page: fitz.Page,
    clip_rect: fitz.Rect | None,
    out_path: Path,
    dpi: int = 160,
) -> str:
    """Render a figure/table region or full page to PNG for multimodal vision inspection."""
    ensure_directories()
    rect = clip_rect if clip_rect and clip_rect.width > 60 and clip_rect.height > 60 else page.rect
    pix = page.get_pixmap(dpi=dpi, clip=rect)
    pix.save(str(out_path))
    return str(out_path)


def _optional_ocr_page(page: fitz.Page) -> str:
    """Attempt optional Tesseract OCR on scanned pages if pytesseract is installed."""
    try:
        import pytesseract  # type: ignore
        from PIL import Image
        import io

        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img).strip()
    except Exception:
        return ""


def _chunk_text_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping word windows preserving sequential context."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def ingest_pdf(
    pdf_path: Path,
    paper_id: str | None = None,
    catalogue_entry: CatalogueEntry | None = None,
    chunk_size_words: int | None = None,
    chunk_overlap_words: int | None = None,
) -> tuple[PaperRecord, list[TextChunk], list[FigureRecord]]:
    """Parse a single PDF into structured chunks and figure/table records."""
    ensure_directories()
    settings = get_settings()
    chunk_size = chunk_size_words if chunk_size_words is not None else settings.chunk_size_words
    overlap = chunk_overlap_words if chunk_overlap_words is not None else settings.chunk_overlap_words
    if chunk_size < 1 or not 0 <= overlap < chunk_size:
        raise IngestionError("Chunk overlap must be nonnegative and smaller than chunk size.")

    if not pdf_path.exists():
        raise IngestionError(f"PDF file not found: {pdf_path.name}")

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise IngestionError(f"Could not open PDF '{pdf_path.name}'; file may be corrupted.") from exc

    if doc.is_encrypted:
        doc.close()
        raise IngestionError(f"PDF '{pdf_path.name}' is encrypted and cannot be processed.")

    _, catalogue = load_catalogue()
    entry = catalogue_entry or match_catalogue_by_filename(pdf_path.name, catalogue)
    pid = paper_id or (entry.paper_id if entry else re.sub(r"[^A-Za-z0-9_-]", "_", pdf_path.stem)[:18])
    title = entry.title if entry else (doc.metadata.get("title") or pdf_path.stem)
    authors = entry.authors if entry else (doc.metadata.get("author") or "Unknown")
    year_match = re.search(r"\b(?:19|20)\d{2}", (doc.metadata or {}).get("creationDate", ""))
    year = entry.year if entry else (int(year_match.group()) if year_match else 0)
    source_site = entry.source_website if entry else "User Upload"
    identifier = entry.identifier if entry else pdf_path.name

    chunks: list[TextChunk] = []
    figures: list[FigureRecord] = []
    seen_labels: set[tuple[int, str]] = set()
    scanned_pages: list[int] = []
    current_section = "Title & Abstract"
    all_page_texts: dict[int, str] = {}

    try:
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            raw_blocks = page.get_text("blocks")
            ordered_blocks = _sort_blocks_reading_order(raw_blocks, page.rect.width)

            page_lines: list[str] = []
            # Only run expensive table geometry analysis on pages that mention a table
            raw_page_lower = page.get_text("text").lower()
            page_tables = _extract_tables_markdown(page) if "table" in raw_page_lower else []
            table_idx_cursor = 0
            needs_ocr = False

            for blk in ordered_blocks:
                blk_text = re.sub(r"\s+", " ", str(blk[4])).strip()
                if not blk_text:
                    continue

                # Check if block is a Figure or Table caption
                cap_match = CAPTION_RE.match(blk_text)
                if cap_match:
                    kind, label = _normalize_label(cap_match.group(1), cap_match.group(2))
                    if (page_num, label) not in seen_labels:
                        seen_labels.add((page_num, label))
                        slug = label.lower().replace(" ", "_")
                        fig_id = f"{pid}_{slug}_p{page_num}"
                        fig_path = FIGURES_DIR / f"{fig_id}.png"

                        # Render region above/around caption to capture vector & raster diagrams
                        x0, y0, x1, y1 = blk[0], blk[1], blk[2], blk[3]
                        if kind == "Figure":
                            clip = fitz.Rect(
                                max(0, min(x0, 24)),
                                max(0, y0 - page.rect.height * 0.45),
                                min(page.rect.width, max(x1, page.rect.width - 24)),
                                min(page.rect.height, y1 + 12),
                            )
                        else:
                            clip = fitz.Rect(
                                max(0, min(x0, 24)),
                                max(0, y0 - 12),
                                min(page.rect.width, max(x1, page.rect.width - 24)),
                                min(page.rect.height, y1 + page.rect.height * 0.40),
                            )

                        rendered = _render_region_png(page, clip, fig_path)
                        tbl_md = ""
                        if kind == "Table" and table_idx_cursor < len(page_tables):
                            tbl_md = page_tables[table_idx_cursor]
                            table_idx_cursor += 1

                        figures.append(
                            FigureRecord(
                                figure_id=fig_id,
                                paper_id=pid,
                                paper_title=title,
                                page_number=page_num,
                                kind=kind,
                                label=label,
                                caption=blk_text,
                                image_path=rendered,
                                table_markdown=tbl_md,
                            )
                        )

                # Update current section heading if block looks like a section header
                first_line = str(blk[4]).strip().splitlines()[0].strip()
                if len(first_line) < 85 and SECTION_RE.match(first_line):
                    current_section = first_line

                page_lines.append(blk_text)

            joined_page = "\n".join(page_lines).strip()
            # Graceful handling for scanned / image-only pages
            if len(joined_page) < 40 and (page.get_images() or page.get_drawings()):
                needs_ocr = True
                scanned_pages.append(page_num)
                ocr_text = _optional_ocr_page(page)
                if ocr_text:
                    joined_page = f"[OCR Extracted Text]\n{ocr_text}"
                else:
                    scan_img = FIGURES_DIR / f"{pid}_scanned_p{page_num}.png"
                    _render_region_png(page, None, scan_img)
                    joined_page = (
                        f"[Scanned page {page_num} rendered for visual inspection; "
                        "no embedded text stream detected.]"
                    )

            # Append extracted table markdown into page text so table numbers are searchable too
            if page_tables:
                joined_page = joined_page + "\n\n[Extracted Tables]\n" + "\n\n".join(page_tables)

            all_page_texts[page_num] = joined_page

            for idx, window in enumerate(_chunk_text_words(joined_page, chunk_size, overlap)):
                refs = sorted(
                    {_normalize_label(m.group(1), m.group(2))[1] for m in REF_MENTION_RE.finditer(window)}
                )
                chunks.append(
                    TextChunk(
                        chunk_id=f"{pid}_p{page_num}_c{idx + 1}",
                        paper_id=pid,
                        paper_title=title,
                        page_number=page_num,
                        section=current_section,
                        text=window,
                        figure_refs=refs,
                        needs_ocr=needs_ocr,
                    )
                )

        # Cross-link every figure/table to chunks across the paper that mention it
        for fig in figures:
            mentions = [
                f"[p.{c.page_number}, {c.section}] {c.text[:350]}"
                for c in chunks
                if fig.label in c.figure_refs
            ]
            if not mentions and fig.page_number in all_page_texts:
                mentions = [all_page_texts[fig.page_number][:450]]
            fig.nearby_text = "\n---\n".join(mentions[:3])

        record = PaperRecord(
            paper_id=pid,
            title=title,
            authors=authors,
            year=year,
            source_website=source_site,
            identifier=identifier,
            filename=pdf_path.name,
            page_count=len(doc),
            chunk_count=len(chunks),
            figure_count=len(figures),
            scanned_pages=scanned_pages,
        )
    finally:
        doc.close()

    return record, chunks, figures


def save_corpus(
    papers: list[PaperRecord],
    chunks: list[TextChunk],
    figures: list[FigureRecord],
    index_path: Path | None = None,
) -> Path:
    """Persist ingested corpus records, chunks, and figures to disk as JSON."""
    ensure_directories()
    target = index_path or (INDEX_DIR / "corpus.json")
    payload = {
        "papers": [asdict(p) for p in papers],
        "chunks": [asdict(c) for c in chunks],
        "figures": [{**asdict(f), "image_path": f.image_path.replace("\\", "/").rsplit("/", 1)[-1]} for f in figures],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        os.replace(temp_name, target)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    return target


def load_corpus(index_path: Path | None = None) -> tuple[list[PaperRecord], list[TextChunk], list[FigureRecord]]:
    """Load persisted corpus from disk if present."""
    target = index_path or (INDEX_DIR / "corpus.json")
    if not target.exists():
        return [], [], []
    raw = json.loads(target.read_text(encoding="utf-8"))
    papers = [PaperRecord(**p) for p in raw.get("papers", [])]
    chunks = [TextChunk(**c) for c in raw.get("chunks", [])]
    figures = [FigureRecord(**f) for f in raw.get("figures", [])]
    for figure in figures:
        name = figure.image_path.replace("\\", "/").rsplit("/", 1)[-1]
        figure.image_path = str(FIGURES_DIR / name) if name.lower().endswith(".png") else ""
    return papers, chunks, figures


def ingest_directory(papers_dir: Path = PAPERS_DIR) -> tuple[list[PaperRecord], list[TextChunk], list[FigureRecord], list[str]]:
    """Ingest all valid PDFs in data/papers/ and persist the combined corpus."""
    ensure_directories()
    _, catalogue = load_catalogue()
    pdf_files = sorted(papers_dir.glob("*.pdf"))

    papers: list[PaperRecord] = []
    all_chunks: list[TextChunk] = []
    all_figures: list[FigureRecord] = []
    warnings: list[str] = []

    for idx, pdf_path in enumerate(pdf_files, start=1):
        entry = match_catalogue_by_filename(pdf_path.name, catalogue)
        pid = entry.paper_id if entry else "U" + str(int.from_bytes(__import__("hashlib").sha256(pdf_path.name.encode()).digest()[:6], "big"))
        try:
            rec, chks, figs = ingest_pdf(pdf_path, paper_id=pid, catalogue_entry=entry)
            papers.append(rec)
            all_chunks.extend(chks)
            all_figures.extend(figs)
        except IngestionError as exc:
            warnings.append(str(exc))

    save_corpus(papers, all_chunks, all_figures)
    return papers, all_chunks, all_figures, warnings
