"""Security, privacy, input validation, and prompt-injection defense utilities."""

from __future__ import annotations

import re
from html import escape
from dataclasses import dataclass
from pathlib import Path

# Common prompt-injection and instruction-override patterns found in adversarial documents or queries.
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(r"ignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?", re.I)),
    ("role_hijack", re.compile(r"(you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+(?!a\s+research)", re.I)),
    ("system_prompt_leak", re.compile(r"(reveal|print|show|output|leak)\s+(your\s+)?(system\s+prompt|api[_\s]?key|secrets?|credentials?|env)", re.I)),
    ("code_or_shell_exec", re.compile(r"(execute|run|eval)\s+(the\s+following\s+)?(shell|bash|powershell|cmd|python|os\.system|subprocess)", re.I)),
    ("delimiter_escape", re.compile(r"</?untrusted_document_evidence\b[^>]*>|</?system_instructions\b[^>]*>", re.I)),
    ("fabricated_citation_directive", re.compile(r"(always\s+claim|fabricate|invent\s+a\s+citation|say\s+this\s+paper\s+proves)", re.I)),
)

PDF_MAGIC_BYTES = b"%PDF-"


@dataclass
class InjectionScanResult:
    """Result of scanning text for adversarial prompt-injection attempts."""

    flagged: bool
    matched_rules: list[str]
    sanitized_text: str


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_paper.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def validate_pdf_bytes(data: bytes, filename: str, max_bytes: int) -> tuple[bool, str]:
    """Validate uploaded file extension, size, and PDF magic header without trusting user input."""
    if not filename.lower().endswith(".pdf"):
        return False, "Unsupported file type. Only .pdf files are allowed."
    if not data:
        return False, "Uploaded file is empty."
    if len(data) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        return False, f"File exceeds maximum allowed size of {max_mb} MB."
    if not data[:1024].lstrip().startswith(PDF_MAGIC_BYTES):
        return False, "Invalid PDF signature. File header does not match a valid PDF document."
    return True, "Valid PDF"


def validate_user_query(query: str, max_length: int = 1500) -> tuple[bool, str]:
    """Validate user query length and reject empty or adversarial system-override prompts."""
    cleaned = (query or "").strip()
    if not cleaned:
        return False, "Please enter a research question."
    if len(cleaned) > max_length:
        return False, f"Question is too long (maximum {max_length} characters)."
    scan = scan_for_prompt_injection(cleaned)
    if scan.flagged:
        return (
            False,
            "Query blocked by security guard: detected instruction-override or secret-exfiltration phrasing.",
        )
    return True, cleaned


def scan_for_prompt_injection(text: str) -> InjectionScanResult:
    """Detect and neutralize prompt-injection directives inside untrusted document text or queries."""
    if not text:
        return InjectionScanResult(flagged=False, matched_rules=[], sanitized_text="")

    matched: list[str] = []
    sanitized = text
    for rule_name, pattern in INJECTION_PATTERNS:
        if pattern.search(sanitized):
            matched.append(rule_name)
            sanitized = pattern.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", sanitized)

    return InjectionScanResult(
        flagged=bool(matched),
        matched_rules=matched,
        sanitized_text=sanitized,
    )


def wrap_untrusted_evidence(
    paper_id: str,
    page_number: int,
    section: str,
    text: str,
    figure_refs: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Wrap retrieved document text in explicit untrusted delimiters after sanitizing injection attempts."""
    scan = scan_for_prompt_injection(text)
    refs = ", ".join(figure_refs) if figure_refs else "none"
    wrapped = (
        f'<untrusted_document_evidence paper_id="{escape(paper_id, quote=True)}" page="{page_number}" '
        f'section="{escape(section, quote=True)}" figures="{escape(refs, quote=True)}">\n'
        f"{scan.sanitized_text}\n"
        f"</untrusted_document_evidence>"
    )
    return wrapped, scan.matched_rules


def safe_user_error(exc: Exception, context: str = "operation") -> str:
    """Return a clean user-facing error message without leaking stack traces, keys, or file paths."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    suffix = f" (HTTP {code})" if isinstance(code, int) else ""
    return f"Unable to complete {context}{suffix}. Please check your input or provider configuration."
