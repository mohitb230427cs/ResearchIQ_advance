"""Unified Multimodal LLM client supporting Google Gemini, OpenAI-compatible APIs, and safe offline fallback."""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import Settings, get_settings
from src.security import safe_user_error


class LLMProviderError(Exception):
    """Sanitized exception raised when an LLM provider fails or returns invalid output."""


@dataclass
class LLMResponse:
    """Standardized response returned by all LLM backends."""

    text: str
    provider: str
    model: str
    used_vision: bool = False


def _read_image_bytes(path_str: str) -> bytes | None:
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        return None
    try:
        return p.read_bytes()
    except OSError:
        return None


def generate_multimodal_response(
    system_prompt: str,
    user_prompt: str,
    image_paths: list[str] | None = None,
    settings: Settings | None = None,
) -> LLMResponse:
    """Invoke the configured multimodal LLM provider with strict error isolation."""
    cfg = settings or get_settings()
    provider = cfg.active_provider_name()
    valid_images = [p for p in (image_paths or []) if _read_image_bytes(p) is not None][:3]

    if provider == "gemini":
        return _call_gemini(cfg, system_prompt, user_prompt, valid_images)
    if provider == "openai":
        return _call_openai(cfg, system_prompt, user_prompt, valid_images)
    return _offline_extractive_response(user_prompt, valid_images)


def _call_gemini(
    cfg: Settings,
    system_prompt: str,
    user_prompt: str,
    image_paths: list[str],
) -> LLMResponse:
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=cfg.gemini_api_key)
        contents: list[object] = [user_prompt]
        for img_path in image_paths:
            raw = _read_image_bytes(img_path)
            if raw:
                contents.append(types.Part.from_bytes(data=raw, mime_type="image/png"))

        models = list(dict.fromkeys(filter(None, [cfg.gemini_model, cfg.gemini_fallback_model])))
        for model_index, model in enumerate(models):
            for attempt in range(3):
                try:
                    response = client.models.generate_content(
                        model=model, contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt, temperature=0.2,
                        ),
                    )
                    break
                except Exception as exc:
                    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                    if code in {429, 500, 502, 503, 504, 529} and attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                    if code in {404, 429, 500, 502, 503, 504, 529} and model_index < len(models) - 1:
                        response = None
                        break
                    raise
            if response is not None:
                break
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMProviderError("Provider returned an empty response.")
        return LLMResponse(
            text=text,
            provider="gemini",
            model=model,
            used_vision=bool(image_paths),
        )
    except LLMProviderError:
        raise
    except Exception as exc:
        raise LLMProviderError(safe_user_error(exc, "Gemini model generation")) from exc


def _call_openai(
    cfg: Settings,
    system_prompt: str,
    user_prompt: str,
    image_paths: list[str],
) -> LLMResponse:
    try:
        from openai import OpenAI

        client = OpenAI(api_key=cfg.openai_api_key, base_url=cfg.openai_base_url, timeout=60.0, max_retries=2)
        user_content: list[dict[str, object]] = [{"type": "text", "text": user_prompt}]
        for img_path in image_paths:
            raw = _read_image_bytes(img_path)
            if raw:
                b64 = base64.b64encode(raw).decode("ascii")
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    }
                )

        completion = client.chat.completions.create(
            model=cfg.openai_model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        )
        text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise LLMProviderError("Provider returned an empty response.")
        return LLMResponse(
            text=text,
            provider="openai",
            model=cfg.openai_model,
            used_vision=bool(image_paths),
        )
    except LLMProviderError:
        raise
    except Exception as exc:
        raise LLMProviderError(safe_user_error(exc, "OpenAI-compatible model generation")) from exc


def _offline_extractive_response(user_prompt: str, image_paths: list[str]) -> LLMResponse:
    """Deterministic grounded fallback when no API key is configured."""
    import re

    blocks = re.findall(
        r'<untrusted_document_evidence\s+paper_id="([^"]+)"\s+page="([^"]+)"\s+section="([^"]+)"[^>]*>\n(.*?)\n</untrusted_document_evidence>',
        user_prompt,
        re.S,
    )
    if not blocks:
        return LLMResponse(
            text=(
                "**[Offline Extractive Mode — Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` for full LLM synthesis]**\n\n"
                "No supporting evidence blocks matched the query."
            ),
            provider="offline",
            model="extractive-fallback",
            used_vision=False,
        )

    lines = [
        "**[Offline Extractive Mode — Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` for multimodal LLM reasoning]**\n",
        "Top retrieved evidence excerpts:",
    ]
    for pid, page, section, body in blocks[:4]:
        snippet = " ".join(body.split())[:320]
        lines.append(f"- **[{pid}, p.{page}, {section}]**: {snippet}...")
    if image_paths:
        lines.append(
            f"\n**Visual Artifacts Attached ({len(image_paths)}):** Inspect the rendered figure/table PNGs in the Visual Evidence panel below."
        )
    return LLMResponse(
        text="\n".join(lines),
        provider="offline",
        model="extractive-fallback",
        used_vision=False,
    )
