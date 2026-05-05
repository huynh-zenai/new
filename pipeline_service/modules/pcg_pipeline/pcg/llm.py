"""Thin wrapper around the local vLLM (OpenAI-compatible) plus JSON helpers."""

from __future__ import annotations

import base64
import copy
import contextvars
import io
import json
import os
import re
import time
from pathlib import Path

import openai
import requests

try:
    from PIL import Image  # type: ignore
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8000/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen3.5-9B")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "not-needed")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.4"))
LLM_TEMPERATURE_FORCE = os.environ.get("LLM_TEMPERATURE_FORCE", "").lower() in {"1", "true", "yes", "on"}
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
_LLM_TIMEOUT_ENV = os.environ.get("LLM_TIMEOUT")
LLM_TIMEOUT: float | None = float(_LLM_TIMEOUT_ENV) if _LLM_TIMEOUT_ENV else None
LLM_DEBUG = os.environ.get("LLM_DEBUG", "").lower() in {"1", "true", "yes", "on"}
MAX_IMAGE_EDGE = int(os.environ.get("PCG_MAX_IMAGE_EDGE", "1024"))
CONTEXT_RETRY_IMAGE_EDGES = (384, 320, 256, 192)
RUN_DIR_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "pcg_llm_run_dir",
    default=None,
)


def _tokens_log_path() -> str | None:
    """Resolve the tokens.jsonl path lazily so env vars set after import still work."""
    explicit = os.environ.get("PCG_TOKENS_LOG")
    if explicit:
        return explicit
    run_dir = RUN_DIR_VAR.get() or os.environ.get("PCG_RUN_DIR")
    return os.path.join(run_dir, "tokens.jsonl") if run_dir else None


def _log_usage(record: dict) -> None:
    path = _tokens_log_path()
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # don't let logging failures break the pipeline

_client: openai.OpenAI | None = None


def configure(
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    temperature: float | None = None,
    force_temperature: bool | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    debug: bool | None = None,
    max_image_edge: int | None = None,
) -> None:
    """Update import-time LLM settings after service configuration is loaded."""
    global LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, LLM_TEMPERATURE
    global LLM_TEMPERATURE_FORCE, LLM_MAX_TOKENS, LLM_TIMEOUT, LLM_DEBUG
    global MAX_IMAGE_EDGE, _client

    if base_url is not None:
        LLM_BASE_URL = base_url
    if model is not None:
        LLM_MODEL = model
    if api_key is not None:
        LLM_API_KEY = api_key
    if temperature is not None:
        LLM_TEMPERATURE = float(temperature)
    if force_temperature is not None:
        LLM_TEMPERATURE_FORCE = bool(force_temperature)
    if max_tokens is not None:
        LLM_MAX_TOKENS = int(max_tokens)
    LLM_TIMEOUT = float(timeout) if timeout is not None else None
    if debug is not None:
        LLM_DEBUG = bool(debug)
    if max_image_edge is not None:
        MAX_IMAGE_EDGE = int(max_image_edge)

    _client = None


def get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=LLM_TIMEOUT)
    return _client


def _supports_seed_param() -> bool:
    return "generativelanguage.googleapis.com" not in LLM_BASE_URL


def _is_gemini_openai_compat() -> bool:
    return "generativelanguage.googleapis.com" in LLM_BASE_URL


def _extract_content(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "output_text"}
        ]
        return "\n".join(part for part in text_parts if part)
    return ""


def _exception_text(exc: Exception) -> str:
    parts = [str(exc)]
    response = getattr(exc, "response", None)
    if response is not None:
        text = getattr(response, "text", None)
        if text:
            parts.append(str(text))
        else:
            try:
                parts.append(json.dumps(response.json(), ensure_ascii=False))
            except Exception:
                pass
    return "\n".join(parts)


def _is_context_length_error(exc: Exception) -> bool:
    text = _exception_text(exc).lower()
    return (
        "context length" in text
        and any(marker in text for marker in ("longer", "exceed", "maximum", "too long"))
    )


def _resize_data_url(data_url: str, max_edge: int) -> str | None:
    if not _HAS_PIL or max_edge <= 0:
        return None
    match = re.match(r"^data:(image/[^;,]+);base64,(.*)$", data_url, flags=re.DOTALL)
    if not match:
        return None
    try:
        raw = base64.b64decode(match.group(2))
        with Image.open(io.BytesIO(raw)) as img:
            img = img.copy()
            img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
            if img.mode == "RGBA":
                background = Image.new("RGB", img.size, (255, 255, 255))
                background.paste(img, mask=img.getchannel("A"))
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=82, optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
            return f"data:image/jpeg;base64,{encoded}"
    except Exception as exc:
        if LLM_DEBUG:
            print(f"[llm] image retry downscale failed ({exc})", flush=True)
        return None


def _resize_message_images(messages: list[dict], max_edge: int) -> tuple[list[dict], bool]:
    resized = copy.deepcopy(messages)
    changed = False
    for message in resized:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            if not isinstance(image_url, dict):
                continue
            url = image_url.get("url")
            if not isinstance(url, str) or not url.startswith("data:image/"):
                continue
            new_url = _resize_data_url(url, max_edge=max_edge)
            if new_url and new_url != url:
                image_url["url"] = new_url
                changed = True
    return resized, changed


def _chat_gemini_rest(messages: list[dict], temperature: float, max_tokens: int,
                      model: str | None = None) -> tuple[str, dict]:
    base_url = LLM_BASE_URL.rstrip("/")
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {LLM_API_KEY}",
        },
        json={
            "model": model or LLM_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
        timeout=LLM_TIMEOUT,
    )
    resp.raise_for_status()

    data = resp.json()
    if LLM_DEBUG:
        preview = json.dumps(data, ensure_ascii=False)[:2500]
        print(f"[llm] gemini raw response: {preview}", flush=True)
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    finish_reason = choices[0].get("finish_reason")
    usage = data.get("usage") or {}
    return _extract_content(message), {"usage": usage, "finish_reason": finish_reason}


def chat(messages: list[dict], temperature: float | None = None,
         max_tokens: int | None = None, seed: int | None = None,
         model: str | None = None, stage: str | None = None) -> str:
    if LLM_TEMPERATURE_FORCE:
        # Override every per-stage temperature so deterministic mode is honored.
        resolved_temperature = LLM_TEMPERATURE
    else:
        resolved_temperature = LLM_TEMPERATURE if temperature is None else temperature
    resolved_max_tokens = max_tokens or LLM_MAX_TOKENS
    resolved_model = model or LLM_MODEL
    t0 = time.perf_counter()
    active_messages = messages
    retry_edges = [
        edge
        for edge in CONTEXT_RETRY_IMAGE_EDGES
        if edge > 0 and (MAX_IMAGE_EDGE <= 0 or edge < MAX_IMAGE_EDGE)
    ]
    retry_index = 0
    context_retries = 0

    while True:
        try:
            if _is_gemini_openai_compat():
                text, meta = _chat_gemini_rest(
                    active_messages, resolved_temperature, resolved_max_tokens, model=resolved_model,
                )
            else:
                kwargs: dict = {
                    "model": resolved_model,
                    "messages": active_messages,
                    "temperature": resolved_temperature,
                    "max_tokens": resolved_max_tokens,
                }
                if seed is not None and _supports_seed_param():
                    kwargs["extra_body"] = {"seed": seed}
                resp = get_client().chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                usage_dict = usage.model_dump() if usage and hasattr(usage, "model_dump") else {}
                meta = {
                    "usage": usage_dict,
                    "finish_reason": resp.choices[0].finish_reason,
                }
            break
        except Exception as exc:
            if not _is_context_length_error(exc) or retry_index >= len(retry_edges):
                raise
            edge = retry_edges[retry_index]
            retry_index += 1
            resized_messages, changed = _resize_message_images(messages, max_edge=edge)
            if not changed:
                raise
            active_messages = resized_messages
            context_retries += 1
            print(
                f"[llm] context too long at stage={stage or 'unknown'}; "
                f"retrying with image_edge={edge}",
                flush=True,
            )

    latency = time.perf_counter() - t0
    usage = meta.get("usage") or {}
    finish_reason = meta.get("finish_reason")
    record = {
        "stage": stage or "unknown",
        "model": resolved_model,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": (
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else None
        ),
        "context_retries": context_retries,
        "finish_reason": finish_reason,
        "latency_s": round(latency, 3),
    }
    _log_usage(record)
    if LLM_DEBUG or finish_reason == "length":
        print(
            f"[llm] usage stage={record['stage']} "
            f"pt={record['prompt_tokens']} ct={record['completion_tokens']} "
            f"cached={record['cached_tokens']} finish={finish_reason} "
            f"lat={record['latency_s']}s",
            flush=True,
        )
    return text


def image_data_url(path: str | Path, max_edge: int | None = None) -> str:
    p = Path(path)
    edge = MAX_IMAGE_EDGE if max_edge is None else max_edge

    if _HAS_PIL and edge > 0:
        try:
            with Image.open(p) as img:
                w, h = img.size
                if max(w, h) > edge:
                    img = img.copy()
                    img.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                if img.mode not in ("RGB", "RGBA"):
                    img = img.convert("RGB" if img.mode != "RGBA" else "RGBA")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                return f"data:image/png;base64,{b64}"
        except Exception as e:
            if LLM_DEBUG:
                print(f"[llm] image downscale failed ({e}); falling back to raw bytes", flush=True)

    b64 = base64.b64encode(p.read_bytes()).decode("utf-8")
    ext = p.suffix.lstrip(".").lower() or "png"
    if ext == "jpg":
        ext = "jpeg"
    return f"data:image/{ext};base64,{b64}"


def strip_thinking(text: str) -> str:
    """Remove Qwen-style <think>...</think> traces (including orphan tags)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    return text.strip()


def extract_json_block(text: str) -> dict | None:
    """Pull the longest fenced ```json block, or the first {...} fallback.
    Returns a parsed dict or None."""
    text = strip_thinking(text)
    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL):
        candidates.append(m.group(1))
    if not candidates:
        # Fallback: brace-match from the first `{`.
        i = text.find("{")
        if i != -1:
            candidates.append(text[i:])
    for cand in sorted(candidates, key=len, reverse=True):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            # Try trimming trailing junk.
            trimmed = _trim_to_balanced_object(cand)
            if trimmed:
                try:
                    return json.loads(trimmed)
                except json.JSONDecodeError:
                    continue
    return None


def _trim_to_balanced_object(s: str) -> str | None:
    depth = 0
    start = s.find("{")
    if start < 0:
        return None
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None
