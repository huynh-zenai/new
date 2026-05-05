"""Single-call vision critic that rewrites a PCG from renders + reference."""

from __future__ import annotations

from modules.pcg_pipeline.pcg.llm import chat, extract_json_block
from modules.pcg_pipeline.pcg.prompts import CRITIC_SYSTEM
from modules.pcg_pipeline.pcg.schema import PCG


def _build_messages(
    ref_url: str,
    render_urls: list[str],
    pcg: PCG,
    error_hint: str | None = None,
) -> list[dict]:
    content: list[dict] = [
        {"type": "text", "text": "REFERENCE image (target):"},
        {"type": "image_url", "image_url": {"url": ref_url}},
        {"type": "text", "text": f"CURRENT RENDER images ({len(render_urls)} views):"},
    ]
    for url in render_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    pcg_text = (
        "CURRENT PCG JSON:\n```json\n"
        + pcg.model_dump_json(exclude_none=True, exclude_defaults=True)
        + "\n```\n\n"
        + "Return ONE fenced ```json block with the BARE full new PCG. "
        + "Compact JSON (no whitespace). No prose."
    )
    if error_hint:
        pcg_text += f"\n\nPrior attempt failed: {error_hint}. Return valid compact JSON."
    content.append({"type": "text", "text": pcg_text})
    return [
        {"role": "system", "content": CRITIC_SYSTEM},
        {"role": "user", "content": content},
    ]


def critique_pcg(
    ref_url: str,
    render_urls: list[str],
    pcg: PCG,
    seed: int | None = None,
    max_attempts: int = 3,
) -> PCG:
    """Vision critic. Given the reference image + current renders + current PCG,
    return a new full PCG with the critic's fixes applied. Falls back to the
    input PCG if every retry fails to produce a valid graph."""
    last_err: str | None = None
    for attempt in range(1, max(1, max_attempts) + 1):
        messages = _build_messages(
            ref_url, render_urls, pcg,
            error_hint=(last_err[:300] if last_err else None),
        )
        resp = chat(messages, temperature=0.3, seed=seed, stage=f"critic_a{attempt}")
        data = extract_json_block(resp)
        if isinstance(data, dict):
            try:
                return PCG.model_validate(data)
            except Exception as e:
                last_err = str(e)
        else:
            last_err = "no JSON block"
    return pcg
