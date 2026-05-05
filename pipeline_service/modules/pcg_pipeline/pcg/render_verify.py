"""Helpers for rendering generated JS through the local render service."""

from __future__ import annotations

import base64
import mimetypes
from pathlib import Path

import requests


def _bytes_to_data_url(png_bytes: bytes) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_js_to_data_urls(
    js_source: str,
    host: str,
    grid: bool = True,
    thetas: str = "24,120,216,312",
    phis: str = "-15",
    img_size: int = 518,
) -> list[str]:
    host = host.rstrip("/")
    endpoint = "/render/grid" if grid else "/render"
    params = {"thetas": thetas, "phis": phis, "img_size": img_size}
    r = requests.post(
        f"{host}{endpoint}",
        params=params,
        json={"source": js_source},
        timeout=None,
    )
    r.raise_for_status()

    ctype = r.headers.get("content-type", "")
    if ctype.startswith("image/"):
        return [_bytes_to_data_url(r.content)]

    data = r.json()
    images = data.get("images", [])
    if not isinstance(images, list):
        return []
    return [f"data:image/png;base64,{img}" for img in images if isinstance(img, str)]


def image_path_to_data_url(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"
