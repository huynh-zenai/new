#!/usr/bin/env python3
"""
Single-request test script — runs one prompt through the full pipeline.

Usage:
    python test.py [--host http://localhost:10006] [--image chair.jpg]
"""
from __future__ import annotations

import argparse
import http.server
import io
import json
import random
import socketserver
import string
import sys
import threading
import time
import zipfile
from pathlib import Path

import requests

BASE_URL = "http://localhost:10006"
POLL_INTERVAL = 5


def random_stem() -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=8))


def serve_file(path: Path) -> tuple[str, socketserver.TCPServer]:
    data = path.read_bytes()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        def log_message(self, *_):
            pass

    class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{port}/image.jpg", server


def wait_for_status(target: str, timeout: int = 7200, accept_statuses: set[str] | None = None) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{BASE_URL}/status", params={"replacements_remaining": 3}, timeout=10)
            r.raise_for_status()
            data = r.json()
            status = data["status"]
            print(f"  status={status}")
            if status == target or (accept_statuses and status in accept_statuses):
                return data
            if status == "replace":
                print("  ERROR: service requested pod replacement")
                sys.exit(1)
        except Exception as e:
            print(f"  /status error: {e}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Timed out waiting for status={target}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="http://localhost:10006")
    parser.add_argument("--image", default="chair.jpg")
    args = parser.parse_args()

    global BASE_URL
    BASE_URL = args.host.rstrip("/")

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: image not found: {image_path}")
        sys.exit(1)

    stem = random_stem()
    print(f"=== Single Request Test ===")
    print(f"Target: {BASE_URL}")
    print(f"Image:  {image_path}")
    print(f"Stem:   {stem}")

    # ── Health check ──────────────────────────────────────────────────────────
    print("\n[1] Health check…")
    t0 = time.monotonic()
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    assert r.status_code == 200, f"Health failed: {r.status_code}"
    print(f"    OK ({time.monotonic() - t0:.2f}s)")

    # ── Wait for ready ─────────────────────────────────────────────────────────
    print("\n[2] Waiting for service to be ready…")
    t0 = time.monotonic()
    data = wait_for_status("ready", timeout=300, accept_statuses={"complete"})
    print(f"    ready in {time.monotonic() - t0:.1f}s (payload={data.get('payload')})")

    # ── Start local image server ───────────────────────────────────────────────
    image_url, http_server = serve_file(image_path)
    print(f"\n[3] Serving {image_path.name} at {image_url}")

    # ── POST /generate ─────────────────────────────────────────────────────────
    print(f"\n[4] POST /generate (1 prompt, seed=42)…")
    t0 = time.monotonic()
    r = requests.post(
        f"{BASE_URL}/generate",
        json={"prompts": [{"stem": stem, "image_url": image_url}], "seed": 42},
        timeout=30,
    )
    assert r.status_code == 200, f"POST /generate failed: {r.status_code} {r.text}"
    print(f"    Accepted in {time.monotonic() - t0:.2f}s")

    # ── Poll until complete ────────────────────────────────────────────────────
    print("\n[5] Polling until complete…")
    t0 = time.monotonic()
    wait_for_status("complete")
    elapsed = time.monotonic() - t0
    print(f"    Complete in {elapsed:.1f}s")

    # ── GET /results ───────────────────────────────────────────────────────────
    print("\n[6] Downloading results ZIP…")
    t0 = time.monotonic()
    r = requests.get(f"{BASE_URL}/results", timeout=60, stream=True)
    assert r.status_code == 200, f"GET /results failed: {r.status_code} {r.text}"
    zip_bytes = b"".join(r.iter_content(chunk_size=65536))
    print(f"    {len(zip_bytes):,} bytes in {time.monotonic() - t0:.2f}s")

    # ── Parse ZIP ──────────────────────────────────────────────────────────────
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        js_files = [n for n in names if n.endswith(".js")]
        failed_json = json.loads(zf.read("_failed.json")) if "_failed.json" in names else {}
        js_source = zf.read(f"{stem}.js").decode() if f"{stem}.js" in names else None

    print(f"\n[7] Results:")
    if js_source:
        print(f"    PASSED — {len(js_source):,} chars of JS generated")
        print(f"    Preview: {js_source[:120].strip()}…")
    else:
        reason = failed_json.get(stem, "unknown")
        print(f"    FAILED — {reason}")

    http_server.shutdown()
    print(f"\n{'='*40}")
    print(f"Total generation time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
