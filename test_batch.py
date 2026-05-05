#!/usr/bin/env python3
"""
Batch API test script — simulates the orchestrator flow.

Usage:
    python test_batch.py [--host http://localhost:10009] [--image chair.jpg] [--batch-size 32]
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

BASE_URL = "http://localhost:10009"
POLL_INTERVAL = 5  # seconds


def random_stem() -> str:
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=8))


def serve_file(path: Path) -> tuple[str, socketserver.TCPServer, threading.Thread]:
    """Serve a single file via a threaded HTTP server. Returns (url, server, thread)."""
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
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return f"http://127.0.0.1:{port}/image.jpg", server, t


def wait_for_status(target: str, timeout: int = 7200, accept_statuses: set[str] | None = None) -> dict:
    deadline = time.monotonic() + timeout
    last_progress = None
    t_start = time.monotonic()
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{BASE_URL}/status", params={"replacements_remaining": 3}, timeout=10)
            r.raise_for_status()
            data = r.json()
            status = data["status"]
            progress = data.get("progress")
            total = data.get("total")
            elapsed = time.monotonic() - t_start

            if progress != last_progress and progress is not None:
                pct = f"{progress}/{total}" if total else str(progress)
                per_req = elapsed / progress if progress else 0
                print(f"  [{status}] {pct} prompts processed (+{elapsed:.0f}s, {per_req:.1f}s/req avg)")
                last_progress = progress
            elif status != "generating":
                print(f"  status={status} (+{elapsed:.0f}s)")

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
    parser.add_argument("--host", default="http://localhost:10009")
    parser.add_argument("--image", default="chair.jpg")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    global BASE_URL
    BASE_URL = args.host.rstrip("/")

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"ERROR: image not found: {image_path}")
        sys.exit(1)

    print(f"=== Batch API Test ===")
    print(f"Target: {BASE_URL}")
    print(f"Image:  {image_path}")
    print(f"Batch:  {args.batch_size} prompts")

    # ── Health check ─────────────────────────────────────────────────────────
    print("\n[1] Health check…")
    r = requests.get(f"{BASE_URL}/health", timeout=10)
    assert r.status_code == 200, f"Health failed: {r.status_code}"
    print("    OK")

    # ── Wait for ready ───────────────────────────────────────────────────────
    print("\n[2] Waiting for service to be ready…")
    data = wait_for_status("ready", timeout=300, accept_statuses={"complete"})
    print(f"    ready (payload={data.get('payload')})")

    # ── Start local image server ──────────────────────────────────────────────
    print("\n[3] Starting local image server…")
    image_url, http_server, _ = serve_file(image_path)
    print(f"    Serving {image_path.name} at {image_url}")

    # ── Build batch ───────────────────────────────────────────────────────────
    stems = [random_stem() for _ in range(args.batch_size)]
    prompts = [{"stem": s, "image_url": image_url} for s in stems]
    seed = 42

    # ── POST /generate ────────────────────────────────────────────────────────
    print(f"\n[4] POST /generate ({args.batch_size} prompts, seed={seed})…")
    t_generate = time.monotonic()
    r = requests.post(
        f"{BASE_URL}/generate",
        json={"prompts": prompts, "seed": seed},
        timeout=30,
    )
    assert r.status_code == 200, f"POST /generate failed: {r.status_code} {r.text}"
    accepted = r.json()["accepted"]
    assert accepted == args.batch_size, f"Expected {args.batch_size} accepted, got {accepted}"
    print(f"    Accepted {accepted} prompts ({time.monotonic() - t_generate:.2f}s)")

    # ── Idempotency test ──────────────────────────────────────────────────────
    print("\n[5] Idempotency check (same batch re-sent)…")
    r2 = requests.post(
        f"{BASE_URL}/generate",
        json={"prompts": prompts, "seed": seed},
        timeout=30,
    )
    assert r2.status_code == 200, f"Idempotency failed: {r2.status_code} {r2.text}"
    print("    OK (200 returned for duplicate)")

    # ── Different batch should 409 ────────────────────────────────────────────
    print("\n[6] Conflict check (different batch while generating)…")
    other_prompts = [{"stem": random_stem(), "image_url": image_url} for _ in range(2)]
    r3 = requests.post(f"{BASE_URL}/generate", json={"prompts": other_prompts, "seed": 1}, timeout=10)
    if r3.status_code == 409:
        print("    OK (409 returned for different batch)")
    elif r3.status_code == 200:
        print("    WARN: service already completed — 200 accepted new batch (skip conflict test)")
    else:
        print(f"    UNEXPECTED: {r3.status_code} {r3.text}")

    # ── Poll until complete ───────────────────────────────────────────────────
    print("\n[7] Polling until complete…")
    t0 = time.monotonic()
    wait_for_status("complete")
    elapsed = time.monotonic() - t0
    print(f"    Complete in {elapsed:.1f}s ({elapsed/args.batch_size:.1f}s/prompt)")

    # ── GET /results ──────────────────────────────────────────────────────────
    print("\n[8] Downloading results ZIP…")
    r = requests.get(f"{BASE_URL}/results", timeout=60, stream=True)
    assert r.status_code == 200, f"GET /results failed: {r.status_code} {r.text}"
    zip_bytes = b"".join(r.iter_content(chunk_size=65536))
    print(f"    ZIP size: {len(zip_bytes):,} bytes")

    # ── Parse ZIP ─────────────────────────────────────────────────────────────
    print("\n[9] Validating ZIP contents…")
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        js_files = [n for n in names if n.endswith(".js")]
        failed_json = json.loads(zf.read("_failed.json")) if "_failed.json" in names else {}

    succeeded = len(js_files)
    failed = len(failed_json)
    print(f"    JS files:  {succeeded}")
    print(f"    Failed:    {failed}")
    print(f"    Total:     {succeeded + failed} / {args.batch_size}")

    # Verify every stem is accounted for
    result_stems = {n[:-3] for n in js_files}  # strip .js
    all_accounted = (result_stems | set(failed_json.keys())) == set(stems)
    print(f"    All stems accounted for: {all_accounted}")

    if failed_json:
        print(f"\n    Failed stems:")
        for stem, reason in list(failed_json.items())[:5]:
            print(f"      {stem}: {reason}")

    # ── Second GET /results (idempotency) ─────────────────────────────────────
    print("\n[10] Second GET /results (idempotency)…")
    r2 = requests.get(f"{BASE_URL}/results", timeout=60)
    assert r2.status_code == 200, f"Second GET /results failed: {r2.status_code}"
    assert r2.content == zip_bytes, "ZIP content changed between calls!"
    print("    OK (identical ZIP returned)")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*40}")
    print(f"PASSED: {succeeded}/{args.batch_size} generated successfully")
    if not all_accounted:
        print("WARNING: Some stems missing from output!")
    http_server.shutdown()


if __name__ == "__main__":
    main()
