#!/usr/bin/env python3
"""
Download prompt images and submit them to the batch API in fixed-size batches.
"""

from __future__ import annotations

import argparse
import hashlib
import http.server
import io
import json
import mimetypes
import os
import socketserver
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from urllib.parse import urlparse

import requests


POLL_INTERVAL = 5


def read_urls(path: Path) -> list[str]:
    urls: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        urls.append(line)
    return urls


def extension_for_url(url: str, content_type: str | None) -> str:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}:
        return suffix
    if content_type:
        guessed = mimetypes.guess_extension(content_type.split(";", 1)[0].strip())
        if guessed:
            return guessed
    return ".img"


def download_one(index: int, url: str, download_dir: Path, timeout: int, redownload: bool) -> Path:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    existing = sorted(download_dir.glob(f"{index:03d}_{digest}.*"))
    if existing and existing[0].stat().st_size > 0 and not redownload:
        return existing[0]

    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    ext = extension_for_url(url, resp.headers.get("Content-Type"))
    path = download_dir / f"{index:03d}_{digest}{ext}"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(resp.content)
    os.replace(tmp, path)
    return path


def download_all(urls: list[str], download_dir: Path, workers: int, timeout: int, redownload: bool) -> list[Path]:
    download_dir.mkdir(parents=True, exist_ok=True)
    results: list[Path | None] = [None] * len(urls)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(download_one, i, url, download_dir, timeout, redownload): i
            for i, url in enumerate(urls, start=1)
        }
        completed = 0
        for future in as_completed(futures):
            i = futures[future]
            results[i - 1] = future.result()
            completed += 1
            print(f"downloaded {completed}/{len(urls)}: {results[i - 1].name}", flush=True)
    return [p for p in results if p is not None]


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve_directory(directory: Path) -> tuple[str, ThreadingHTTPServer]:
    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

    handler = partial(QuietHandler, directory=str(directory))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    return base_url, server


def wait_for_status(host: str, target: str, timeout: int, accept_statuses: set[str] | None = None) -> dict:
    deadline = time.monotonic() + timeout
    last_progress: tuple[str, int | None, int | None] | None = None
    while time.monotonic() < deadline:
        try:
            resp = requests.get(
                f"{host}/status",
                params={"replacements_remaining": 0},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
            status = data.get("status")
            progress = data.get("progress")
            total = data.get("total")
            current = (status, progress, total)
            if current != last_progress:
                if progress is None:
                    print(f"status={status}", flush=True)
                else:
                    print(f"status={status} progress={progress}/{total}", flush=True)
                last_progress = current
            if status == target or (accept_statuses and status in accept_statuses):
                return data
            if status == "replace":
                raise RuntimeError(f"service requested pod replacement: {data.get('payload')}")
        except Exception as exc:
            print(f"/status error: {exc}", flush=True)
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"timed out waiting for status={target}")


def submit_batch(host: str, prompts: list[dict], seed: int) -> None:
    resp = requests.post(
        f"{host}/generate",
        json={"prompts": prompts, "seed": seed},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"POST /generate failed: {resp.status_code} {resp.text}")
    accepted = resp.json().get("accepted")
    if accepted != len(prompts):
        raise RuntimeError(f"expected accepted={len(prompts)}, got {accepted}")


def download_results(host: str, out_path: Path, expected_stems: set[str]) -> None:
    resp = requests.get(f"{host}/results", timeout=120, stream=True)
    if resp.status_code != 200:
        raise RuntimeError(f"GET /results failed: {resp.status_code} {resp.text}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = b"".join(resp.iter_content(chunk_size=64 * 1024))
    out_path.write_bytes(data)

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        names = zf.namelist()
        js_stems = {Path(name).stem for name in names if name.endswith(".js")}
        timings = json.loads(zf.read("_timings.json")) if "_timings.json" in names else {}
        failed = json.loads(zf.read("_failed.json")) if "_failed.json" in names else {}
    accounted = js_stems | set(failed.keys())
    missing = sorted(expected_stems - accounted)
    print(
        f"results: {len(js_stems)} js, {len(failed)} failed, "
        f"{len(missing)} missing -> {out_path}",
        flush=True,
    )
    for stem in sorted(expected_stems):
        if stem in timings:
            print(f"{stem}: {float(timings[stem]):.2f}s", flush=True)
        elif stem in failed:
            print(f"{stem}: FAILED ({failed[stem]})", flush=True)
    if missing:
        raise RuntimeError(f"missing stems in results zip: {missing[:10]}")


def make_prompts(paths: list[Path], base_url: str, batch_index: int, batch_size: int) -> list[dict]:
    prompts: list[dict] = []
    for offset, path in enumerate(paths):
        global_index = batch_index * batch_size + offset + 1
        prompts.append(
            {
                "stem": f"prompt_{global_index:03d}",
                "image_url": f"{base_url}/{path.name}",
            }
        )
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", default="prompts.txt", type=Path)
    parser.add_argument("--download-dir", default="downloaded_prompts", type=Path)
    parser.add_argument("--results-dir", default="batch_results", type=Path)
    parser.add_argument("--host", default="http://localhost:10009")
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--download-timeout", type=int, default=60)
    parser.add_argument("--status-timeout", type=int, default=7200)
    parser.add_argument("--redownload", action="store_true")
    args = parser.parse_args()

    total_start_time = time.perf_counter()
    host = args.host.rstrip("/")
    urls = read_urls(args.prompts)
    if not urls:
        print(f"ERROR: no non-empty URLs found in {args.prompts}", file=sys.stderr)
        return 2
    if len(urls) % args.batch_size != 0:
        print(
            f"ERROR: expected a multiple of --batch-size={args.batch_size} URLs, "
            f"found {len(urls)} in {args.prompts}",
            file=sys.stderr,
        )
        return 2
    batch_count = args.batches if args.batches is not None else len(urls) // args.batch_size
    expected_count = batch_count * args.batch_size
    if len(urls) < expected_count:
        print(
            f"ERROR: expected at least {expected_count} non-empty URLs "
            f"({batch_count} x {args.batch_size}), found {len(urls)} in {args.prompts}",
            file=sys.stderr,
        )
        return 2
    if len(urls) > expected_count:
        print(
            f"using first {expected_count} URLs "
            f"({batch_count} x {args.batch_size}); ignoring {len(urls) - expected_count}",
            flush=True,
        )
        urls = urls[:expected_count]

    print(f"downloading {len(urls)} images to {args.download_dir}")
    paths = download_all(
        urls,
        args.download_dir,
        workers=args.download_workers,
        timeout=args.download_timeout,
        redownload=args.redownload,
    )

    base_url, server = serve_directory(args.download_dir)
    print(f"serving downloaded images at {base_url}")

    batch_timings: list[dict] = []
    total_images_processed = 0

    try:
        health = requests.get(f"{host}/health", timeout=10)
        health.raise_for_status()
        wait_for_status(host, "ready", timeout=300, accept_statuses={"complete"})

        for batch_index in range(batch_count):
            start = batch_index * args.batch_size
            end = start + args.batch_size
            batch_paths = paths[start:end]
            prompts = make_prompts(batch_paths, base_url, batch_index, args.batch_size)
            stems = {p["stem"] for p in prompts}

            print(f"\n=== batch {batch_index + 1}/{batch_count}: prompts {start + 1}-{end} ===")

            batch_start_time = time.perf_counter()

            submit_batch(host, prompts, seed=args.seed)
            print(f"accepted {len(prompts)} prompts")

            wait_for_status(host, "complete", timeout=args.status_timeout)
            out_path = args.results_dir / f"batch_{batch_index + 1:02d}.zip"
            download_results(host, out_path, stems)

            batch_elapsed = time.perf_counter() - batch_start_time
            seconds_per_image = batch_elapsed / len(prompts)

            batch_timings.append(
                {
                    "batch": batch_index + 1,
                    "images": len(prompts),
                    "seconds": batch_elapsed,
                    "seconds_per_image": seconds_per_image,
                }
            )
            total_images_processed += len(prompts)

            print(
                f"batch {batch_index + 1} time: {batch_elapsed:.2f}s "
                f"({seconds_per_image:.2f}s/image)",
                flush=True,
            )

            if batch_index + 1 < batch_count:
                wait_for_status(host, "complete", timeout=60, accept_statuses={"ready"})

    finally:
        server.shutdown()

    if batch_timings and total_images_processed:
        total_batch_seconds = sum(item["seconds"] for item in batch_timings)
        avg_seconds_per_image = total_batch_seconds / total_images_processed
        total_wall_seconds = time.perf_counter() - total_start_time

        print("\n=== timing summary ===")
        for item in batch_timings:
            print(
                f"batch {item['batch']:02d}: "
                f"{item['seconds']:.2f}s total, "
                f"{item['seconds_per_image']:.2f}s/image"
            )

        print(f"average: {avg_seconds_per_image:.2f}s/image")
        print(f"service total: {total_batch_seconds:.2f}s")
        print(f"wall total: {total_wall_seconds:.2f}s")

    print("\nall batches submitted and results downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())