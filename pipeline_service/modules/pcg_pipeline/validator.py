"""Thin subprocess wrapper around the 404-subnet validator CLI.

Shells out to `node <VALIDATOR_SCRIPT> --json <js_path>` and parses the
JSON report. The script is the vendored `tools/validate.js` at the repo
root — it runs the full static-analysis + isolated-vm checks and returns
a report shaped like:

    {
      "passed": bool,
      "stagesRun": [...],
      "metrics": { "vertices": int, "drawCalls": int, "bbox": {...}, ... },
      "failures": [ { "stage": "...", "rule": "...", "detail": "..." }, ... ],
    }

Install requirements (one-time):

    cd validator && npm ci
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path


DEFAULT_VALIDATOR = (
    Path(__file__).resolve().parent.parent.parent / "tools" / "validate.js"
)
VALIDATOR_SCRIPT = Path(os.environ.get("VALIDATOR_SCRIPT", DEFAULT_VALIDATOR))
NODE_BIN = os.environ.get("NODE_BIN") or shutil.which("node") or "node"
VALIDATOR_TIMEOUT = float(os.environ.get("VALIDATOR_TIMEOUT", "30"))
VALIDATOR_INSTALL_TIMEOUT = float(os.environ.get("VALIDATOR_INSTALL_TIMEOUT", "180"))


class ValidatorError(RuntimeError):
    pass


def validator_package_dir() -> Path:
    return VALIDATOR_SCRIPT.resolve().parents[1] / "validator"


def ensure_validator_deps() -> None:
    package_dir = validator_package_dir()
    package_json = package_dir / "package.json"
    if not package_json.exists():
        raise ValidatorError(f"validator package missing: {package_dir}")

    parser_pkg = package_dir / "node_modules" / "@babel" / "parser" / "package.json"
    traverse_pkg = package_dir / "node_modules" / "@babel" / "traverse" / "package.json"
    three_pkg = package_dir / "node_modules" / "three" / "package.json"
    if parser_pkg.exists() and traverse_pkg.exists() and three_pkg.exists():
        return

    npm_bin = shutil.which("npm") or "npm"
    try:
        subprocess.run(
            [npm_bin, "ci", "--omit=dev"],
            cwd=str(package_dir),
            check=True,
            timeout=VALIDATOR_INSTALL_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValidatorError(
            f"validator dependency install timed out after {VALIDATOR_INSTALL_TIMEOUT}s"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise ValidatorError(
            f"validator dependency install failed with exit code {exc.returncode}"
        ) from exc


def validate(js_path: str | Path) -> dict:
    js_path = Path(js_path)
    if not js_path.exists():
        raise ValidatorError(f"file not found: {js_path}")
    if not VALIDATOR_SCRIPT.exists():
        raise ValidatorError(
            f"validator script missing: {VALIDATOR_SCRIPT}. "
            "Run `cd validator && npm ci` in the repo root; if the validator "
            "dir itself is missing, re-vendor it from 404-gen-subnet."
        )

    proc = subprocess.run(
        [NODE_BIN, str(VALIDATOR_SCRIPT), "--json", str(js_path)],
        capture_output=True,
        text=True,
        timeout=VALIDATOR_TIMEOUT,
    )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as e:
        raise ValidatorError(
            f"validator produced non-JSON output (exit={proc.returncode}): "
            f"stdout={proc.stdout[:500]!r} stderr={proc.stderr[:500]!r}"
        ) from e


def summarize_failures(report: dict) -> str:
    """Human-readable one-liner for critic feedback / logs."""
    fails = report.get("failures") or []
    if not fails:
        return "passed"
    return "; ".join(
        f"[{f.get('stage')}/{f.get('rule')}] {f.get('detail')}"
        for f in fails
    )
