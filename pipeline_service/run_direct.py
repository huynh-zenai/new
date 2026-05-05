"""CLI for image -> JS generation using the PCG pipeline (direct, no serve.py)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modules.pcg_pipeline.pcg.pipeline import run as pcg_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a Three.js module from a reference image."
    )
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("output", help="Path to the output .js file")
    parser.add_argument("--stem", default="image")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--decompose", dest="use_decomposition", action="store_true", default=False)
    parser.add_argument("--no-decompose", dest="use_decomposition", action="store_false")
    parser.add_argument("--strategies", dest="use_strategies", action="store_true", default=False)
    parser.add_argument("--no-strategies", dest="use_strategies", action="store_false")
    parser.add_argument("--select", dest="use_selection", action="store_true", default=False)
    parser.add_argument("--no-select", dest="use_selection", action="store_false")
    parser.add_argument("--critic", dest="use_critic", action="store_true", default=True)
    parser.add_argument("--no-critic", dest="use_critic", action="store_false")
    parser.add_argument("--max-iters", type=int, default=1)
    parser.add_argument("--candidates", type=int, default=1)
    parser.add_argument("--render-host", default="http://localhost:8000")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    image_path = Path(args.image).expanduser().resolve()
    if not image_path.exists():
        print(f"error: image not found: {image_path}", file=sys.stderr)
        return 2

    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    result = pcg_run(
        image_url=str(image_path),
        stem=args.stem,
        seed=args.seed,
        use_decomposition=args.use_decomposition,
        use_strategies=args.use_strategies,
        use_selection=args.use_selection,
        use_critic=args.use_critic,
        max_iters=args.max_iters,
        render_verify_host=args.render_host,
        candidate_count=args.candidates,
    )

    output_path.write_text(result["js_source"], encoding="utf-8")
    print(f"wrote {output_path}")

    decomposition = result.get("decomposition")
    if isinstance(decomposition, dict):
        print(f"decomposition: {decomposition.get('object_family', 'ok')}")
    selected_strategy = result.get("selected_strategy")
    if isinstance(selected_strategy, dict):
        print(
            "selected strategy: "
            f"{selected_strategy.get('id', 'unknown')} - "
            f"{selected_strategy.get('title', '')}"
        )

    report = result.get("report")
    if report is None:
        print("validator: unavailable")
    else:
        status = "passed" if report.get("passed") else "failed"
        print(f"validator: {status}")
        for failure in (report.get("failures") or [])[:5]:
            stage = failure.get("stage", "?")
            rule = failure.get("rule", "?")
            detail = failure.get("detail", "")
            print(f"  - [{stage}/{rule}] {detail}")
        if not report.get("passed"):
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
