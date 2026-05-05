#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
TIMESTAMP_SUFFIX_RE = re.compile(r"_(\d{8}T\d{6}Z)$")


def default_paths() -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parent
    logs_dir = repo_root / "logs"
    source_dir = Path("/home/shadeform/benchmark")
    return logs_dir, source_dir


def parse_args() -> argparse.Namespace:
    default_logs_dir, default_source_dir = default_paths()

    parser = argparse.ArgumentParser(
        description="Create 1x2 source-vs-render comparison images from run logs."
    )
    parser.add_argument(
        "logs_dir",
        nargs="?",
        default=str(default_logs_dir),
        help=f"Path to the logs directory. Default: {default_logs_dir}",
    )
    parser.add_argument(
        "--source-dir",
        default=str(default_source_dir),
        help=f"Folder containing source images. Default: {default_source_dir}",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Where to write comparisons. Default: <logs_dir>/comparisons_prompt",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=512,
        help="Target panel height for each image before composing.",
    )
    parser.add_argument(
        "--background",
        default="#111111",
        help="Background color for the comparison canvas.",
    )
    return parser.parse_args()


def normalize_run_stem(run_name: str) -> str:
    return TIMESTAMP_SUFFIX_RE.sub("", run_name)


def find_source_image(source_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTS:
        candidate = source_dir / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    matches = []
    for ext in IMAGE_EXTS:
        matches.extend(sorted(source_dir.glob(f"{stem}*{ext}")))
    return matches[0] if matches else None


def find_render_image(run_dir: Path) -> Path | None:
    preferred = run_dir / "final.png"
    if preferred.is_file():
        return preferred
    candidates = sorted(run_dir.glob("final*.png"))
    return candidates[0] if candidates else None


def fit_to_height(image: Image.Image, target_height: int) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    if height <= 0:
        return image
    target_width = max(1, round(width * (target_height / height)))
    return image.resize((target_width, target_height), Image.Resampling.LANCZOS)


def load_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        return ImageFont.load_default()


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    x, y = xy
    bbox = draw.textbbox((x, y), text, font=font)
    pad_x = 10
    pad_y = 8
    rect = (
        bbox[0] - pad_x,
        bbox[1] - pad_y,
        bbox[2] + pad_x,
        bbox[3] + pad_y,
    )
    draw.rounded_rectangle(rect, radius=6, fill=(0, 0, 0))
    draw.text((x, y), text, fill=(255, 255, 255), font=font)


def make_comparison(source_path: Path, render_path: Path, output_path: Path, target_height: int, background: str) -> None:
    left = fit_to_height(Image.open(source_path), target_height)
    right = fit_to_height(Image.open(render_path), target_height)

    gutter = 24
    margin = 24
    label_band = 64

    canvas_width = margin + left.width + gutter + right.width + margin
    canvas_height = margin + label_band + target_height + margin
    canvas = Image.new("RGB", (canvas_width, canvas_height), color=background)

    left_x = margin
    right_x = margin + left.width + gutter
    image_y = margin + label_band

    canvas.paste(left, (left_x, image_y))
    canvas.paste(right, (right_x, image_y))

    draw = ImageDraw.Draw(canvas)
    font = load_font()
    draw_label(draw, (left_x, margin + 16), "Source", font)
    draw_label(draw, (right_x, margin + 16), "Rendered", font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def main() -> int:
    args = parse_args()

    logs_dir = Path(args.logs_dir).expanduser().resolve()
    source_dir = Path(args.source_dir).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else logs_dir / "comparisons"
    )

    if not logs_dir.is_dir():
        raise SystemExit(f"error: logs dir not found: {logs_dir}")
    if not source_dir.is_dir():
        raise SystemExit(f"error: source dir not found: {source_dir}")

    run_dirs = sorted(
        path for path in logs_dir.iterdir()
        if path.is_dir() and path.name not in {"comparisons", "latest"}
    )

    written = 0
    skipped = 0

    for run_dir in run_dirs:
        stem = normalize_run_stem(run_dir.name)
        source_path = find_source_image(source_dir, stem)
        render_path = find_render_image(run_dir)

        if source_path is None or render_path is None:
            skipped += 1
            missing = []
            if source_path is None:
                missing.append("source")
            if render_path is None:
                missing.append("render")
            print(f"skip {run_dir.name}: missing {', '.join(missing)}")
            continue

        output_path = output_dir / f"{run_dir.name}.png"
        make_comparison(
            source_path=source_path,
            render_path=render_path,
            output_path=output_path,
            target_height=args.height,
            background=args.background,
        )
        written += 1
        print(f"wrote {output_path}")

    print(f"done: wrote {written}, skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
