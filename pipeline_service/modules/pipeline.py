"""Multi-seed PCG generation pipeline + VLM judge.

Wraps the vendored PCG package (`modules.pcg_pipeline.pcg.pipeline.run`)
to run N candidates in parallel against the local SGLang server (or any
OpenAI-compatible endpoint), then uses a VLM judge to pick the best.

Public surface remains backward compatible with the old pipeline:
  - GenerationPipeline(settings)
  - await pipeline.startup()
  - await pipeline.generate_from_upload(image_bytes, seed) -> GenerationResponse
  - await pipeline.shutdown()
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from config.settings import SettingsConf
from logger_config import logger
from modules.pcg_pipeline import validator as pcg_validator
from modules.pcg_pipeline.pcg import llm as pcg_llm
from modules.pcg_pipeline.pcg import pipeline as pcg_pipeline
from modules.pcg_pipeline.pcg.render_verify import render_js_to_data_urls
from modules.judge_selector import JudgeCandidate, JudgeSelector
from modules.render_service.manager import RenderServiceManager
from schemas.responses import GenerationResponse

_SERVICE_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class CandidateRun:
    seed: int
    js_source: str
    passed: bool
    metrics: Optional[dict]
    render_grid_bytes: Optional[bytes]
    error: Optional[str] = None


class GenerationPipeline:
    """PCG image→JS pipeline. Multi-seed wrapper + VLM judge."""

    def __init__(self, settings: SettingsConf) -> None:
        self.settings = settings
        if not self.settings.output.output_dir.is_absolute():
            self.settings.output.output_dir = _SERVICE_ROOT / self.settings.output.output_dir

        self.render_manager: Optional[RenderServiceManager] = None
        if settings.render.managed:
            self.render_manager = RenderServiceManager(port=settings.render.port)

        self.judge = JudgeSelector(max_image_edge=settings.pcg.image_max_edge)

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def startup(self) -> None:
        self.settings.output.output_dir.mkdir(parents=True, exist_ok=True)

        if self.render_manager:
            logger.info("Starting render service…")
            await asyncio.to_thread(self.render_manager.start)

        # Wire PCG -> SGLang from SettingsConf. The vendored PCG modules read
        # several values at import time, so update both env and module globals.
        os.environ["LLM_BASE_URL"] = self.settings.llm.sglang_url
        os.environ["LLM_MODEL"] = self.settings.llm.model_id
        os.environ["LLM_API_KEY"] = self.settings.llm.api_key
        os.environ["LLM_TEMPERATURE"] = str(self.settings.llm.temperature)
        os.environ["LLM_TEMPERATURE_FORCE"] = "1" if self.settings.pcg.force_temperature_zero else "0"
        os.environ["LLM_MAX_TOKENS"] = str(self.settings.pcg.llm_max_tokens)
        if self.settings.pcg.llm_timeout is None:
            os.environ.pop("LLM_TIMEOUT", None)
        else:
            os.environ["LLM_TIMEOUT"] = str(self.settings.pcg.llm_timeout)
        os.environ["PCG_FILL_MAX_TOKENS"] = str(self.settings.pcg.fill_max_tokens)
        os.environ["PCG_MAX_IMAGE_EDGE"] = str(self.settings.pcg.image_max_edge)
        os.environ["PCG_RENDER_HOST"] = self.settings.pcg.render_host
        os.environ["VALIDATOR_SCRIPT"] = self.settings.pcg.validator_script
        pcg_validator.VALIDATOR_SCRIPT = Path(self.settings.pcg.validator_script)

        logger.info("Checking validator npm dependencies…")
        await asyncio.to_thread(pcg_validator.ensure_validator_deps)

        pcg_llm.configure(
            base_url=self.settings.llm.sglang_url,
            model=self.settings.llm.model_id,
            api_key=self.settings.llm.api_key,
            temperature=self.settings.llm.temperature,
            force_temperature=self.settings.pcg.force_temperature_zero,
            max_tokens=self.settings.pcg.llm_max_tokens,
            timeout=self.settings.pcg.llm_timeout,
            max_image_edge=self.settings.pcg.image_max_edge,
        )
        pcg_pipeline.FILL_MAX_TOKENS = self.settings.pcg.fill_max_tokens
        pcg_pipeline.DEFAULT_RENDER_VERIFY_HOST = self.settings.pcg.render_host

        logger.info(
            f"Pipeline ready | LLM={pcg_llm.LLM_BASE_URL} "
            f"model={pcg_llm.LLM_MODEL} render={self.settings.pcg.render_host}"
        )

    async def shutdown(self) -> None:
        if self.render_manager:
            await asyncio.to_thread(self.render_manager.stop)
        logger.info("Pipeline shut down")

    # ── Public entry point ───────────────────────────────────────────────────

    async def generate_from_upload(
        self,
        image_bytes: bytes,
        seed: int = -1,
        request_label: str | None = None,
    ) -> GenerationResponse:
        return await asyncio.to_thread(self._run_pipeline, image_bytes, seed, request_label)

    # ── Core (sync; runs in thread pool) ─────────────────────────────────────

    def _run_pipeline(
        self,
        image_bytes: bytes,
        request_seed: int,
        request_label: str | None = None,
    ) -> GenerationResponse:
        cfg = self.settings.pcg
        t_start = time.monotonic()
        candidate_seeds = self._candidate_seeds(request_seed, cfg.candidates)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        label = _safe_output_label(request_label)
        dir_name = f"{label}_{ts}" if label else f"gen_{ts}"
        out_dir = self.settings.output.output_dir / dir_name
        save = self.settings.output.save_generated_files
        if save:
            out_dir.mkdir(parents=True, exist_ok=True)
            image_path = out_dir / f"original_image{_image_suffix(image_bytes)}"
            image_path.write_bytes(image_bytes)

        logger.info(
            f"PCG pipeline start | seeds={candidate_seeds} "
            f"stages=decompose:{cfg.use_decomposition},strategies:{cfg.use_strategies},"
            f"select:{cfg.use_selection},critic:{cfg.use_critic} max_iters={cfg.max_iters}"
        )

        # Persist the prompt image to a temp file once — PCG reads from a path.
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            tf.write(image_bytes)
            image_path = tf.name

        try:
            with ThreadPoolExecutor(max_workers=len(candidate_seeds)) as executor:
                futures = {
                    executor.submit(
                        self._run_one_candidate,
                        image_path=image_path,
                        seed=s,
                        out_dir=(out_dir / f"seed_{s}") if save else None,
                    ): s
                    for s in candidate_seeds
                }
                candidates: list[CandidateRun] = [f.result() for f in futures]
        finally:
            try:
                os.unlink(image_path)
            except OSError:
                pass

        winner, judge_issues = self._select_best(image_bytes, candidates, request_seed)
        elapsed = time.monotonic() - t_start

        render_b64 = (
            base64.b64encode(winner.render_grid_bytes).decode()
            if winner.render_grid_bytes else None
        )

        if save:
            (out_dir / "winner.txt").write_text(
                f"selected_seed={winner.seed}\npassed={winner.passed}\n"
                f"request_label={request_label or ''}\n"
                f"judge_issues={judge_issues or ''}\nerror={winner.error or ''}\n",
                encoding="utf-8",
            )
            (out_dir / "module_final.js").write_text(winner.js_source, encoding="utf-8")
            if winner.render_grid_bytes:
                (out_dir / "render_grid.png").write_bytes(winner.render_grid_bytes)
            logger.info(f"Output saved → {out_dir}")

        logger.success(
            f"PCG pipeline complete in {elapsed:.1f}s | passed={winner.passed} "
            f"selected_seed={winner.seed}"
        )

        return GenerationResponse(
            generation_time=elapsed,
            js_source=winner.js_source,
            passed=winner.passed,
            analysis=None,
            render_grid_base64=render_b64,
            final_metrics=winner.metrics,
            selected_seed=winner.seed,
            candidate_seeds=candidate_seeds,
            judge_issues=judge_issues,
            error=winner.error,
        )

    # ── Single-candidate PCG run ─────────────────────────────────────────────

    def _run_one_candidate(
        self,
        image_path: str,
        seed: int,
        out_dir: Optional[Path],
    ) -> CandidateRun:
        cfg = self.settings.pcg
        save = out_dir is not None

        # Per-seed run dir for PCG's internal artifact dumps (renders, PCG JSON).
        pcg_run_dir_token = None
        llm_run_dir_token = None
        if save:
            out_dir.mkdir(parents=True, exist_ok=True)
            run_dir = str(out_dir)
            pcg_run_dir_token = pcg_pipeline.RUN_DIR_VAR.set(run_dir)
            llm_run_dir_token = pcg_llm.RUN_DIR_VAR.set(run_dir)
        else:
            pcg_run_dir_token = pcg_pipeline.RUN_DIR_VAR.set(None)
            llm_run_dir_token = pcg_llm.RUN_DIR_VAR.set(None)

        try:
            try:
                result = pcg_pipeline.run(
                    image_url=image_path,
                    stem=f"seed{seed}",
                    seed=seed,
                    max_iters=cfg.max_iters,
                    use_decomposition=cfg.use_decomposition,
                    use_strategies=cfg.use_strategies,
                    use_selection=cfg.use_selection,
                    use_critic=cfg.use_critic,
                    render_verify_host=cfg.render_host,
                    candidate_count=1,
                )
            except Exception as exc:
                logger.exception(f"Candidate seed {seed}: PCG run failed: {exc}")
                return CandidateRun(
                    seed=seed,
                    js_source=_FALLBACK_JS,
                    passed=False,
                    metrics=None,
                    render_grid_bytes=None,
                    error=str(exc),
                )

            js_source = result.get("js_source") or ""
            report = result.get("report") or {}
            passed = bool(report.get("passed"))
            metrics = report.get("metrics") if isinstance(report, dict) else None
            error = None if passed else _format_report_error(report)

            render_grid_bytes = self._fetch_render_grid(js_source)

            logger.info(
                f"Candidate seed {seed}: complete | passed={passed} "
                f"js_chars={len(js_source)} grid={'yes' if render_grid_bytes else 'no'}"
            )

            return CandidateRun(
                seed=seed,
                js_source=js_source,
                passed=passed,
                metrics=metrics,
                render_grid_bytes=render_grid_bytes,
                error=error,
            )
        finally:
            if pcg_run_dir_token is not None:
                pcg_pipeline.RUN_DIR_VAR.reset(pcg_run_dir_token)
            if llm_run_dir_token is not None:
                pcg_llm.RUN_DIR_VAR.reset(llm_run_dir_token)

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _fetch_render_grid(self, js_source: str) -> Optional[bytes]:
        if not js_source:
            return None
        try:
            urls = render_js_to_data_urls(js_source, self.settings.pcg.render_host, grid=True)
        except Exception as exc:
            logger.warning(f"Render grid fetch failed: {exc}")
            return None
        if not urls:
            return None
        # render_js_to_data_urls always returns data URLs.
        url = urls[0]
        comma = url.find(",")
        if comma < 0:
            return None
        try:
            return base64.b64decode(url[comma + 1:])
        except Exception:
            return None

    def _select_best(
        self,
        image_bytes: bytes,
        candidates: list[CandidateRun],
        request_seed: int,
    ) -> tuple[CandidateRun, Optional[str]]:
        # Order judge inputs deterministically: passing first, then by seed proximity.
        ordered = sorted(
            candidates,
            key=lambda c: (not c.passed, abs(c.seed - max(request_seed, 0)), c.seed),
        )
        judged = [
            JudgeCandidate(seed=c.seed, render_grid_bytes=c.render_grid_bytes, passed=c.passed)
            for c in ordered if c.render_grid_bytes
        ]

        if not judged:
            winner = next((c for c in candidates if c.passed), candidates[0])
            return winner, "no render grids available for judging"

        if len(judged) == 1:
            winner = next(c for c in candidates if c.seed == judged[0].seed)
            return winner, None

        try:
            selection = self.judge.pick_best(
                prompt_image_bytes=image_bytes,
                candidates=judged,
                seed=max(request_seed, 0),
            )
            winner = next(c for c in candidates if c.seed == selection.winner_seed)
            return winner, selection.issues
        except Exception as exc:
            logger.warning(f"Judge selection failed, falling back: {exc}")
            winner = next((c for c in candidates if c.passed), candidates[0])
            return winner, f"judge failed: {exc}"

    @staticmethod
    def _candidate_seeds(seed: int, n: int) -> list[int]:
        n = max(1, n)
        if n == 1:
            return [max(seed, 0)]
        if seed <= 0:
            return list(range(n))
        # Centered window around `seed`.
        half = (n - 1) // 2
        start = seed - half
        return [start + i for i in range(n)]


_FALLBACK_JS = """\
export default function generate(THREE) {
  const g = new THREE.Group();
  const m = new THREE.Mesh(
    new THREE.BoxGeometry(0.5, 0.5, 0.5),
    new THREE.MeshStandardMaterial({ color: 0x808080 })
  );
  g.add(m);
  return g;
}
"""


def _format_report_error(report: object) -> str:
    if not isinstance(report, dict):
        return "validator report unavailable"
    failures = report.get("failures") or []
    if isinstance(failures, list) and failures:
        parts = []
        for failure in failures[:3]:
            if not isinstance(failure, dict):
                continue
            stage = failure.get("stage", "?")
            rule = failure.get("rule", "?")
            detail = str(failure.get("detail", "")).strip()
            parts.append(f"[{stage}/{rule}] {detail}" if detail else f"[{stage}/{rule}]")
        if parts:
            return "; ".join(parts)
    return "validator did not pass"


def _safe_output_label(label: str | None) -> str:
    if not label:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("._-")
    return cleaned[:80]


def _image_suffix(image_bytes: bytes) -> str:
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return ".webp"
    if image_bytes.startswith(b"GIF87a") or image_bytes.startswith(b"GIF89a"):
        return ".gif"
    return ".img"
