from __future__ import annotations

import asyncio
import contextlib
import io
import json
import zipfile
from contextlib import asynccontextmanager
from enum import Enum
from typing import Optional

import httpx
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from config.settings import settings
from logger_config import logger
from modules.pipeline import GenerationPipeline

# ── State machine ─────────────────────────────────────────────────────────────

class Status(str, Enum):
    WARMING_UP = "warming_up"
    READY      = "ready"
    GENERATING = "generating"
    COMPLETE   = "complete"
    REPLACE    = "replace"


class BatchState:
    def __init__(self) -> None:
        self.status: Status = Status.WARMING_UP
        self.current_stems: frozenset[str] = frozenset()
        self.results: dict[str, str] = {}   # stem → js_source
        self.failed: dict[str, str] = {}    # stem → reason
        self.progress: int = 0
        self.total: int = 0
        self._zip_cache: Optional[bytes] = None
        self._lock = asyncio.Lock()
        self.gpu_degraded: bool = False
        self.benchmark_payload: Optional[dict] = None

    def build_zip(self) -> bytes:
        if self._zip_cache is not None:
            return self._zip_cache
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for stem, js in self.results.items():
                zf.writestr(f"{stem}.js", js.encode("utf-8"))
            if self.failed:
                zf.writestr("_failed.json", json.dumps(self.failed))
        self._zip_cache = buf.getvalue()
        return self._zip_cache

    def start_batch(self, stems: frozenset[str], total: int) -> None:
        self.status = Status.GENERATING
        self.current_stems = stems
        self.results = {}
        self.failed = {}
        self.progress = 0
        self.total = total
        self._zip_cache = None


state = BatchState()
pipeline: Optional[GenerationPipeline] = None
startup_warmup_task: Optional[asyncio.Task] = None

# ── Lifespan ──────────────────────────────────────────────────────────────────

async def _run_gpu_benchmark() -> None:
    """Run GPU health benchmark and update state.gpu_degraded / state.benchmark_payload."""
    try:
        from modules.gpu_benchmark import MIN_TFLOPS, MIN_VRAM_GB, run_benchmark
    except ImportError:
        logger.warning("torch not available — skipping GPU benchmark")
        return

    logger.info("Running GPU benchmark (compute + VRAM)...")
    results = await asyncio.to_thread(run_benchmark)

    for r in results:
        logger.info(f"  GPU {r.gpu_id} ({r.gpu_name}): {r.tflops} TFLOPS, {r.vram_gb} GB VRAM — {'OK' if r.passed else 'FAIL'}")

    failed = [r for r in results if not r.passed]
    state.benchmark_payload = {
        "benchmark": "gpu_health",
        "threshold_tflops": MIN_TFLOPS,
        "threshold_vram_gb": MIN_VRAM_GB,
        "all_passed": len(failed) == 0,
        "gpus": [
            {
                "gpu_id": r.gpu_id,
                "gpu_name": r.gpu_name,
                "tflops": r.tflops,
                "compute_passed": r.compute_passed,
                "vram_gb": r.vram_gb,
                "vram_passed": r.vram_passed,
                "passed": r.passed,
            }
            for r in results
        ],
    }

    if failed:
        state.gpu_degraded = True
        logger.warning(f"GPU benchmark failed for {len(failed)}/{len(results)} GPUs")
    else:
        logger.info("GPU benchmark passed — all GPUs healthy")


async def _run_startup_warmup() -> None:
    global startup_warmup_task
    try:
        if pipeline is None:
            raise RuntimeError("Pipeline not initialized for startup warmup")

        warmup_image = settings.pipeline.resolve_warmup_image_path()
        if not warmup_image.exists():
            logger.warning(f"Startup warmup skipped: image not found at {warmup_image}")
            return

        logger.info(f"Startup warmup begin | image={warmup_image} seed={settings.pipeline.warmup_seed}")
        image_bytes = await asyncio.to_thread(warmup_image.read_bytes)
        result = await pipeline.generate_from_upload(
            image_bytes,
            seed=settings.pipeline.warmup_seed,
            request_label="startup_warmup",
        )
        logger.info(
            f"Startup warmup complete | passed={result.passed} "
            f"selected_seed={result.selected_seed} js_chars={len(result.js_source)}"
        )
    except Exception as exc:
        logger.exception(f"Startup warmup failed: {exc}")
    finally:
        state.status = Status.READY
        startup_warmup_task = None
        logger.info("Service ready")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, startup_warmup_task
    pipeline = GenerationPipeline(settings)
    await pipeline.startup()
    await _run_gpu_benchmark()
    if settings.pipeline.warmup_enabled:
        state.status = Status.WARMING_UP
        startup_warmup_task = asyncio.create_task(_run_startup_warmup())
    else:
        state.status = Status.READY
        logger.info("Service ready")
    try:
        yield
    finally:
        if startup_warmup_task is not None:
            startup_warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await startup_warmup_task
        await pipeline.shutdown()


app = FastAPI(title=settings.api.api_title, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request / response models ─────────────────────────────────────────────────

class Prompt(BaseModel):
    stem: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    image_url: str

class GenerateBatchRequest(BaseModel):
    prompts: list[Prompt]
    seed: int = 0

    @model_validator(mode="after")
    def validate_unique_stems(self) -> "GenerateBatchRequest":
        stems = [prompt.stem for prompt in self.prompts]
        if len(stems) != len(set(stems)):
            raise ValueError("prompt stems must be unique within a batch")
        return self

# ── Background batch processor ────────────────────────────────────────────────

async def _download_image(url: str) -> bytes:
    async with httpx.AsyncClient(timeout=None) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        return resp.content


async def _process_batch(prompts: list[Prompt], seed: int) -> None:
    try:
        state.gpu_degraded = False
        state.benchmark_payload = None

        await _run_gpu_benchmark()

        if state.gpu_degraded:
            # Pause so the orchestrator can poll /status and act on the replace
            # signal before generation proceeds.
            await asyncio.sleep(15)

        concurrency = max(1, min(settings.api.batch_concurrency, len(prompts)))
        semaphore = asyncio.Semaphore(concurrency)
        progress_lock = asyncio.Lock()
        logger.info(f"Processing batch with concurrency={concurrency}")

        async def _mark_done() -> int:
            async with progress_lock:
                state.progress += 1
                return state.progress

        async def _process_one(index: int, prompt: Prompt) -> None:
            async with semaphore:
                try:
                    logger.info(f"[{index}/{state.total}] Downloading {prompt.stem}…")
                    image_bytes = await _download_image(prompt.image_url)
                except Exception as exc:
                    logger.error(f"Image download failed for {prompt.stem}: {exc}")
                    state.failed[prompt.stem] = f"image download failed: {exc}"
                    done = await _mark_done()
                    logger.info(f"[{done}/{state.total}] {prompt.stem} complete after download failure")
                    return

                try:
                    if pipeline is None:
                        raise RuntimeError("pipeline is not initialized")
                    logger.info(f"[{index}/{state.total}] Generating {prompt.stem}…")
                    result = await pipeline.generate_from_upload(
                        image_bytes,
                        seed=seed,
                        request_label=prompt.stem,
                    )
                    if result.passed:
                        state.results[prompt.stem] = result.js_source
                        logger.info(f"{prompt.stem} done (passed=True)")
                    else:
                        reason = result.error or result.judge_issues or "generation did not pass validation"
                        state.failed[prompt.stem] = reason
                        logger.error(f"{prompt.stem} failed validation: {reason}")
                except Exception as exc:
                    logger.exception(f"Generation failed for {prompt.stem}: {exc}")
                    state.failed[prompt.stem] = str(exc)
                finally:
                    done = await _mark_done()
                    logger.info(f"[{done}/{state.total}] {prompt.stem} processed")

        await asyncio.gather(
            *[_process_one(index, prompt) for index, prompt in enumerate(prompts, start=1)]
        )
    except Exception as exc:
        logger.exception(f"Batch processor crashed: {exc}")
        for prompt in prompts:
            if prompt.stem not in state.results and prompt.stem not in state.failed:
                state.failed[prompt.stem] = f"batch processor crashed: {exc}"
    finally:
        for prompt in prompts:
            if prompt.stem not in state.results and prompt.stem not in state.failed:
                state.failed[prompt.stem] = "generation did not complete"
        state.progress = state.total
        state.status = Status.COMPLETE
        logger.success(f"Batch complete: {len(state.results)} succeeded, {len(state.failed)} failed")


def _conflict_response(current_status: Status, detail: str = "Cannot accept batch") -> JSONResponse:
    return JSONResponse(
        status_code=409,
        content={"detail": detail, "current_status": current_status.value},
    )

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/status")
async def get_status(replacements_remaining: int = Query(default=0)):
    if state.gpu_degraded:
        if replacements_remaining > 0:
            logger.warning(
                f"Requesting pod replacement: GPU benchmark failed. "
                f"Replacements remaining: {replacements_remaining}"
            )
            return {
                "status": Status.REPLACE,
                "progress": None,
                "total": None,
                "payload": state.benchmark_payload,
            }
        logger.warning("GPU benchmark failed but no replacements left — pushing through")

    if state.status == Status.GENERATING:
        return {
            "status": state.status,
            "progress": state.progress,
            "total": state.total,
            "payload": state.benchmark_payload,
        }
    return {
        "status": state.status,
        "progress": None,
        "total": None,
        "payload": state.benchmark_payload,
    }


@app.post("/generate")
async def generate_batch(request: GenerateBatchRequest):
    async with state._lock:
        incoming_stems = frozenset(p.stem for p in request.prompts)

        # Idempotency: same batch already in flight or complete
        if state.status in (Status.GENERATING, Status.COMPLETE):
            if incoming_stems == state.current_stems:
                return {"accepted": len(request.prompts)}
            if state.status == Status.GENERATING:
                return _conflict_response(state.status)

        if state.status in (Status.WARMING_UP, Status.REPLACE):
            return _conflict_response(state.status)

        state.start_batch(incoming_stems, len(request.prompts))

    asyncio.create_task(_process_batch(request.prompts, request.seed))
    return {"accepted": len(request.prompts)}


@app.get("/results")
async def get_results():
    if state.status != Status.COMPLETE:
        return _conflict_response(state.status, detail="Not in complete state")

    zip_bytes = state.build_zip()

    async def _stream():
        chunk_size = 64 * 1024
        for i in range(0, len(zip_bytes), chunk_size):
            yield zip_bytes[i : i + chunk_size]

    return StreamingResponse(
        _stream(),
        media_type="application/zip",
        headers={"Transfer-Encoding": "chunked"},
    )


# ── Dev convenience endpoints (not part of competition API) ───────────────────

@app.get("/ping")
async def ping():
    return {"status": "pong"}


@app.get("/setup/info")
async def setup_info():
    return settings.model_dump()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=settings.api.host, port=settings.api.port, reload=False)
