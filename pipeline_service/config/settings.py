from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings


def _resolve_config_file() -> Path:
    env_path = os.environ.get("CONFIG_FILE")
    if env_path:
        return Path(env_path)

    candidates = [
        Path(__file__).resolve().parents[2] / "configuration.yaml",
        Path("/workspace/configuration.yaml"),
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


_CONFIG_FILE = _resolve_config_file()


class APIConfig(BaseModel):
    api_title: str = "404-GEN Three.js Generation Service"
    host: str = "0.0.0.0"
    port: int = 10006
    debug: bool = False
    timeout: float | None = None
    batch_concurrency: int = 4


class OutputConfig(BaseModel):
    save_generated_files: bool = True
    output_dir: Path = Path("generated_outputs")


class LLMConfig(BaseModel):
    provider: Literal["sglang"] = "sglang"
    sglang_url: str = "http://127.0.0.1:30000/v1"
    model_id: str = "Qwen/Qwen3.5-397B-A17B-FP8"
    api_key: str = "sglang-test"
    temperature: float = 0.0
    enable_thinking: bool = False
    timeout: float | None = None

    @property
    def base_url(self) -> str:
        return self.sglang_url

    @property
    def is_gemini(self) -> bool:
        return False


class RenderConfig(BaseModel):
    port: int = 80
    timeout: int | None = None
    managed: bool = True    # start the Node.js process; False = connect to external service

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class PipelineConfig(BaseModel):
    warmup_enabled: bool = True
    warmup_image_path: str = "warmup/pumpkin.png"
    warmup_seed: int = 42

    def resolve_warmup_image_path(self) -> Path:
        p = Path(self.warmup_image_path)
        if p.is_absolute():
            return p
        return Path(__file__).resolve().parents[1] / p


class PCGConfig(BaseModel):
    """Settings for the PCG (procedural-content) image→JS pipeline.

    These map 1:1 to the env vars the vendored package reads at import time.
    """
    use_decomposition: bool = False
    use_strategies: bool = False
    use_selection: bool = False
    use_critic: bool = True
    max_iters: int = 2
    candidates: int = 3
    render_host: str = "http://127.0.0.1:80"
    fill_max_tokens: int = 8000
    llm_max_tokens: int = 16000
    llm_timeout: float | None = None
    image_max_edge: int = 1024
    validator_script: str = "/workspace/tools/validate.js"
    force_temperature_zero: bool = True   # forces every PCG stage's temperature to settings.llm.temperature (0.0) — deterministic mode


class SGLangConfig(BaseModel):
    model_path: str = "Qwen/Qwen3.5-397B-A17B-FP8"
    tp: int = 4
    port: int = 30000
    host: str = "0.0.0.0"
    cache_root: str | None = None
    mem_fraction_static: float = 0.80
    max_running_requests: int = 32
    context_len: int = 32768
    cuda_graph_max_bs: int = 16
    enable_torch_compile: bool = False
    nccl_p2p_disable: bool = False
    nccl_p2p_level: str = "NVL"
    disable_cuda_graph: bool = False
    deepgemm_min_dim: int = 2048
    disable_jit_deepgemm: bool = False
    disable_batch_invariant_mm_deepgemm: bool = False
    enable_batch_invariant_mm_fallback_variant: bool = False
    disable_custom_all_reduce: bool = True


class SettingsConf(BaseSettings):
    api: APIConfig = APIConfig()
    output: OutputConfig = OutputConfig()
    sglang: SGLangConfig = SGLangConfig()
    llm: LLMConfig = LLMConfig()
    render: RenderConfig = RenderConfig()
    pipeline: PipelineConfig = PipelineConfig()
    pcg: PCGConfig = PCGConfig()


def _load_yaml(path: Path) -> dict:
    try:
        return yaml.safe_load(path.read_text()) or {}
    except FileNotFoundError:
        return {}


_data = _load_yaml(_CONFIG_FILE)
settings = SettingsConf.model_validate(_data)
