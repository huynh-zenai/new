from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class GenerationResponse(BaseModel):
    generation_time: float
    js_source: str                          # UTF-8 JS module (the generate(THREE) function)
    passed: bool                            # True only if both render-service and official validator passed
    analysis: Optional[str] = None         # Stage 1 structural decomposition text
    render_grid_base64: Optional[str] = None  # final 4-view render PNG (base64)
    final_metrics: Optional[dict] = None   # official validator metrics (vertices, drawCalls, bbox, etc.)
    selected_seed: Optional[int] = None    # winning seed after multi-seed judging
    candidate_seeds: Optional[list[int]] = None
    judge_issues: Optional[str] = None
    error: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "generation_time": 45.2,
                "js_source": "export default function generate(THREE) { ... }",
                "passed": True,
                "analysis": "1. OBJECT TYPE: chair...",
                "render_grid_base64": "<base64 PNG>",
                "final_metrics": None,
                "selected_seed": 42,
                "candidate_seeds": [41, 42, 43],
                "judge_issues": "model 2 misses some back support detail",
                "error": None,
            }
        }
