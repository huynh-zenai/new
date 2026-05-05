from __future__ import annotations

from typing import Optional
from pydantic import BaseModel


class PipelineOverrides(BaseModel):
    max_refinements: Optional[int] = None
    enable_visual_critique: Optional[bool] = None
    enable_material_tuning: Optional[bool] = None


class GenerationRequest(BaseModel):
    prompt_image: str           # base64-encoded PNG or JPEG
    seed: int = -1
    pipeline: Optional[PipelineOverrides] = None

    class Config:
        json_schema_extra = {
            "example": {
                "prompt_image": "<base64-encoded image>",
                "seed": 42,
                "pipeline": {
                    "max_refinements": 2,
                    "enable_visual_critique": True,
                    "enable_material_tuning": True,
                },
            }
        }
