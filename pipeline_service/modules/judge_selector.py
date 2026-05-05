from __future__ import annotations

import base64
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from logger_config import logger
from modules.pcg_pipeline.pcg.llm import chat

try:
    from PIL import Image  # type: ignore
    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False


SYSTEM_PROMPT = """
You are a specialized 3D model evaluation system.
Analyze visual quality and prompt adherence with expert precision.
Always respond with valid JSON only."""

USER_PROMPT_IMAGE = """Does each 3D model match the image prompt?

Penalty 0-10:
0 = Perfect match
3 = Minor issues (slight shape differences, missing small details)
5 = Moderate issues (wrong style, significant details missing)
7 = Major issues (wrong category but related, e.g. chair vs stool)
10 = Completely wrong object

Output JSON only: {"penalty_1": <0-10>, "penalty_2": <0-10>, "issues": "<brief>"}"""


class JudgeResponse(BaseModel):
    penalty_1: int
    penalty_2: int
    issues: str


@dataclass
class JudgeCandidate:
    seed: int
    render_grid_bytes: bytes
    passed: bool


@dataclass
class JudgeSelection:
    winner_seed: int
    issues: str | None = None


class JudgeSelector:
    """VLM pairwise duel selector — picks the best of N candidate render grids.

    Uses the PCG package's `chat()` so the same SGLang/OpenRouter LLM endpoint
    serves both generation and judging. No local OpenAI client state.
    """

    def __init__(self, max_image_edge: int = 512) -> None:
        self.max_image_edge = max_image_edge

    def pick_best(
        self,
        prompt_image_bytes: bytes,
        candidates: list[JudgeCandidate],
        seed: int,
    ) -> JudgeSelection:
        if not candidates:
            raise ValueError("No candidates provided to JudgeSelector")

        if len(candidates) == 1:
            return JudgeSelection(winner_seed=candidates[0].seed)

        scores = {c.seed: 0 for c in candidates}
        issues_by_seed: dict[int, list[str]] = {c.seed: [] for c in candidates}
        pairs = [
            (candidates[i], candidates[j])
            for i in range(len(candidates))
            for j in range(i + 1, len(candidates))
        ]

        with ThreadPoolExecutor(max_workers=len(pairs)) as executor:
            futures = [
                executor.submit(self._evaluate_pair, prompt_image_bytes, left, right, seed)
                for left, right in pairs
            ]
            for future in futures:
                left_seed, right_seed, outcome, issues = future.result()
                if outcome == -1:
                    scores[left_seed] += 1
                    scores[right_seed] -= 1
                elif outcome == 1:
                    scores[left_seed] -= 1
                    scores[right_seed] += 1
                if issues:
                    issues_by_seed[left_seed].append(issues)
                    issues_by_seed[right_seed].append(issues)

        winner = max(
            candidates,
            key=lambda c: (c.passed, scores[c.seed], -c.seed),
        )
        winner_issues = "; ".join(dict.fromkeys(issues_by_seed[winner.seed])) or None
        return JudgeSelection(winner_seed=winner.seed, issues=winner_issues)

    def _evaluate_pair(
        self,
        prompt_image_bytes: bytes,
        left: JudgeCandidate,
        right: JudgeCandidate,
        seed: int,
    ) -> tuple[int, int, Literal[-1, 0, 1], str]:
        if left.passed != right.passed:
            outcome: Literal[-1, 0, 1] = -1 if left.passed else 1
            return left.seed, right.seed, outcome, ""

        outcome, issues = self._evaluate_duel(
            prompt_image_bytes, left.seed, left.render_grid_bytes,
            right.seed, right.render_grid_bytes, seed,
        )
        return left.seed, right.seed, outcome, issues

    def _evaluate_duel(
        self,
        prompt_image_bytes: bytes,
        left_seed: int,
        left_bytes: bytes,
        right_seed: int,
        right_bytes: bytes,
        seed: int,
    ) -> tuple[Literal[-1, 0, 1], str]:
        result_1 = self._ask_judge(prompt_image_bytes, left_bytes, right_bytes, seed)
        result_2 = self._ask_judge(prompt_image_bytes, right_bytes, left_bytes, seed)

        left_penalty = (result_1.penalty_1 + result_2.penalty_2) / 2
        right_penalty = (result_1.penalty_2 + result_2.penalty_1) / 2

        if abs(left_penalty - right_penalty) <= 1:
            outcome: Literal[-1, 0, 1] = 0
        elif left_penalty < right_penalty:
            outcome = -1
        else:
            outcome = 1

        logger.info(
            f"Judge duel: seed {left_seed} vs seed {right_seed} penalties "
            f"{left_penalty:.2f} vs {right_penalty:.2f} -> outcome={outcome}"
        )
        return outcome, result_1.issues

    def _ask_judge(
        self,
        prompt_image_bytes: bytes,
        left_bytes: bytes,
        right_bytes: bytes,
        seed: int,
    ) -> JudgeResponse:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image prompt to generate 3D model:"},
                    {"type": "image_url", "image_url": {"url": self._data_url(prompt_image_bytes)}},
                    {"type": "text", "text": "First 3D model (4 different views):"},
                    {"type": "image_url", "image_url": {"url": self._data_url(left_bytes, mime="image/png")}},
                    {"type": "text", "text": "Second 3D model (4 different views):"},
                    {"type": "image_url", "image_url": {"url": self._data_url(right_bytes, mime="image/png")}},
                    {"type": "text", "text": USER_PROMPT_IMAGE},
                ],
            },
        ]

        try:
            content = chat(
                messages,
                temperature=0.0,
                max_tokens=1024,
                seed=max(seed, 0),
                stage="judge",
            )
        except Exception as exc:
            logger.warning(f"Judge call failed: {exc}")
            return JudgeResponse(penalty_1=5, penalty_2=5, issues=f"judge error: {exc}")

        return self._parse_response(content)

    def _data_url(self, image_bytes: bytes, mime: str = "image/jpeg") -> str:
        if _HAS_PIL and self.max_image_edge > 0:
            try:
                with Image.open(io.BytesIO(image_bytes)) as img:
                    img = img.copy()
                    img.thumbnail((self.max_image_edge, self.max_image_edge), Image.Resampling.LANCZOS)
                    if img.mode == "RGBA":
                        background = Image.new("RGB", img.size, (255, 255, 255))
                        background.paste(img, mask=img.getchannel("A"))
                        img = background
                    elif img.mode != "RGB":
                        img = img.convert("RGB")
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=85, optimize=True)
                    encoded = base64.b64encode(buf.getvalue()).decode()
                    return f"data:image/jpeg;base64,{encoded}"
            except Exception as exc:
                logger.debug(f"Judge image downscale failed: {exc}")

        b64 = base64.b64encode(image_bytes).decode()
        return f"data:{mime};base64,{b64}"

    @staticmethod
    def _parse_response(content: str) -> JudgeResponse:
        try:
            return JudgeResponse.model_validate_json(content)
        except Exception:
            pass
        match = re.search(r"\{[\s\S]*?\}", content)
        if not match:
            return JudgeResponse(penalty_1=5, penalty_2=5, issues="unparseable judge response")
        try:
            return JudgeResponse.model_validate(json.loads(match.group(0)))
        except Exception:
            return JudgeResponse(penalty_1=5, penalty_2=5, issues="malformed judge JSON")
