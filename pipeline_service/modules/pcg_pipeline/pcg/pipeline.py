"""image -> staged planning -> PCG -> competition-legal generate.js"""

from __future__ import annotations

import base64
import contextvars
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from modules.pcg_pipeline.pcg.critic import critique_pcg
from modules.pcg_pipeline.pcg.interpreter import compile_pcg
from modules.pcg_pipeline.pcg.llm import chat, extract_json_block, image_data_url
from modules.pcg_pipeline.pcg.prompts import (
    DECOMPOSE_SYSTEM,
    FILL_SYSTEM,
    GEN_SYSTEM,
    SELECT_SYSTEM,
    STRATEGY_SYSTEM,
)
from modules.pcg_pipeline.pcg.render_verify import render_js_to_data_urls
from modules.pcg_pipeline.pcg.schema import (
    PCG,
    ExtrudeNode,
    JoinNode,
    LatheNode,
    PrimitiveNode,
    RadialRepeatNode,
    RepeatNode,
    ShapeNode,
    SymmetryNode,
    TransformNode,
    TubeNode,
)
from modules.pcg_pipeline.pcg.skeleton import build_skeleton, skeleton_is_trivial
from modules.pcg_pipeline.validator import ValidatorError, validate

MAX_GEN_ATTEMPTS = int(os.environ.get("PCG_GEN_ATTEMPTS", "3"))
FILL_MAX_TOKENS = int(os.environ.get("PCG_FILL_MAX_TOKENS", "8000"))
DEFAULT_MAX_ITERS = int(os.environ.get("PCG_MAX_ITERS", "2"))
DEFAULT_CANDIDATES = int(os.environ.get("PCG_CANDIDATES", "3"))
DEFAULT_RENDER_VERIFY_HOST = os.environ.get("PCG_RENDER_HOST", "http://localhost:8000")
LOG_RAW_LLM_ON_FAILURE = os.environ.get("PCG_LOG_RAW_LLM", "").lower() in {"1", "true", "yes", "on"}
PLANNING_MODEL = os.environ.get("PCG_PLANNING_MODEL") or None
RUN_DIR = os.environ.get("PCG_RUN_DIR") or None
QUALITY_GUARD_ENABLED = os.environ.get("PCG_ENABLE_QUALITY_GUARD", "").lower() in {"1", "true", "yes", "on"}
RUN_DIR_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "pcg_run_dir",
    default=None,
)


def _log(msg: str) -> None:
    print(f"[pcg] {msg}", flush=True)


@contextmanager
def _timed(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        _log(f"timing {label}: {time.perf_counter() - start:.2f}s")


def _run_dir() -> Path | None:
    run_dir = RUN_DIR_VAR.get() or os.environ.get("PCG_RUN_DIR") or RUN_DIR
    if not run_dir:
        return None
    p = Path(run_dir)
    try:
        p.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        _log(f"run dir: mkdir failed: {e}")
        return None
    return p


def _dump_renders(label: str, urls: list[str]) -> None:
    """Decode data: URLs and write them into $PCG_RUN_DIR as PNGs. No-op if env unset."""
    dump_dir = _run_dir()
    if dump_dir is None or not urls:
        return
    suffix_multi = len(urls) > 1
    written: list[str] = []
    for i, url in enumerate(urls):
        if not isinstance(url, str) or not url.startswith("data:image"):
            continue
        comma = url.find(",")
        if comma < 0:
            continue
        try:
            data = base64.b64decode(url[comma + 1 :])
        except Exception:
            continue
        name = f"{label}_{i}.png" if suffix_multi else f"{label}.png"
        path = dump_dir / name
        try:
            path.write_bytes(data)
            written.append(name)
        except Exception as e:
            _log(f"render dump: write failed {name}: {e}")
    if written:
        _log(f"render dump: wrote {', '.join(written)}")


def _dump_pcg(label: str, pcg: PCG) -> None:
    """Write pcg_<label>.json into $PCG_RUN_DIR. No-op if env unset."""
    dump_dir = _run_dir()
    if dump_dir is None:
        return
    path = dump_dir / f"pcg_{label}.json"
    try:
        path.write_text(
            pcg.model_dump_json(indent=2, exclude_none=True, exclude_defaults=True),
            encoding="utf-8",
        )
        _log(f"pcg dump: wrote {path.name}")
    except Exception as e:
        _log(f"pcg dump: write failed {path.name}: {e}")


def _dump_json(label: str, data: dict) -> None:
    """Write an arbitrary JSON blob into $PCG_RUN_DIR. No-op if env unset."""
    dump_dir = _run_dir()
    if dump_dir is None:
        return
    path = dump_dir / f"{label}.json"
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        _log(f"json dump: wrote {path.name}")
    except Exception as e:
        _log(f"json dump: write failed {path.name}: {e}")


def _make_ref_url(image_url: str) -> str:
    if image_url.startswith(("http://", "https://", "data:")):
        return image_url
    return image_data_url(image_url)


def _json_prompt_content(ref_url: str, text: str) -> list[dict]:
    return [
        {"type": "image_url", "image_url": {"url": ref_url}},
        {"type": "text", "text": text},
    ]


def _decompose_reference(ref_url: str, seed: int, hint: str = "") -> dict | None:
    user_text = "Analyze the reference image and return a concise structured decomposition plan."
    if hint:
        user_text += f"\n\nExtra guidance: {hint}"
    resp = chat(
        [{"role": "system", "content": DECOMPOSE_SYSTEM}, {"role": "user", "content": _json_prompt_content(ref_url, user_text)}],
        temperature=0.2,
        seed=seed,
        model=PLANNING_MODEL,
    )
    data = extract_json_block(resp)
    return data if isinstance(data, dict) else None


def _generate_strategies(ref_url: str, seed: int, decomposition: dict, candidate_count: int) -> list[dict]:
    user_text = (
        f"Return {candidate_count} candidate reconstruction strategies for this reference image.\n\n"
        "Decomposition plan:\n```json\n"
        f"{json.dumps(decomposition, separators=(',', ':'))}\n```"
    )
    resp = chat(
        [{"role": "system", "content": STRATEGY_SYSTEM}, {"role": "user", "content": _json_prompt_content(ref_url, user_text)}],
        temperature=0.35,
        seed=seed,
        model=PLANNING_MODEL,
    )
    data = extract_json_block(resp)
    if not isinstance(data, dict):
        return []
    strategies = data.get("strategies")
    if not isinstance(strategies, list):
        return []
    return [s for s in strategies if isinstance(s, dict)][: max(1, candidate_count)]


def _select_strategy(ref_url: str, seed: int, decomposition: dict, strategies: list[dict]) -> dict | None:
    user_text = (
        "Choose the best strategy for reconstructing this image.\n\n"
        "Decomposition plan:\n```json\n"
        f"{json.dumps(decomposition, separators=(',', ':'))}\n```\n\n"
        "Candidate strategies:\n```json\n"
        f"{json.dumps({'strategies': strategies}, separators=(',', ':'))}\n```"
    )
    resp = chat(
        [{"role": "system", "content": SELECT_SYSTEM}, {"role": "user", "content": _json_prompt_content(ref_url, user_text)}],
        temperature=0.1,
        seed=seed,
        model=PLANNING_MODEL,
    )
    data = extract_json_block(resp)
    return data if isinstance(data, dict) else None


def _strategy_hint(decomposition: dict | None, strategy: dict | None, hint: str) -> str:
    parts: list[str] = []
    if hint:
        parts.append(f"User guidance: {hint}")
    if decomposition:
        parts.append(
            "Decomposition plan:\n```json\n"
            + json.dumps(decomposition, separators=(",", ":"))
            + "\n```"
        )
    if strategy:
        parts.append(
            "Selected reconstruction strategy:\n```json\n"
            + json.dumps(strategy, separators=(",", ":"))
            + "\n```"
        )
    return "\n\n".join(parts)


_SIDE_DETAIL_KEYWORDS = (
    "side",
    "mirror",
    "handle",
    "decal",
    "fender",
    "arch",
    "tank",
    "exhaust",
    "door",
    "wheel",
    "leg",
    "arm",
    "ear",
    "eye",
)

_FOUR_WHEEL_VEHICLE_KEYS = (
    "car",
    "truck",
    "bus",
    "van",
    "jeep",
    "tractor",
    "quad",
    "atv",
)

_TWO_WHEEL_VEHICLE_KEYS = (
    "motorcycle",
    "bicycle",
    "bike",
    "scooter",
    "moped",
)


def _quality_issue(pcg: PCG) -> str | None:
    """Catch prompt-visible graph mistakes that are schema-valid but ugly.

    This is intentionally narrow. It targets a common bilateral failure where
    the model creates one X-symmetry group for wheels/limbs, then leaves a
    separate root-level side-details group on only +X or only -X.
    """
    if not _has_x_symmetry(pcg.root, pcg):
        return None
    root = pcg.nodes.get(pcg.root)
    if not isinstance(root, JoinNode):
        return None

    for child_id in root.children:
        child = pcg.nodes.get(child_id)
        if isinstance(child, SymmetryNode) and child.axis == "x":
            continue
        names = _subtree_names(child_id, pcg)
        if not any(k in names for k in _SIDE_DETAIL_KEYWORDS):
            continue
        xs = [x for x in _subtree_x_positions(child_id, pcg) if abs(x) >= 0.04]
        if len(xs) < 2:
            continue
        all_positive = all(x > 0 for x in xs)
        all_negative = all(x < 0 for x in xs)
        if all_positive or all_negative:
            side = "+X" if all_positive else "-X"
            return (
                f"one-sided bilateral side details: root child {child_id!r} "
                f"contains side-mounted parts only on {side}. Put those parts "
                "inside a symmetry(axis:\"x\") side group, and keep only "
                "centerline parts outside symmetry."
            )
    return _vehicle_wheel_issue(pcg)


def _vehicle_wheel_issue(pcg: PCG) -> str | None:
    names = _subtree_names(pcg.root, pcg)
    if any(k in names for k in _TWO_WHEEL_VEHICLE_KEYS):
        return None
    if not any(k in names for k in _FOUR_WHEEL_VEHICLE_KEYS):
        return None

    for nid, node in pcg.nodes.items():
        if not isinstance(node, SymmetryNode) or node.axis != "x":
            continue
        child_names = _subtree_names(node.child, pcg)
        if "wheel" not in child_names and "tire" not in child_names:
            continue
        per_side = _wheel_slot_count(node.child, pcg)
        if per_side != 2:
            total = per_side * 2
            return (
                f"vehicle wheel count issue: symmetry node {nid!r} mirrors "
                f"{per_side} wheel center(s) per side, producing {total} total. "
                "For cars/trucks/buses/vans/jeeps/quads, use exactly two wheel "
                "centers inside the mirrored side group: one front and one rear."
            )
    return None


def _has_x_symmetry(nid: str, pcg: PCG, seen: set[str] | None = None) -> bool:
    if seen is None:
        seen = set()
    if nid in seen:
        return False
    seen.add(nid)
    node = pcg.nodes.get(nid)
    if isinstance(node, SymmetryNode) and node.axis == "x":
        return True
    return any(_has_x_symmetry(ref, pcg, seen) for ref in _node_refs(node))


def _subtree_names(nid: str, pcg: PCG, seen: set[str] | None = None) -> str:
    if seen is None:
        seen = set()
    if nid in seen:
        return ""
    seen.add(nid)
    node = pcg.nodes.get(nid)
    parts = [nid.lower()]
    parts.extend(_subtree_names(ref, pcg, seen) for ref in _node_refs(node))
    return " ".join(parts)


def _subtree_x_positions(nid: str, pcg: PCG, seen: set[str] | None = None) -> list[float]:
    if seen is None:
        seen = set()
    if nid in seen:
        return []
    seen.add(nid)
    node = pcg.nodes.get(nid)
    out: list[float] = []
    if isinstance(node, (PrimitiveNode, ShapeNode, ExtrudeNode, LatheNode, TubeNode, TransformNode)):
        out.append(float(node.position[0]))
    for ref in _node_refs(node):
        out.extend(_subtree_x_positions(ref, pcg, seen))
    return out


def _node_refs(node: object) -> list[str]:
    if isinstance(node, (TransformNode, SymmetryNode, RepeatNode, RadialRepeatNode)):
        return [node.child]
    if isinstance(node, JoinNode):
        return list(node.children)
    return []


def _wheel_slot_count(nid: str, pcg: PCG, seen: set[str] | None = None) -> int:
    if seen is None:
        seen = set()
    if nid in seen:
        return 0
    seen.add(nid)
    node = pcg.nodes.get(nid)
    name = nid.lower()
    child_refs = _node_refs(node)

    if isinstance(node, RepeatNode):
        child_slots = _wheel_slot_count(node.child, pcg, seen.copy())
        if child_slots:
            return max(1, node.count) * child_slots
        if _subtree_has_wheel_name(node.child, pcg):
            return max(1, node.count)
        return 0
    if isinstance(node, RadialRepeatNode):
        return 0
    if isinstance(node, TransformNode):
        return _wheel_slot_count(node.child, pcg, seen)
    if isinstance(node, SymmetryNode):
        return _wheel_slot_count(node.child, pcg, seen)
    if isinstance(node, JoinNode):
        child_slots = sum(_wheel_slot_count(ref, pcg, seen.copy()) for ref in child_refs)
        if child_slots:
            return child_slots
        if ("wheel" in name or "tire" in name) and child_refs:
            return 1
        return 0
    if isinstance(node, PrimitiveNode):
        if "wheel" in name or "tire" in name:
            return 1
        if node.shape in {"torus", "ring"} and any(k in name for k in ("rim", "hub")):
            return 0
    return 0


def _subtree_has_wheel_name(nid: str, pcg: PCG) -> bool:
    names = _subtree_names(nid, pcg)
    return "wheel" in names or "tire" in names


def _generate_pcg(ref_url: str, seed: int, hint: str = "") -> PCG | None:
    base_user_text = (
        "Look at the REFERENCE image and describe the subject as a PCG. "
        "Return a single ```json fenced block containing one PCG object. "
        "Make it as detailed as possible while staying valid and fully complete. "
        "First get the silhouette and dominant masses right, then add repeated or "
        "symmetric structure, then add secondary details. "
        "Prefer a coherent construction strategy over mixing many competing ideas. "
        "Use geometry for silhouette-critical forms and use textures/materials for "
        "fine surface variation when possible. "
        "Use radial repeats, richer primitive families, lathe/extrude/tube/shape, "
        "instancing-friendly repeats, and procedural textures when they materially "
        "improve the result. For radial structures, define the child with its own "
        "local shape and offset, then use radial_repeat to orbit copies around "
        "the center. Avoid letting fine detail or many tiny nodes replace a clear "
        "primary mass."
    )
    if hint:
        base_user_text += (
            "\n\nPlanning guidance:\n"
            f"{hint}\n\n"
            "Treat the planning guidance as the default structure to follow. "
            "Keep the final PCG consistent with the dominant masses, repeated "
            "structure, and surface strategy described there unless the image "
            "clearly requires a better alternative."
        )

    last_err: str | None = None
    for attempt in range(1, MAX_GEN_ATTEMPTS + 1):
        user_text = base_user_text
        if last_err is not None:
            user_text += (
                f"\n\nPrior attempt failed: {last_err[:300]}. "
                "Return compact valid JSON. Keep the answer fully complete; "
                "simplify only low-priority details so the JSON finishes cleanly."
            )
        messages = [
            {"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": _json_prompt_content(ref_url, user_text)},
        ]
        resp = chat(messages, temperature=0.35, seed=seed, stage=f"generate_a{attempt}")
        data = extract_json_block(resp)
        if data is None:
            last_err = "no JSON block"
            _log(f"gen attempt {attempt}: no JSON")
            if LOG_RAW_LLM_ON_FAILURE:
                preview = resp[:1200].replace("\n", "\\n")
                _log(f"gen attempt {attempt}: raw response preview: {preview}")
            continue
        try:
            pcg = PCG.model_validate(data)
            issue = _quality_issue(pcg) if QUALITY_GUARD_ENABLED else None
            if issue is not None:
                last_err = issue
                _log(f"gen attempt {attempt}: quality issue: {issue[:200]}")
                continue
            return pcg
        except Exception as e:
            last_err = str(e)
            _log(f"gen attempt {attempt}: schema error: {last_err[:200]}")
    return None


def _fill_skeleton(
    ref_url: str, seed: int, skeleton: dict, decomposition: dict | None, hint: str
) -> PCG | None:
    """Call the LLM to fill a pre-built PCG skeleton. Retries on invalid output."""
    skeleton_json = json.dumps(skeleton, separators=(",", ":"))
    base_user_text = (
        "Look at the REFERENCE image and fill in this PCG SKELETON. Replace every "
        '`"__FILL__"` with a concrete value matching the image. Do not change the '
        "topology: keep node ids, children lists, and wrapper ops exactly as given. "
        "You may upgrade a leaf primitive to `lathe`/`extrude`/`tube` when the mass "
        "is clearly swept/profiled. You may prune trailing `secondary_*` nodes if "
        "the image lacks them.\n\n"
        f"SKELETON:\n```json\n{skeleton_json}\n```"
    )
    planning_bits: list[str] = []
    if hint:
        planning_bits.append(f"User guidance: {hint}")
    if decomposition:
        planning_bits.append(
            "Decomposition plan (already reflected in the skeleton topology):\n"
            "```json\n" + json.dumps(decomposition, separators=(",", ":")) + "\n```"
        )
    if planning_bits:
        base_user_text += "\n\n" + "\n\n".join(planning_bits)

    last_err: str | None = None
    for attempt in range(1, MAX_GEN_ATTEMPTS + 1):
        user_text = base_user_text
        if last_err is not None:
            user_text += (
                f"\n\nPrior attempt failed: {last_err[:300]}. "
                'Return compact valid JSON. Every `"__FILL__"` must be replaced. '
                "Do not change topology."
            )
        messages = [
            {"role": "system", "content": FILL_SYSTEM},
            {"role": "user", "content": _json_prompt_content(ref_url, user_text)},
        ]
        resp = chat(
            messages, temperature=0.3, seed=seed,
            max_tokens=FILL_MAX_TOKENS, stage=f"fill_a{attempt}",
        )
        data = extract_json_block(resp)
        if data is None:
            last_err = "no JSON block"
            _log(f"fill attempt {attempt}: no JSON")
            if LOG_RAW_LLM_ON_FAILURE:
                preview = resp[:1200].replace("\n", "\\n")
                _log(f"fill attempt {attempt}: raw response preview: {preview}")
            continue
        if _has_remaining_fill(data):
            last_err = "skeleton still contains __FILL__ placeholders"
            _log(f"fill attempt {attempt}: {last_err}")
            continue
        try:
            pcg = PCG.model_validate(data)
            issue = _quality_issue(pcg) if QUALITY_GUARD_ENABLED else None
            if issue is not None:
                last_err = issue
                _log(f"fill attempt {attempt}: quality issue: {issue[:200]}")
                continue
            return pcg
        except Exception as e:
            last_err = str(e)
            _log(f"fill attempt {attempt}: schema error: {last_err[:200]}")
    return None


def _has_remaining_fill(obj: object) -> bool:
    """Recursively detect any lingering `__FILL__` placeholder in the output."""
    if isinstance(obj, str):
        return obj == "__FILL__"
    if isinstance(obj, list):
        return any(_has_remaining_fill(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_remaining_fill(v) for v in obj.values())
    return False


def _compile_and_validate(pcg: PCG) -> tuple[str, dict | None]:
    source = compile_pcg(pcg)
    try:
        with tempfile.NamedTemporaryFile(suffix=".js", delete=False, mode="w") as tf:
            tf.write(source)
            tmp_path = Path(tf.name)
        report = validate(tmp_path)
        return source, report
    except ValidatorError as e:
        _log(f"validator unavailable: {e}")
        return source, None
    finally:
        try:
            tmp_path.unlink()  # type: ignore[name-defined]
        except Exception:
            pass


def _critic_loop(
    ref_url: str,
    pcg: PCG,
    source: str,
    report: dict | None,
    seed: int,
    host: str,
    num_iters: int,
) -> tuple[PCG, str, dict | None]:
    """Single-call critic loop. Commits each new PCG.

    On any infrastructure failure (render unreachable, new PCG fails
    validator), returns the most recent committed state.
    """
    try:
        with _timed("render_initial"):
            before_urls = render_js_to_data_urls(source, host, grid=True)
    except Exception as e:
        _log(f"render unavailable: {e}")
        return pcg, source, report
    _dump_renders("iter0_initial", before_urls)
    final_urls = before_urls

    for rv_iter in range(1, max(1, num_iters) + 1):
        iter_start = time.perf_counter()
        with _timed(f"iter{rv_iter}_critic"):
            new_pcg = critique_pcg(ref_url, before_urls, pcg, seed=seed)
        with _timed(f"iter{rv_iter}_compile_validate"):
            new_source, new_report = _compile_and_validate(new_pcg)
        if new_report is not None and not new_report.get("passed"):
            _log(f"critic iter {rv_iter}: new PCG failed validator, stopping")
            break
        try:
            with _timed(f"iter{rv_iter}_render"):
                after_urls = render_js_to_data_urls(new_source, host, grid=True)
        except Exception as e:
            _log(f"render unavailable: {e}")
            break
        _dump_renders(f"iter{rv_iter}_after", after_urls)
        pcg, source, report = new_pcg, new_source, new_report
        final_urls = after_urls
        _dump_pcg(f"iter{rv_iter}", pcg)
        _log(f"timing iter{rv_iter}_total: {time.perf_counter() - iter_start:.2f}s")
        before_urls = after_urls

    _dump_renders("final", final_urls)
    _dump_pcg("final", pcg)
    return pcg, source, report


def _dump_final_render(source: str, host: str) -> None:
    """Render the current JS once and persist final PNGs into $PCG_RUN_DIR."""
    try:
        with _timed("render_final"):
            final_urls = render_js_to_data_urls(source, host, grid=True)
    except Exception as e:
        _log(f"render unavailable: {e}")
        return
    _dump_renders("final", final_urls)


def _pick_selected_strategy(selection: dict | None, strategies: list[dict]) -> dict | None:
    if not strategies:
        return None
    if not isinstance(selection, dict):
        return strategies[0]
    selected_id = selection.get("selected_id")
    for strategy in strategies:
        if strategy.get("id") == selected_id:
            return strategy
    return strategies[0]


def run(
    image_url: str,
    stem: str = "model",
    seed: int = 0,
    hint: str = "",
    max_iters: int = DEFAULT_MAX_ITERS,
    use_decomposition: bool = True,
    use_strategies: bool = True,
    use_selection: bool = True,
    use_critic: bool = True,
    render_verify_host: str = DEFAULT_RENDER_VERIFY_HOST,
    candidate_count: int = DEFAULT_CANDIDATES,
) -> dict:
    """End-to-end miner generation. Returns a dict suitable for the service layer."""
    _log(
        f"run stem={stem} seed={seed} iters={max_iters} "
        f"stages=decompose:{use_decomposition},strategies:{use_strategies},"
        f"select:{use_selection},critic:{use_critic} "
        f"candidates={candidate_count}"
    )

    ref_url = _make_ref_url(image_url)

    decomposition: dict | None = None
    strategies: list[dict] = []
    selected_strategy: dict | None = None

    run_start = time.perf_counter()

    if use_decomposition:
        with _timed("decompose"):
            decomposition = _decompose_reference(ref_url, seed, hint)
        if decomposition:
            _log(f"decomposition: {decomposition.get('object_family', 'ok')}")
        else:
            _log("decomposition: failed, continuing without it")

    if use_strategies:
        with _timed("strategies"):
            strategies = _generate_strategies(ref_url, seed, decomposition or {}, candidate_count)
        _log(f"strategies: generated {len(strategies)}")

    if use_selection and strategies:
        with _timed("select"):
            selection = _select_strategy(ref_url, seed, decomposition or {}, strategies)
        selected_strategy = _pick_selected_strategy(selection, strategies)
        if selected_strategy:
            _log(f"selected strategy: {selected_strategy.get('id', 'unknown')}")
    elif strategies:
        selected_strategy = strategies[0]
        _log(f"selected strategy: defaulted to {selected_strategy.get('id', 'first')}")

    planning_hint = _strategy_hint(decomposition, selected_strategy, hint)

    pcg: PCG | None = None
    skeleton = build_skeleton(decomposition) if decomposition else None
    if not skeleton_is_trivial(skeleton):
        _dump_json("skeleton", skeleton)
        _log(f"skeleton: {len(skeleton['nodes'])} nodes, root={skeleton['root']!r}")
        with _timed("fill_skeleton"):
            pcg = _fill_skeleton(ref_url, seed, skeleton, decomposition, hint)
        if pcg is None:
            _log("fill_skeleton: failed after retries, falling back to freeform generate")
    else:
        _log("skeleton: trivial/unavailable, using freeform generate")

    if pcg is None:
        with _timed("generate_pcg"):
            pcg = _generate_pcg(ref_url, seed, planning_hint)
    if pcg is None:
        raise RuntimeError("failed to generate a valid PCG after retries")
    _dump_pcg("iter0_initial", pcg)

    with _timed("compile_validate_initial"):
        source, report = _compile_and_validate(pcg)
    if use_critic and (report is None or report.get("passed")):
        with _timed("critic_loop_total"):
            pcg, source, report = _critic_loop(
                ref_url, pcg, source, report,
                seed=seed, host=render_verify_host, num_iters=max_iters,
            )
    else:
        _dump_final_render(source, render_verify_host)
        _dump_pcg("final", pcg)

    _log(f"timing run_total: {time.perf_counter() - run_start:.2f}s")

    return {
        "stem": stem,
        "pcg": pcg,
        "js_source": source,
        "report": report,
        "decomposition": decomposition,
        "strategies": strategies,
        "selected_strategy": selected_strategy,
    }
