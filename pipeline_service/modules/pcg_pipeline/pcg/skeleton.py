"""Deterministic PCG skeleton builder.

Given a decomposition plan produced by DECOMPOSE_SYSTEM, build a PCG-shaped
dict with `"__FILL__"` sentinels where the next LLM call must supply values.
The skeleton locks TOPOLOGY (node ids, parent-child links, wrapper ops like
repeat/radial_repeat/symmetry) and lets the LLM choose only shapes, sizes,
positions, colors and materials.

Keep the skeleton as a plain dict. It intentionally does NOT pass
`PCG.model_validate` — placeholders would fail schema checks. Validation
happens after the LLM fills it in.
"""

from __future__ import annotations

import re
from typing import Any

FILL = "__FILL__"
MAX_SECONDARY = 4
MAX_MAIN = 8
MAX_REPEATED = 4

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(text: str, fallback: str = "node") -> str:
    text = (text or "").lower()
    text = _SLUG_RE.sub("_", text).strip("_")
    if not text:
        return fallback
    if text[0].isdigit():
        text = f"n_{text}"
    return text[:40]


def _unique(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    i = 2
    while f"{base}_{i}" in used:
        i += 1
    pick = f"{base}_{i}"
    used.add(pick)
    return pick


def _text_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value if isinstance(x, (str, int, float))]
    if isinstance(value, str):
        return [value] if value.strip() else []
    return []


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_as_text(x) for x in value)
    return ""


_REPEAT_GRID_KEYS = (
    "leg", "slat", "rung", "tread", "fence", "baluster", "spindle",
    "post", "picket", "wheel", "roller",
)
_REPEAT_RADIAL_KEYS = ("lobe", "petal", "spoke", "tooth", "segment", "rib", "tentacle", "ray", "numeral", "flute")
_SYMMETRY_KEYS = ("mirror", "bilateral", "left/right", "left and right", "pair of", "two sides")
_SYMMETRY_FAMILIES = ("vehicle", "car", "truck", "bus", "animal", "mammal", "bird", "fish", "face", "person", "human", "robot")

_SHAPE_KEYWORDS: list[tuple[tuple[str, ...], str]] = [
    (("sphere", "ball", "orb", "dome", "bulb", "core", "head"), "sphere"),
    (("cylinder", "column", "leg", "post", "pole", "pipe", "trunk", "stem", "shaft", "tube", "neck", "handle"), "cylinder"),
    (("cone", "funnel", "tip", "peak", "spike", "horn"), "cone"),
    (("torus", "ring", "bezel", "tire", "wheel", "donut"), "torus"),
    (("disc", "disk", "dial", "plate", "pad", "coin"), "circle"),
]


def _guess_shape(text: str) -> str:
    t = text.lower()
    for keys, shape in _SHAPE_KEYWORDS:
        if any(k in t for k in keys):
            return shape
    return "cuboid"


def _shape_dimension_fields(shape: str) -> dict[str, Any]:
    if shape == "cuboid":
        return {"size": FILL}
    if shape == "sphere":
        return {"radius": FILL}
    if shape in ("cylinder", "cone"):
        return {"radius": FILL, "height": FILL}
    if shape in ("torus", "torus_knot"):
        return {"radius": FILL, "tube": FILL}
    if shape in ("circle", "ring"):
        return {"radius": FILL}
    if shape in ("plane",):
        return {"size": FILL}
    if shape in ("tetrahedron", "octahedron", "dodecahedron", "icosahedron"):
        return {"radius": FILL}
    return {"size": FILL}


def _wants_texture(decomposition: dict) -> bool:
    surface = _as_text(decomposition.get("surface_strategy")).lower()
    if not surface:
        return False
    return any(k in surface for k in ("texture", "speckle", "stripe", "checker", "noise", "pattern", "grain"))


def _classify_repeat(text: str, object_family: str) -> tuple[str, dict[str, Any]]:
    """Return (op, extra_fields_for_wrapper) for a repeated_structure entry."""
    t = text.lower()
    family = object_family.lower()
    if any(k in t for k in _SYMMETRY_KEYS) or any(f in family for f in _SYMMETRY_FAMILIES):
        if any(k in t for k in _REPEAT_RADIAL_KEYS):
            return "radial_repeat", {
                "count": FILL, "radius": FILL, "axis": FILL,
                "start_angle": 0.0, "end_angle": 6.283185307179586,
                "align_to_tangent": True,
            }
        if any(k in t for k in _REPEAT_GRID_KEYS):
            return "repeat", {
                "count": FILL, "grid": FILL, "spacing": FILL, "use_instances": False,
            }
        return "symmetry", {"axis": "x"}
    if any(k in t for k in _REPEAT_RADIAL_KEYS):
        return "radial_repeat", {
            "count": FILL, "radius": FILL, "axis": FILL,
            "start_angle": 0.0, "end_angle": 6.283185307179586,
            "align_to_tangent": True,
        }
    if any(k in t for k in _REPEAT_GRID_KEYS):
        return "repeat", {
            "count": FILL, "grid": FILL, "spacing": FILL, "use_instances": False,
        }
    return "repeat", {
        "count": FILL, "grid": FILL, "spacing": FILL, "use_instances": False,
    }


def _placeholder_primitive(label: str, want_texture: bool) -> dict[str, Any]:
    shape = _guess_shape(label)
    node: dict[str, Any] = {
        "op": "primitive",
        "shape": shape,
        **_shape_dimension_fields(shape),
        "position": FILL,
        "material": {
            "kind": "standard",
            "color": FILL,
            "roughness": FILL,
            "metalness": FILL,
        },
    }
    if want_texture:
        node["material"]["map"] = "surface"
    return node


def build_skeleton(decomposition: dict | None) -> dict | None:
    """Build a skeleton PCG dict from a decomposition plan.

    Returns None when the decomposition is too weak to anchor a topology —
    caller should fall back to freeform generation.
    """
    if not isinstance(decomposition, dict):
        return None

    main_masses = _text_list(decomposition.get("main_masses"))[:MAX_MAIN]
    repeated = _text_list(decomposition.get("repeated_structure"))[:MAX_REPEATED]
    secondary = _text_list(decomposition.get("secondary_details"))[:MAX_SECONDARY]
    family = _as_text(decomposition.get("object_family"))

    if not main_masses and not repeated:
        return None

    want_texture = _wants_texture(decomposition)
    used_ids: set[str] = set()
    nodes: dict[str, Any] = {}
    root_children: list[str] = []

    root_id = _unique("assembly", used_ids)

    for mass in main_masses:
        mass_id = _unique(_slugify(mass, "mass"), used_ids)
        nodes[mass_id] = _placeholder_primitive(mass, want_texture)
        root_children.append(mass_id)

    for entry in repeated:
        op, fields = _classify_repeat(entry, family)
        wrapper_id = _unique(_slugify(entry + "_group", "repeated"), used_ids)
        child_id = _unique(_slugify(entry + "_unit", "unit"), used_ids)
        nodes[child_id] = _placeholder_primitive(entry, want_texture)
        nodes[wrapper_id] = {"op": op, "child": child_id, **fields}
        root_children.append(wrapper_id)

    for detail in secondary:
        detail_id = _unique(_slugify("secondary_" + detail, "secondary"), used_ids)
        nodes[detail_id] = _placeholder_primitive(detail, want_texture)
        root_children.append(detail_id)

    if not root_children:
        return None

    nodes[root_id] = {"op": "join", "children": root_children}

    skeleton: dict[str, Any] = {
        "version": "1.0",
        "root": root_id,
        "nodes": nodes,
    }
    if want_texture:
        skeleton["textures"] = {
            "surface": {
                "kind": FILL,
                "size": 64,
                "colors": [FILL, FILL],
                "scale": FILL,
                "strength": FILL,
            }
        }

    return skeleton


def skeleton_is_trivial(skeleton: dict | None) -> bool:
    if not skeleton:
        return True
    nodes = skeleton.get("nodes") or {}
    return len(nodes) < 2
