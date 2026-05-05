"""Pydantic schema for a richer Procedural Compact Graph.

A PCG is a DAG of named nodes plus optional reusable procedural textures.
Every node has an `op` discriminator and op-specific fields. The graph is
rooted at `root` and evaluated by a topological walk starting there.
Dangling references and cycles are rejected at validation time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, model_validator

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
Axis = Literal["x", "y", "z"]

ALLOWED_SHAPES = {
    "cuboid",
    "cylinder",
    "sphere",
    "cone",
    "torus",
    "plane",
    "circle",
    "ring",
    "torus_knot",
    "tetrahedron",
    "octahedron",
    "dodecahedron",
    "icosahedron",
}
TEXTURE_KINDS = {"checker", "stripes", "radial_bands", "speckle", "noise_mask"}
TEXTURE_SIZES = {16, 32, 64, 128, 256}


class Material(BaseModel):
    kind: Literal["standard", "physical", "basic"] = "standard"
    color: str = "#cccccc"
    emissive: str = "#000000"
    roughness: float = 0.7
    metalness: float = 0.0
    clearcoat: float = 0.0
    transmission: float = 0.0
    opacity: float = 1.0
    transparent: bool = False
    side: Literal["front", "back", "double"] = "front"
    wireframe: bool = False
    vertex_colors: bool = False
    map: str | None = None


class TextureSpec(BaseModel):
    kind: Literal["checker", "stripes", "radial_bands", "speckle", "noise_mask"]
    size: int = 128
    colors: list[str] = Field(default_factory=lambda: ["#ffffff", "#000000"])
    scale: float = 8.0
    strength: float = 0.5
    color_space: Literal["srgb", "linear", "none"] = "srgb"
    wrapping: Literal["repeat", "clamp", "mirror"] = "repeat"
    min_filter: Literal["linear", "nearest"] = "linear"
    mag_filter: Literal["linear", "nearest"] = "linear"

    @model_validator(mode="after")
    def _validate_texture(self) -> "TextureSpec":
        if self.size not in TEXTURE_SIZES:
            raise ValueError(f"texture size must be one of {sorted(TEXTURE_SIZES)}")
        if not self.colors:
            raise ValueError("texture colors must not be empty")
        if len(self.colors) > 4:
            raise ValueError("texture colors must have at most 4 entries")
        if self.scale <= 0:
            raise ValueError("texture scale must be > 0")
        if not (0.0 <= self.strength <= 1.0):
            raise ValueError("texture strength must be within [0, 1]")
        return self


class PrimitiveNode(BaseModel):
    op: Literal["primitive"]
    shape: Literal[
        "cuboid", "cylinder", "sphere", "cone", "torus", "plane",
        "circle", "ring", "torus_knot", "tetrahedron", "octahedron",
        "dodecahedron", "icosahedron",
    ]
    size: Vec3 | None = None
    radius: float | None = None
    height: float | None = None
    tube: float | None = None
    radial_segments: int = 32
    tubular_segments: int = 64
    p: int = 2
    q: int = 3
    inner_radius: float | None = None
    outer_radius: float | None = None
    detail: int = 0
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)
    material: Material = Field(default_factory=Material)


class TransformNode(BaseModel):
    op: Literal["transform"]
    child: str
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)


class JoinNode(BaseModel):
    op: Literal["join"]
    children: list[str]


class RepeatNode(BaseModel):
    op: Literal["repeat"]
    child: str
    count: int
    grid: tuple[int, int, int] = (1, 1, 1)
    spacing: Vec3 = (0.0, 0.0, 0.0)
    use_instances: bool = False

    @model_validator(mode="after")
    def _validate_repeat(self) -> "RepeatNode":
        if self.count < 1:
            raise ValueError("repeat count must be >= 1")
        if any(v < 1 for v in self.grid):
            raise ValueError("repeat grid dimensions must be >= 1")
        if self.grid[0] * self.grid[1] * self.grid[2] < self.count:
            raise ValueError("repeat grid capacity must be >= count")
        return self


class RadialRepeatNode(BaseModel):
    op: Literal["radial_repeat"]
    child: str
    count: int
    radius: float
    axis: Axis = "y"
    start_angle: float = 0.0
    end_angle: float = 6.283185307179586
    align_to_tangent: bool = True

    @model_validator(mode="after")
    def _validate_radial_repeat(self) -> "RadialRepeatNode":
        if self.count < 1:
            raise ValueError("radial_repeat count must be >= 1")
        if self.radius < 0:
            raise ValueError("radial_repeat radius must be >= 0")
        return self


class SymmetryNode(BaseModel):
    op: Literal["symmetry"]
    child: str
    axis: Axis


class ShapeNode(BaseModel):
    op: Literal["shape"]
    outline: list[Vec2]
    material: Material = Field(default_factory=Material)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    @model_validator(mode="after")
    def _validate_outline(self) -> "ShapeNode":
        _validate_points("shape outline", self.outline, min_points=3)
        return self


class ExtrudeNode(BaseModel):
    op: Literal["extrude"]
    outline: list[Vec2]
    depth: float
    material: Material = Field(default_factory=Material)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    @model_validator(mode="after")
    def _validate_outline(self) -> "ExtrudeNode":
        _validate_points("extrude outline", self.outline, min_points=3)
        if self.depth <= 0:
            raise ValueError("extrude depth must be > 0")
        return self


class LatheNode(BaseModel):
    op: Literal["lathe"]
    profile: list[Vec2]
    segments: int = 16
    phi_start: float = 0.0
    phi_length: float = 6.283185307179586
    material: Material = Field(default_factory=Material)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    @model_validator(mode="after")
    def _validate_profile(self) -> "LatheNode":
        _validate_points("lathe profile", self.profile, min_points=2)
        if self.segments < 3:
            raise ValueError("lathe segments must be >= 3")
        if self.phi_length <= 0:
            raise ValueError("lathe phi_length must be > 0")
        return self


class TubeNode(BaseModel):
    op: Literal["tube"]
    path: list[Vec3]
    radius: float
    tubular_segments: int = 32
    radial_segments: int = 8
    closed: bool = False
    material: Material = Field(default_factory=Material)
    position: Vec3 = (0.0, 0.0, 0.0)
    rotation: Vec3 = (0.0, 0.0, 0.0)
    scale: Vec3 = (1.0, 1.0, 1.0)

    @model_validator(mode="after")
    def _validate_path(self) -> "TubeNode":
        _validate_points("tube path", self.path, min_points=2)
        if self.radius <= 0:
            raise ValueError("tube radius must be > 0")
        if self.tubular_segments < 3:
            raise ValueError("tube tubular_segments must be >= 3")
        if self.radial_segments < 3:
            raise ValueError("tube radial_segments must be >= 3")
        return self


class BooleanNode(BaseModel):
    op: Literal["boolean"]
    mode: Literal["union", "subtract", "intersect"]
    a: str
    b: str


Node = Annotated[
    Union[
        PrimitiveNode,
        TransformNode,
        JoinNode,
        RepeatNode,
        RadialRepeatNode,
        SymmetryNode,
        ShapeNode,
        ExtrudeNode,
        LatheNode,
        TubeNode,
        BooleanNode,
    ],
    Field(discriminator="op"),
]


class PCG(BaseModel):
    version: str = "1.0"
    root: str
    nodes: dict[str, Node]
    textures: dict[str, TextureSpec] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_refs_cycles_and_textures(self) -> "PCG":
        if self.root not in self.nodes:
            raise ValueError(f"root node {self.root!r} not in nodes")

        for nid, node in self.nodes.items():
            for ref in _refs_of(node):
                if ref not in self.nodes:
                    raise ValueError(f"node {nid!r} references unknown node {ref!r}")
            material = _material_of(node)
            if material and material.map and material.map not in self.textures:
                raise ValueError(
                    f"node {nid!r} references unknown texture {material.map!r}"
                )
            if isinstance(node, RepeatNode) and node.use_instances:
                child = self.nodes.get(node.child)
                if child is not None and not _is_instancing_safe(child):
                    raise ValueError(
                        f"repeat node {nid!r} cannot use_instances with child "
                        f"type {type(child).__name__}"
                    )

        white, gray, black = 0, 1, 2
        color: dict[str, int] = {k: white for k in self.nodes}

        def visit(nid: str) -> None:
            if color[nid] == gray:
                raise ValueError(f"cycle detected through node {nid!r}")
            if color[nid] == black:
                return
            color[nid] = gray
            for ref in _refs_of(self.nodes[nid]):
                visit(ref)
            color[nid] = black

        visit(self.root)
        return self


def _validate_points(label: str, points: list[tuple], min_points: int) -> None:
    if len(points) < min_points:
        raise ValueError(f"{label} must have at least {min_points} points")
    if len(points) > 64:
        raise ValueError(f"{label} must have at most 64 points")


def _material_of(node: Node) -> Material | None:
    if isinstance(node, (PrimitiveNode, ShapeNode, ExtrudeNode, LatheNode, TubeNode)):
        return node.material
    return None


def _is_instancing_safe(node: Node) -> bool:
    return isinstance(node, (PrimitiveNode, ShapeNode, ExtrudeNode, LatheNode, TubeNode))


def _refs_of(node: Node) -> list[str]:
    if isinstance(node, (TransformNode, RepeatNode, RadialRepeatNode, SymmetryNode)):
        return [node.child]
    if isinstance(node, JoinNode):
        return list(node.children)
    if isinstance(node, BooleanNode):
        return [node.a, node.b]
    return []


def load_pcg(path: str | Path) -> PCG:
    return PCG.model_validate(json.loads(Path(path).read_text()))
