"""Compile a richer PCG into a competition-legal Three.js JS module."""

from __future__ import annotations

import sys

from modules.pcg_pipeline.pcg.schema import (
    PCG,
    BooleanNode,
    ExtrudeNode,
    JoinNode,
    LatheNode,
    Material,
    PrimitiveNode,
    RadialRepeatNode,
    RepeatNode,
    ShapeNode,
    SymmetryNode,
    TextureSpec,
    TransformNode,
    TubeNode,
    load_pcg,
)


def compile_pcg(pcg: PCG) -> str:
    order = _topo_order(pcg)
    vert_estimate, draw_estimate = _estimate_counts(pcg, order)
    lines: list[str] = [
        f"// @vertices {vert_estimate}",
        f"// @drawCalls {draw_estimate}",
        "// @maxDepth 32",
        "",
        "export default function generate(THREE) {",
        "  const __pcgTextureCache = new Map();",
    ]
    for tex_id, spec in pcg.textures.items():
        lines.append(_compile_texture(tex_id, spec))

    for nid in order:
        lines.append(_compile_node(pcg, nid, pcg.nodes[nid]))

    root_var = f"n_{_js_id(pcg.root)}"
    lines.extend([
        f"  const root = {root_var};",
        "  fitToUnitCube(THREE, root);",
        "  return root;",
        "}",
        "",
        _HELPERS,
        "",
        _FIT_TO_UNIT_CUBE,
    ])
    return "\n".join(lines)


def compile_pcg_full(pcg: PCG) -> str:
    return compile_pcg(pcg)


def _topo_order(pcg: PCG) -> list[str]:
    order: list[str] = []
    seen: set[str] = set()

    def visit(nid: str) -> None:
        if nid in seen:
            return
        node = pcg.nodes[nid]
        for ref in _refs(node):
            visit(ref)
        seen.add(nid)
        order.append(nid)

    visit(pcg.root)
    return order


def _refs(node) -> list[str]:
    if isinstance(node, (TransformNode, RepeatNode, RadialRepeatNode, SymmetryNode)):
        return [node.child]
    if isinstance(node, JoinNode):
        return list(node.children)
    if isinstance(node, BooleanNode):
        return [node.a, node.b]
    return []


def _js_id(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s)


def _vec(v) -> str:
    return f"{float(v[0])}, {float(v[1])}, {float(v[2])}"


def _vec2(v) -> str:
    return f"new THREE.Vector2({float(v[0])}, {float(v[1])})"


def _hex_color(color: str) -> str:
    c = color.lstrip("#").strip()
    if len(c) != 6:
        c = "cccccc"
    try:
        int(c, 16)
    except ValueError:
        c = "cccccc"
    return f"0x{c.lower()}"


def _material_ctor(kind: str) -> str:
    return {
        "standard": "THREE.MeshStandardMaterial",
        "physical": "THREE.MeshPhysicalMaterial",
        "basic": "THREE.MeshBasicMaterial",
    }[kind]


def _material_js(m: Material) -> str:
    parts = [
        f"color: {_hex_color(m.color)}",
        f"roughness: {m.roughness}",
        f"metalness: {m.metalness}",
        f"opacity: {m.opacity}",
        f"transparent: {str(m.transparent).lower()}",
        f"side: {_side_js(m.side)}",
        f"wireframe: {str(m.wireframe).lower()}",
        f"vertexColors: {str(m.vertex_colors).lower()}",
    ]
    if m.kind in {"standard", "physical"}:
        parts.append(f"emissive: {_hex_color(m.emissive)}")
    if m.kind == "physical":
        parts.append(f"clearcoat: {m.clearcoat}")
        parts.append(f"transmission: {m.transmission}")
    if m.map:
        parts.append(f"map: __pcgTextureCache.get('{_js_id(m.map)}')")
    return f"new {_material_ctor(m.kind)}({{{', '.join(parts)}}})"


def _side_js(side: str) -> str:
    return {
        "front": "THREE.FrontSide",
        "back": "THREE.BackSide",
        "double": "THREE.DoubleSide",
    }[side]


def _wrap_js(wrapping: str) -> str:
    return {
        "repeat": "THREE.RepeatWrapping",
        "clamp": "THREE.ClampToEdgeWrapping",
        "mirror": "THREE.MirroredRepeatWrapping",
    }[wrapping]


def _filter_js(name: str) -> str:
    return {
        "linear": "THREE.LinearFilter",
        "nearest": "THREE.NearestFilter",
    }[name]


def _color_space_js(name: str) -> str:
    return {
        "srgb": "THREE.SRGBColorSpace",
        "linear": "THREE.LinearSRGBColorSpace",
        "none": "THREE.NoColorSpace",
    }[name]


def _compile_texture(tex_id: str, spec: TextureSpec) -> str:
    var = f"t_{_js_id(tex_id)}"
    color_list = ", ".join(_hex_color(c) for c in spec.colors)
    return "\n".join([
        f"  const {var} = buildPCGTexture(THREE, '{spec.kind}', {{",
        f"    size: {spec.size},",
        f"    colors: [{color_list}],",
        f"    scale: {spec.scale},",
        f"    strength: {spec.strength},",
        f"    colorSpace: {_color_space_js(spec.color_space)},",
        f"    wrapS: {_wrap_js(spec.wrapping)},",
        f"    wrapT: {_wrap_js(spec.wrapping)},",
        f"    minFilter: {_filter_js(spec.min_filter)},",
        f"    magFilter: {_filter_js(spec.mag_filter)},",
        "  });",
        f"  __pcgTextureCache.set('{_js_id(tex_id)}', {var});",
    ])


def _primitive_geom(n: PrimitiveNode) -> str:
    s = n.shape
    if s == "cuboid":
        x, y, z = n.size or (1.0, 1.0, 1.0)
        return f"new THREE.BoxGeometry({x}, {y}, {z})"
    if s == "cylinder":
        r = n.radius if n.radius is not None else 0.5
        h = n.height if n.height is not None else 1.0
        return f"new THREE.CylinderGeometry({r}, {r}, {h}, {n.radial_segments})"
    if s == "cone":
        r = n.radius if n.radius is not None else 0.5
        h = n.height if n.height is not None else 1.0
        return f"new THREE.ConeGeometry({r}, {h}, {n.radial_segments})"
    if s == "sphere":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.SphereGeometry({r}, 32, 24)"
    if s == "torus":
        r = n.radius if n.radius is not None else 0.5
        t = n.tube if n.tube is not None else 0.1
        return f"new THREE.TorusGeometry({r}, {t}, 16, 48)"
    if s == "plane":
        x, _, z = n.size or (1.0, 0.0, 1.0)
        return f"new THREE.PlaneGeometry({x}, {z})"
    if s == "circle":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.CircleGeometry({r}, {n.radial_segments})"
    if s == "ring":
        ir = n.inner_radius if n.inner_radius is not None else 0.2
        orr = n.outer_radius if n.outer_radius is not None else 0.5
        return f"new THREE.RingGeometry({ir}, {orr}, {n.radial_segments})"
    if s == "torus_knot":
        r = n.radius if n.radius is not None else 0.4
        t = n.tube if n.tube is not None else 0.1
        return (
            f"new THREE.TorusKnotGeometry({r}, {t}, {n.tubular_segments}, "
            f"{n.radial_segments}, {n.p}, {n.q})"
        )
    if s == "tetrahedron":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.TetrahedronGeometry({r}, {n.detail})"
    if s == "octahedron":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.OctahedronGeometry({r}, {n.detail})"
    if s == "dodecahedron":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.DodecahedronGeometry({r}, {n.detail})"
    if s == "icosahedron":
        r = n.radius if n.radius is not None else 0.5
        return f"new THREE.IcosahedronGeometry({r}, {n.detail})"
    raise ValueError(f"unknown shape {s!r}")


def _shape_points_js(points) -> str:
    return ", ".join(_vec2(p) for p in points)


def _apply_trs(var: str, position, rotation, scale) -> list[str]:
    out = []
    if tuple(position) != (0.0, 0.0, 0.0):
        out.append(f"  {var}.position.set({_vec(position)});")
    if tuple(rotation) != (0.0, 0.0, 0.0):
        out.append(f"  {var}.rotation.set({_vec(rotation)});")
    if tuple(scale) != (1.0, 1.0, 1.0):
        out.append(f"  {var}.scale.set({_vec(scale)});")
    return out


def _compile_mesh_node(var: str, geom_js: str, material: Material, position, rotation, scale) -> str:
    body = [f"  const {var} = new THREE.Mesh({geom_js}, {_material_js(material)});"]
    body += _apply_trs(var, position, rotation, scale)
    return "\n".join(body)


def _compile_instanced_repeat(var: str, child: str, node: RepeatNode) -> str:
    nx, ny, nz = node.grid
    sx, sy, sz = node.spacing
    return "\n".join([
        f"  const {var} = new THREE.InstancedMesh({child}.geometry, {child}.material, {node.count});",
        "  {",
        "    const _mat = new THREE.Matrix4();",
        "    const _base = new THREE.Matrix4();",
        "    const _pos = new THREE.Vector3();",
        "    const _quat = new THREE.Quaternion();",
        "    const _scale = new THREE.Vector3(1, 1, 1);",
        f"    const _nx={nx}, _ny={ny}, _nz={nz};",
        f"    const _sx={sx}, _sy={sy}, _sz={sz};",
        f"    const _ox=(_nx-1)*_sx/2, _oy=(_ny-1)*_sy/2, _oz=(_nz-1)*_sz/2;",
        f"    {child}.updateMatrix();",
        f"    _base.copy({child}.matrix);",
        "    let _k = 0;",
        "    for (let _ix=0; _ix<_nx; _ix++)",
        "     for (let _iy=0; _iy<_ny; _iy++)",
        "      for (let _iz=0; _iz<_nz; _iz++) {",
        f"        if (_k >= {node.count}) break;",
        "        _pos.set(_ix*_sx - _ox, _iy*_sy - _oy, _iz*_sz - _oz);",
        "        _mat.compose(_pos, _quat, _scale);",
        "        _mat.multiply(_base);",
        f"        {var}.setMatrixAt(_k, _mat);",
        "        _k++;",
        "      }",
        f"    {var}.instanceMatrix.needsUpdate = true;",
        "  }",
    ])


def _compile_radial_repeat(var: str, child: str, node: RadialRepeatNode) -> str:
    axis_vec = {
        "x": "new THREE.Vector3(1, 0, 0)",
        "y": "new THREE.Vector3(0, 1, 0)",
        "z": "new THREE.Vector3(0, 0, 1)",
    }[node.axis]
    orbit_offset = {
        "x": f"new THREE.Vector3(0, {node.radius}, 0)",
        "y": f"new THREE.Vector3({node.radius}, 0, 0)",
        "z": f"new THREE.Vector3({node.radius}, 0, 0)",
    }[node.axis]
    rot_expr = {
        "x": "        _inst.rotation.x += _ang;",
        "y": "        _inst.rotation.y += _ang;",
        "z": "        _inst.rotation.z += _ang;",
    }[node.axis]
    return "\n".join([
        f"  const {var} = new THREE.Group();",
        "  {",
        f"    const _count = {node.count};",
        f"    const _start = {node.start_angle};",
        f"    const _end = {node.end_angle};",
        "    const _span = _count > 1 ? (_end - _start) / _count : 0;",
        f"    const _axis = {axis_vec};",
        f"    const _orbit = {orbit_offset};",
        "    for (let _i = 0; _i < _count; _i++) {",
        "      const _ang = _start + _span * _i;",
        f"      const _inst = {child}.clone(true);",
        "      const _pos = _inst.position.clone();",
        "      _pos.add(_orbit);",
        "      _pos.applyAxisAngle(_axis, _ang);",
        "      _inst.position.copy(_pos);",
        f"{rot_expr if node.align_to_tangent else ''}",
        f"      {var}.add(_inst);",
        "    }",
        "  }",
    ])


def _compile_node(pcg: PCG, nid: str, node) -> str:
    var = f"n_{_js_id(nid)}"

    if isinstance(node, PrimitiveNode):
        return _compile_mesh_node(
            var, _primitive_geom(node), node.material,
            node.position, node.rotation, node.scale
        )

    if isinstance(node, ShapeNode):
        pts = _shape_points_js(node.outline)
        geom_js = f"new THREE.ShapeGeometry(makePCGShape(THREE, [{pts}]))"
        return _compile_mesh_node(var, geom_js, node.material, node.position, node.rotation, node.scale)

    if isinstance(node, ExtrudeNode):
        pts = _shape_points_js(node.outline)
        geom_js = (
            f"new THREE.ExtrudeGeometry(makePCGShape(THREE, [{pts}]), "
            f"{{ depth: {node.depth}, bevelEnabled: false }})"
        )
        return _compile_mesh_node(var, geom_js, node.material, node.position, node.rotation, node.scale)

    if isinstance(node, LatheNode):
        pts = _shape_points_js(node.profile)
        geom_js = (
            f"new THREE.LatheGeometry([{pts}], {node.segments}, "
            f"{node.phi_start}, {node.phi_length})"
        )
        return _compile_mesh_node(var, geom_js, node.material, node.position, node.rotation, node.scale)

    if isinstance(node, TubeNode):
        path = ", ".join(f"new THREE.Vector3({_vec(p)})" for p in node.path)
        geom_js = (
            f"new THREE.TubeGeometry(new THREE.CatmullRomCurve3([{path}], {str(node.closed).lower()}), "
            f"{node.tubular_segments}, {node.radius}, {node.radial_segments}, "
            f"{str(node.closed).lower()})"
        )
        return _compile_mesh_node(var, geom_js, node.material, node.position, node.rotation, node.scale)

    if isinstance(node, TransformNode):
        child = f"n_{_js_id(node.child)}"
        body = [
            f"  const {var} = new THREE.Group();",
            f"  {var}.add({child}.clone(true));",
        ]
        body += _apply_trs(var, node.position, node.rotation, node.scale)
        return "\n".join(body)

    if isinstance(node, JoinNode):
        body = [f"  const {var} = new THREE.Group();"]
        for c in node.children:
            body.append(f"  {var}.add(n_{_js_id(c)}.clone(true));")
        return "\n".join(body)

    if isinstance(node, RepeatNode):
        child = f"n_{_js_id(node.child)}"
        if node.use_instances and isinstance(pcg.nodes[node.child], (PrimitiveNode, ShapeNode, ExtrudeNode, LatheNode, TubeNode)):
            return _compile_instanced_repeat(var, child, node)
        nx, ny, nz = node.grid
        sx, sy, sz = node.spacing
        return "\n".join([
            f"  const {var} = new THREE.Group();",
            "  {",
            "    let _k = 0;",
            f"    const _nx={nx}, _ny={ny}, _nz={nz};",
            f"    const _sx={sx}, _sy={sy}, _sz={sz};",
            "    const _ox=(_nx-1)*_sx/2, _oy=(_ny-1)*_sy/2, _oz=(_nz-1)*_sz/2;",
            "    for (let _ix=0; _ix<_nx; _ix++)",
            "     for (let _iy=0; _iy<_ny; _iy++)",
            "      for (let _iz=0; _iz<_nz; _iz++) {",
            f"        if (_k >= {node.count}) break;",
            f"        const _inst = {child}.clone(true);",
            "        _inst.position.x += _ix*_sx - _ox;",
            "        _inst.position.y += _iy*_sy - _oy;",
            "        _inst.position.z += _iz*_sz - _oz;",
            f"        {var}.add(_inst); _k++;",
            "      }",
            "  }",
        ])

    if isinstance(node, RadialRepeatNode):
        return _compile_radial_repeat(var, f"n_{_js_id(node.child)}", node)

    if isinstance(node, SymmetryNode):
        child = f"n_{_js_id(node.child)}"
        mirror = {"x": "(-1, 1, 1)", "y": "(1, -1, 1)", "z": "(1, 1, -1)"}[node.axis]
        return "\n".join([
            f"  const {var} = new THREE.Group();",
            "  {",
            f"    const _a = {child}.clone(true);",
            f"    const _b = {child}.clone(true);",
            f"    _b.scale.multiply(new THREE.Vector3{mirror});",
            f"    {var}.add(_a);",
            f"    {var}.add(_b);",
            "  }",
        ])

    if isinstance(node, BooleanNode):
        raise NotImplementedError(
            "BooleanNode is not supported — the 404-subnet validator "
            "disallows CSG libraries. Rewrite the graph using JOIN / "
            "REPEAT / SYMMETRY over primitives."
        )

    raise ValueError(f"unknown node type: {type(node).__name__}")


_PRIM_VERTS = {
    "cuboid": 24,
    "cylinder": 130,
    "cone": 65,
    "sphere": 768,
    "torus": 768,
    "plane": 4,
    "circle": 34,
    "ring": 64,
    "torus_knot": 1024,
    "tetrahedron": 12,
    "octahedron": 24,
    "dodecahedron": 108,
    "icosahedron": 60,
}


def _estimate_counts(pcg: PCG, order: list[str]) -> tuple[int, int]:
    per_node_v: dict[str, int] = {}
    per_node_d: dict[str, int] = {}
    for nid in order:
        node = pcg.nodes[nid]
        if isinstance(node, PrimitiveNode):
            per_node_v[nid] = _PRIM_VERTS.get(node.shape, 64)
            per_node_d[nid] = 1
        elif isinstance(node, ShapeNode):
            per_node_v[nid] = max(3, len(node.outline)) * 2
            per_node_d[nid] = 1
        elif isinstance(node, ExtrudeNode):
            per_node_v[nid] = max(6, len(node.outline) * 6)
            per_node_d[nid] = 1
        elif isinstance(node, LatheNode):
            per_node_v[nid] = max(12, len(node.profile) * node.segments)
            per_node_d[nid] = 1
        elif isinstance(node, TubeNode):
            per_node_v[nid] = max(24, len(node.path) * node.tubular_segments)
            per_node_d[nid] = 1
        elif isinstance(node, TransformNode):
            per_node_v[nid] = per_node_v.get(node.child, 0)
            per_node_d[nid] = per_node_d.get(node.child, 0)
        elif isinstance(node, JoinNode):
            per_node_v[nid] = sum(per_node_v.get(c, 0) for c in node.children)
            per_node_d[nid] = sum(per_node_d.get(c, 0) for c in node.children)
        elif isinstance(node, RepeatNode):
            child_v = per_node_v.get(node.child, 0)
            child_d = per_node_d.get(node.child, 0)
            if node.use_instances:
                per_node_v[nid] = child_v
                per_node_d[nid] = 1
            else:
                per_node_v[nid] = child_v * max(1, node.count)
                per_node_d[nid] = child_d * max(1, node.count)
        elif isinstance(node, RadialRepeatNode):
            per_node_v[nid] = per_node_v.get(node.child, 0) * max(1, node.count)
            per_node_d[nid] = per_node_d.get(node.child, 0) * max(1, node.count)
        elif isinstance(node, SymmetryNode):
            per_node_v[nid] = per_node_v.get(node.child, 0) * 2
            per_node_d[nid] = per_node_d.get(node.child, 0) * 2
        else:
            per_node_v[nid] = 0
            per_node_d[nid] = 0
    return per_node_v.get(pcg.root, 0), per_node_d.get(pcg.root, 0)


_HELPERS = """\
function makePCGShape(THREE, points) {
  const shape = new THREE.Shape();
  const first = points[0];
  shape.moveTo(first.x, first.y);
  for (let i = 1; i < points.length; i++) {
    shape.lineTo(points[i].x, points[i].y);
  }
  shape.lineTo(first.x, first.y);
  return shape;
}

function buildPCGTexture(THREE, kind, spec) {
  const size = spec.size;
  const data = new Uint8Array(size * size * 4);
  const colors = spec.colors.map((c) => {
    return [
      (c >> 16) & 255,
      (c >> 8) & 255,
      c & 255,
    ];
  });

  function sample(x, y) {
    const u = x / size;
    const v = y / size;
    if (kind === 'checker') {
      return (((Math.floor(u * spec.scale) + Math.floor(v * spec.scale)) & 1) === 0) ? colors[0] : colors[Math.min(1, colors.length - 1)];
    }
    if (kind === 'stripes') {
      return ((Math.floor(u * spec.scale) & 1) === 0) ? colors[0] : colors[Math.min(1, colors.length - 1)];
    }
    if (kind === 'radial_bands') {
      const dx = u - 0.5;
      const dy = v - 0.5;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const idx = Math.floor(dist * spec.scale * 2) % colors.length;
      return colors[idx];
    }
    let h = (x * 374761393 + y * 668265263) | 0;
    h = ((h ^ (h >>> 13)) * 1274126177) | 0;
    h = (h ^ (h >>> 16)) >>> 0;
    if (kind === 'noise_mask') {
      const value = h & 255;
      return [value, value, value];
    }
    const threshold = Math.floor(255 * (1 - spec.strength));
    return ((h & 255) > threshold) ? colors[Math.min(1, colors.length - 1)] : colors[0];
  }

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const rgb = sample(x, y);
      data[idx] = rgb[0];
      data[idx + 1] = rgb[1];
      data[idx + 2] = rgb[2];
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, size, size, THREE.RGBAFormat);
  tex.wrapS = spec.wrapS;
  tex.wrapT = spec.wrapT;
  tex.minFilter = spec.minFilter;
  tex.magFilter = spec.magFilter;
  tex.colorSpace = spec.colorSpace;
  tex.needsUpdate = true;
  return tex;
}
"""


_FIT_TO_UNIT_CUBE = """\
function fitToUnitCube(THREE, root) {
  const box = new THREE.Box3().setFromObject(root);
  const size = new THREE.Vector3();
  const center = new THREE.Vector3();
  const rootPos = root.position.clone();
  const localCenter = new THREE.Vector3();
  box.getSize(size);
  box.getCenter(center);
  localCenter.copy(center).sub(rootPos);

  const maxDim = Math.max(size.x, size.y, size.z);
  const target = 0.95;
  const scale = maxDim > 0 ? target / maxDim : 1;

  root.scale.setScalar(scale);
  root.position.set(
    -localCenter.x * scale,
    -localCenter.y * scale,
    -localCenter.z * scale,
  );
}
"""


def _main() -> None:
    if len(sys.argv) != 2:
        print("usage: python -m baseminer.pcg.interpreter <pcg.json>", file=sys.stderr)
        sys.exit(2)
    pcg = load_pcg(sys.argv[1])
    print(compile_pcg(pcg))


if __name__ == "__main__":
    _main()
