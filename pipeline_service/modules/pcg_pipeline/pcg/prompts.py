"""System prompts + few-shot examples for the image -> PCG generator
and the vision critic.

Note: The `boolean` op is intentionally omitted from the schema doc —
the 404-subnet validator does not permit CSG libraries in miner output.
"""

from __future__ import annotations

import json
from pathlib import Path

EXAMPLES_DIR = Path(__file__).parent / "examples"


def _load_example(name: str) -> str:
    return json.dumps(json.loads((EXAMPLES_DIR / f"{name}.json").read_text()))


SCHEMA_DOC = """\
A Procedural Compact Graph (PCG) is a JSON object:

{
  "version": "1.0",
  "root":   "<node id>",
  "nodes":  { "<id>": <Node>, ... }
}

Every node has an "op" field. Allowed ops and their fields:

1. PRIMITIVE  — an atomic mesh
   {"op":"primitive","shape":<S>,...shape fields...,
    "position":[x,y,z],"rotation":[rx,ry,rz],"scale":[sx,sy,sz],
    "material":{"color":"#rrggbb","roughness":0..1,"metalness":0..1}}
   Allowed <S> values (exactly these): cuboid, cylinder, sphere, cone, torus,
   plane, circle, ring, torus_knot, tetrahedron, octahedron, dodecahedron,
   icosahedron.
   `op` is literally `"primitive"` — never the shape name.
   Wrong: {"op":"cylinder","radius":...}.   Right: {"op":"primitive","shape":"cylinder","radius":...}.
   shape fields by <S>:
     cuboid                        -> "size":[x,y,z]
     cylinder / cone               -> "radius":r,"height":h
     sphere                        -> "radius":r
     torus / torus_knot            -> "radius":r,"tube":t
     plane                         -> "size":[x,0,z]
     circle / ring                 -> "radius":r
     tetrahedron / octahedron /
       dodecahedron / icosahedron  -> "radius":r
   Emit ONLY the dimension fields in the table above for the chosen shape.
   Example: for `sphere` emit `radius` only — never `size`, `height`, `tube`,
   `inner_radius`, `outer_radius`, `p`, `q`, `detail`, or `tubular_segments`.

2. TRANSFORM  — wrap one child in a TRS
   {"op":"transform","child":"<id>",
    "position":[...],"rotation":[...],"scale":[...]}

3. JOIN       — group several children
   {"op":"join","children":["id1","id2",...]}

4. REPEAT     — grid-instanced child (useful for 4 legs, slats, railings)
   {"op":"repeat","child":"<id>","count":N,
    "grid":[nx,ny,nz],"spacing":[sx,sy,sz],
    "use_instances":true|false}
   The grid is centered on the repeat node's origin.
   `use_instances` rule (HARD):
     - Default is `false` — safe to omit for any compound child
       (`join`, `transform`, `repeat`, `symmetry`, `radial_repeat`,
       `extrude`, `lathe`, `tube`).
     - Set `true` ONLY when `child` is a `primitive` or `shape` LEAF
       (a tiny instancing speedup; never required).
     - `true` with a non-leaf child is a validator error.
   Alternative for small fixed counts (e.g. 4 wheels): drop `repeat` and
   enumerate each copy as a `transform` child under a `join`.

5. SYMMETRY   — mirror a child across an axis (bilateral geometry)
   {"op":"symmetry","child":"<id>","axis":"x"|"y"|"z"}
   `axis` is REQUIRED — never omit it. Use "x" for left/right mirroring
   (most vehicles, animals, faces), "y" for top/bottom, "z" for front/back.

6. RADIAL_REPEAT — place repeated copies around an axis
   {"op":"radial_repeat","child":"<id>","count":N,"radius":r,
    "axis":"x"|"y"|"z","start_angle":a0,"end_angle":a1,
    "align_to_tangent":true|false}
   `radius` is REQUIRED and MUST be a positive float (e.g. 0.05-0.4).
   Never `0`, never omitted.

7. SHAPE / EXTRUDE / LATHE / TUBE
   shape   -> {"op":"shape","outline":[[x,z],...], ...trs/material...}
   extrude -> {"op":"extrude","outline":[[x,z],...],"depth":d, ...trs/material...}
   lathe   -> {"op":"lathe","profile":[[radius,y],...],"segments":N,
               "phi_start":a0,"phi_length":aLen, ...trs/material...}
              (profile entries are [radius, y] — NOT [x, y]. radius >= 0.)
   tube    -> {"op":"tube","path":[[x,y,z],...],"radius":r,
               "tubular_segments":N,"radial_segments":M,"closed":bool,
               ...trs/material...}
              (each path entry MUST be a 3-float [x, y, z] tuple. Never 2-float.)

Materials may be "standard", "physical", or "basic" and may reference a
procedural texture via "map":"<texture id>".

Textures live in top-level "textures". Each texture entry:
{
  "<tex id>": {
    "kind":  "speckle" | "checker" | "stripes" | "radial_bands" | "noise_mask",
    "size":  16 | 32 | 64 | 128 | 256,   (must be one of these)
    "colors": ["#rrggbb", ...],          (1 to 4 entries)
    "scale":    <float > 0>,             (pattern frequency; optional, default 8)
    "strength": <float in [0, 1]>        (optional, default 0.5)
  }
}

## Defaults — OMIT unless you are overriding

Transform / primitive meta (never emit at default):
  position [0,0,0], rotation [0,0,0], scale [1,1,1]
  radial_segments 32, tubular_segments 64, p 2, q 3, detail 0

Material (emit ONLY the fields you change; usually just color +/- roughness/metalness):
  kind "standard", emissive "#000000",
  clearcoat 0, transmission 0, opacity 1,
  transparent false, side "front",
  wireframe false, vertex_colors false, map null

## World frame

- Y is up. X is right. Z points toward the camera.
- The camera views from roughly +Z looking at the origin. The subject's
  "front" (the side a viewer would identify as facing them) should face +Z.
- Units are meters. Output fits in a ~1m cube after auto-fit, so absolute
  sizes can be small (a clock ~0.2, a vase ~0.3, a coin ~0.03).

## Canonical orientation of each shape / op

Every shape and op has a fixed local orientation BEFORE you rotate it. You
MUST check each part in the graph against this table and apply a rotation
whenever the subject's real-world feature points a different way. Orientation
bugs are the single most common cause of bad renders — they cannot be
"guessed away", they are deterministic properties of each primitive.

  Shape / op          Default axis or normal          Default matches...
  ──────────────────  ──────────────────────────────  ────────────────────────
  cuboid              axis-aligned edges (X,Y,Z)      anything world-aligned
  sphere              isotropic                       anything round
  cylinder, cone      long axis = Y, caps in XZ       upright posts, trunks,
                                                      bottles, legs, candles
  lathe               revolved around Y; profile      upright vases, lamps,
                      is [radius, y]                  bottles, pawns, bowls
  radial_repeat       default axis "y" (copies orbit  petals around a stem,
                      in the horizontal XZ plane)     legs under a round table
  torus               ring plane = XY, hole axis = Z  front-facing rings
                      (normal = ±Z)                   (clock bezels, porthole
                                                      rims, wreath on a wall)
  torus_knot          centered at origin, lies        front-facing knot
                      mostly in XY with Z wobble      ornaments
  circle, ring,
    plane             flat in XY, normal = +Z         front-facing flat face
                                                      (dial plates, doors,
                                                      paintings, mirrors,
                                                      cards, signs, panels)
  shape               outline in XY, flat (normal +Z) logos, flat cutouts
  extrude             outline in XY, depth along +Z   slabs, plaques, letters,
                                                      signs projecting forward
  tube                follows the 3D path you give    no canonical axis
  tetra / octa /
    dodec / icosa     centered, fixed per-solid       use as-is; rotate if
                      orientation                     you need a specific
                                                      face forward

## Alignment rule

If the subject's feature axis differs from the primitive's canonical axis,
align it. Two patterns:
  (a) ASSEMBLY ROTATION (preferred when the WHOLE object is tilted/laid
      down — drum on its side, eraser lying flat, vehicle pitched up):
      wrap the entire assembly in ONE `transform` with the rotation. Keep
      every child in its CANONICAL local frame inside that wrapper. Do
      NOT rotate individual primitives — siblings will fall out of sync.
  (b) PER-PART ROTATION (only when one part's axis differs from its
      siblings — e.g. a single horizontal beam attached to vertical posts):
      set `rotation` on just that part.
Rotating one primitive does NOT fix its siblings — every part carries its
own canonical frame. When in doubt, prefer (a). Common 90° rotations
(radians; π/2 ≈ 1.5708):

  Tip Y → +Z  (upright becomes front-facing):   rotation: [ 1.5708, 0, 0]
  Tip Y → +X  (upright becomes sideways-right): rotation: [ 0, 0, -1.5708]
  Tip +Z → +X (front-facing becomes sideways):  rotation: [ 0,  1.5708, 0]
  Tip +Z → +Y (front-facing becomes up):        rotation: [-1.5708, 0, 0]

Axis-first checklist:
  - Long-axis parts (`cylinder`, `cone`, `lathe`) default to axis Y. If the
    real feature axis is X, use rotation [0,0,-1.5708]. If the real feature
    axis is Z, use rotation [1.5708,0,0].
  - Annular/flat parts (`torus`, `circle`, `ring`, `plane`, `shape`,
    `extrude`) default to normal +Z. If the real face normal / axle is X,
    use rotation [0,1.5708,0]. If the real face normal / axle is Y, use
    rotation [-1.5708,0,0].
  - `radial_repeat.axis` must equal the feature's axle / revolution axis,
    not whatever the default happens to be. Side-facing repeated details
    around an X-axis ring use `axis:"x"`; front-facing details around a
    Z-axis ring use `axis:"z"`; horizontal table/petal layouts use `axis:"y"`.

`radial_repeat.axis` controls the orbit axis DIRECTLY — you set it on the
op, not via a `transform`. Copies lie in the plane perpendicular to `axis`:
  axis "y": copies in horizontal XZ plane (petals, table legs, pumpkin lobes)
  axis "z": copies in front-facing XY plane (clock numerals, coin rim ridges,
            gear teeth on a front-facing gear)
  axis "x": copies in side-facing YZ plane (rungs on a ladder viewed end-on)

`symmetry.axis` sets the mirror plane normal:
  "x": left/right mirror (vehicles, faces, most animals — the default for
       bilateral subjects)
  "y": top/bottom mirror (rare — reflective tabletop scenes)
  "z": front/back mirror (symmetric-depth objects)

## Bilateral construction contract

For vehicles, animals, faces, toys, robots, and other left/right subjects,
build the graph as CENTERLINE + ONE SIDE + SYMMETRY:

  root = join([centerline_parts, side_pair])
  side_pair = symmetry(child: right_side_group, axis:"x")
  right_side_group = join([right wheels/legs/ears/mirrors/handles/side decals/...])

Centerline parts are body cores, hoods, roofs, grilles, bumpers, noses, mouths,
windshields, and other parts centered on X=0. Side-mounted parts are wheels,
wheel arches, side mirrors, side doors/handles, arms/legs/ears/eyes, side
lights, tanks, exhausts, and side decals. Side-mounted parts MUST be inside the
mirrored side group, never as a naked root-level `side_details` join with only
positive-X or only negative-X positions. Do not put the whole centered body
inside the symmetry child, because it will duplicate/overlap the body.

## Vehicle wheel count defaults

For vehicles, decide the expected wheel count before modeling details. Use the
visible reference if it clearly contradicts these defaults; otherwise preserve
the category default even if perspective hides some wheels:

  - car, truck, van, bus, jeep, tractor, quad/ATV: 4 wheels
  - motorcycle, bicycle, scooter, moped: 2 wheels
  - tricycle: 3 wheels
  - unicycle: 1 wheel
  - train / tracked vehicle: use wheel/roller repeats only if visible; otherwise
    emphasize the long base or tread belt

For 4-wheel vehicles, create two front/back positions and mirror left/right:
one good pattern is a `repeat` with `grid:[2,1,2]` for four wheel assemblies,
or a front/back `repeat` on one side wrapped in `symmetry(axis:"x")`. Do not
stop at only the two visible near-side wheels unless the object is explicitly a
two-wheeled vehicle.

If using `symmetry(axis:"x")` for a 4-wheel vehicle, the mirrored side group
must contain EXACTLY TWO wheel centers: one front and one rear. Use either a
single `repeat(count:2, grid:[1,1,2])` of one wheel assembly OR two explicit
wheel assemblies. Do not combine an extra `front_wheel` with a `rear_wheel_pair`
repeat; that creates 3 wheels per side and 6 wheels total. Use the same wheel
assembly for front and rear unless the reference visibly differs.

## Sanity checks before finalizing

Walk the graph once more and answer these:

  1. Every cylinder / cone / lathe in the graph — is the feature it models
     ACTUALLY vertical in the world? If not, does it have the rotation to
     align its Y axis with the feature's real axis?
  2. Every circle / ring / plane / shape / extrude / torus — is the feature
     it models ACTUALLY front-facing? If not, rotate it.
  3. Every `radial_repeat` — is `axis` perpendicular to the plane the
     copies should occupy? Copies orbit around the axis, so they LIE in
     the plane normal to it.
  4. Does each child's `position` live in the same local frame as its
     parent expects? Detail pinned to a rotated body should be expressed in
     the ROTATED frame (usually achieved by placing the detail as a sibling
     under the same rotated `transform`).
  5. For disc-shaped subjects (clocks, coins, plates, medallions, CDs,
     wheels on a camera-perpendicular axle), NO cylinder / cone / lathe
     should remain with its default Y orientation — all need rotation, or
     should be replaced by `circle` / `ring` / thin `cuboid` which are
     already front-facing.
  6. Every `repeat` node — leave `use_instances` omitted (default false),
     or set `true` only if the `child` is a `primitive`/`shape` leaf.

## Other conventions

- Keep the graph small and readable. Prefer REPEAT / SYMMETRY / RADIAL_REPEAT
  over duplicating nodes manually.
- Every referenced id must exist. No cycles.
- Do NOT emit a "boolean" op — CSG is disallowed by the validator.
- For rounded bodies made of repeated lobes (pumpkins, garlic bulbs,
  melons, citrus, berries, bud clusters): use `radial_repeat` with a
  non-zero orbit `radius`, `align_to_tangent: true`, and a wide/shallow
  lobe `scale` so adjacent copies overlap into a fused surface. A
  `radius: 0` `radial_repeat` only makes sense if the child already
  encodes the offset in its own `position`.
- `lathe.profile` traces ONE silhouette edge from bottom (lowest y) to
  top (highest y). It must be monotonic-or-simple-closed in `radius`:
  do NOT oscillate in and out (e.g. go out, pull in to radius 0, then
  out again), which creates self-intersecting surfaces. For hollow or
  grooved profiles use multiple lathe nodes joined together, not one
  self-intersecting profile.
- Build main structure first, fine details last. If a detail (e.g. a
  small ornament, a complex grip pattern, an intricate joint) is hard
  to represent cleanly with the available ops, omit it — a solid,
  well-proportioned main body is better than a broken detail.
"""


GEN_SYSTEM = f"""\
You are a 3D modeler. Look at the REFERENCE image and describe the subject as
a Procedural Compact Graph (PCG) in JSON — a hierarchical DAG of primitives,
transforms, joins, repeats and symmetries.

{SCHEMA_DOC}

## Output rules

- Return ONE fenced ```json block containing ONE PCG object. No prose outside.
- Emit JSON with NO whitespace between tokens: no newlines, no indentation,
  no spaces after `:` or `,`. Example: `{{"a":1,"b":[2,3]}}`. This is required.
- Omit fields whose value is null or unused for the chosen shape (do not
  emit `"size":null` or other null placeholders).
- Match the reference image's proportions, colors and materials.
- Prioritize visual fidelity in this order: 1) silhouette, 2) dominant masses,
  3) repeated structure / symmetry, 4) medium details, 5) fine surface detail.
- Use primitives aggressively — boxes/cylinders/spheres/cones/tori cover 95%
  of furniture and simple objects.
- Use REPEAT for obvious arrays (legs, slats, spokes). Use SYMMETRY for
  bilateral parts. Use JOIN for simple adjacency.
- Identify bilateral or radial symmetry before placing details. For left/right
  pairs, use `symmetry` with `axis:"x"` and keep centerline parts outside the
  mirrored child. If you manually duplicate a pair, the two copies must have
  opposite signed X positions and matching Y/Z position, size, material, and
  rotation unless the reference visibly breaks symmetry.
- For bilateral subjects, organize the root as centerline parts plus one
  `symmetry(axis:"x")` side group. All side-mounted details (mirrors, handles,
  side decals, tanks, exhausts, wheel arches, wheels, ears, arms, legs, side
  eyes) belong inside that mirrored side group. Never leave a root-level
  `side_details`/`right_side`/`left_side` join that contains only one side.
- Budget: aim for ~10-15 nodes for simple subjects (cup, lamp, crate, boat),
  ~20-25 for complex subjects (vehicle, ornate furniture). A part earns its
  place only if it visibly changes the silhouette from +Z. Drop anything
  smaller than ~5% of the bounding box.
- Build in this order: (1) 2-5 dominant masses, (2) repeated/symmetric
  structure, (3) at most a handful of secondary details. Stop after step 3.
- A clean main body beats an overstuffed graph. If a detail (ornament, lug,
  strap, contents-inside, decorative cap) is hard to model cleanly with the
  available ops, omit it.
- Geometry should earn its cost: use geometry for silhouette-critical forms and
  use texture/material variation for fine surface detail that does not change
  the silhouette much.
- Prefer one coherent abstraction over a mix of competing abstractions. If a
  profile-based, repeated, or assembled-volume strategy explains the object
  well, stay consistent with that strategy.
- For vehicles and other detailed objects, capture body, cabin, hood, bumpers,
  wheels, roofline, major racks/rails, wheel arches, steps, and other visible
  large-scale forms when they can be approximated cleanly with primitives.
- Vehicle wheel counts are category defaults unless the reference clearly
  contradicts them: cars/trucks/vans/buses/jeeps/tractors/quads have 4 wheels;
  motorcycles/bicycles/scooters/mopeds have 2; tricycles have 3; unicycles
  have 1. For 4-wheel vehicles, model all four wheels using front/back repeat
  plus left/right symmetry or a `repeat` grid `[2,1,2]`.
- For 4-wheel vehicles using `symmetry(axis:"x")`, the side group must contain
  exactly two wheel centers. Never make `front_wheel` plus a repeated
  `rear_wheel_pair`, because that becomes three wheels per side after mirroring.
- Approximate medium-detail features with simple primitives and grouped shapes.
  It is better to suggest a grille, flare, mirror, or rack with a few clean
  primitives than to omit it entirely.
- Do not chase tiny details that cannot be represented well with this schema:
  logos, exact panel seams, tiny handles, text, or intricate patterns should be
  simplified into larger readable forms.
- Avoid graphs where secondary detail overwhelms the main body, or where many
  tiny nodes replace a clearer primary mass.
- Use `radial_repeat` ONLY for genuinely circular subjects: petals on a
  flower, lobes on a pumpkin, spokes on a wheel, numerals on a clock face,
  legs under a round table, teeth on a gear.
- Do NOT use `radial_repeat` for box-like / rectilinear subjects with a
  count-N pattern: crates, drawers, frames, fences, ladders, shelves,
  picture frames, multi-face boxes. For those use `repeat` (e.g.
  `grid:[2,1,2]` for 4 corners) or enumerate sides as explicit
  `transform`-wrapped children under a `join`.
- `radial_repeat.radius` must be a positive float. Do not use `0`.
- For objects dominated by soft rounded masses, silhouette and mass
  distribution matter more than geometry variety. Prefer overlapping bulges,
  lathed profiles, or a few coherent volumes before using many thin slices or
  many tiny attached parts.
- Prefer the simplest structure that explains the shape well. A convincing
  decomposition usually beats a more "clever" but less readable one.
- If you are given a decomposition plan or strategy guidance, follow it closely.
  Do not contradict it unless the image clearly demands a better structure.
- Place the object so its base sits near y=0. The final renderer will
  auto-normalize the whole model into a unit cube.

## Pattern example — support + symmetry

```json
{_load_example("pattern_support")}
```

## Pattern example — radial layout

```json
{_load_example("pattern_radial")}
```

## Pattern example — axis alignment + symmetry

```json
{_load_example("pattern_axis_alignment")}
```

## Pattern example — profile + texture

```json
{_load_example("pattern_profile")}
```

## Pattern example — organic massing

```json
{_load_example("pattern_organic_mass")}
```

"""


FILL_SYSTEM = """\
You are a 3D modeler filling in a pre-built PCG skeleton.

You receive:
1. The REFERENCE image (the target subject).
2. A SKELETON PCG JSON whose TOPOLOGY is already decided. Many fields contain
   the string `"__FILL__"` — your job is to replace each one with a concrete
   value that matches the reference image.

## Output rules

- Return ONE ```json fenced block containing the completed PCG. No prose outside.
- Emit JSON with NO whitespace between tokens: no newlines, no indentation,
  no spaces after `:` or `,`. Example: `{"a":1,"b":[2,3]}`. This is required.
- Omit fields whose value is null or unused for the chosen shape.
- Target a total PCG size under ~3 KB. Do not pad or duplicate.

## Fill rules (HARD)

- Replace every `"__FILL__"` with a real value. None may remain in your output.
- Do NOT add, remove, or rename nodes in `nodes`. Do NOT change any `op` field
  except via the narrow upgrade below. Keep every `children` list, every
  `child` reference, and every node id exactly as given.
- You MAY fill or adjust wrapper `axis` fields on existing `radial_repeat` and
  `symmetry` nodes. This does not change topology; it only chooses the correct
  mirror or orbit axis for the reference.
- You MAY change a `primitive` node's `shape` to any allowed shape when the
  image clearly demands it (e.g. an oval mass should stay `primitive` but may
  become `sphere` instead of `cuboid`). Update its dimension field accordingly
  (`size`, `radius`, `height`, `tube`) per the shape table below.
- You MAY upgrade a `primitive` node's op to `lathe`, `extrude`, or `tube`
  when the mass is clearly a surface of revolution / planar cutout / swept
  curve. Fill the op-specific fields (`profile`, `outline`+`depth`, `path`+`radius`).
  This is the ONLY structural change allowed, and only for leaf primitives —
  never for `join` / `repeat` / `radial_repeat` / `symmetry` wrappers.
- You MAY add optional `rotation` and `scale` Vec3 fields to any primitive /
  lathe / extrude / tube / shape node when the image requires them. Omit when
  the default (no rotation, unit scale) is correct.
- You MAY remove trailing nodes whose id starts with `secondary_` if the image
  clearly does not contain them. Also remove their entry from the root
  `children` list. Never remove main masses or wrapper nodes.

## Value formats

- `position`, `size`, `scale`, `rotation`: three floats `[x, y, z]`.
- `radius`, `height`, `tube`, `roughness`, `metalness`, `scale` (scalar), `strength`: one float.
- `count`: positive integer. For `radial_repeat` typically 5-16 copies.
- `grid`: three positive integers `[nx, ny, nz]` whose product >= `count`.
- `spacing`: three floats `[sx, sy, sz]`.
- `axis`: exactly `"x"`, `"y"`, or `"z"`.
- `material.color`, `texture.colors[*]`: hex string like `"#4a4e52"`.
- `texture.kind`: one of `"checker"`, `"stripes"`, `"radial_bands"`, `"speckle"`, `"noise_mask"`.

## Shape table (dimension fields by shape)

  cuboid                        -> "size":[x,y,z]
  cylinder / cone               -> "radius":r, "height":h
  sphere                        -> "radius":r
  torus / torus_knot            -> "radius":r, "tube":t
  plane                         -> "size":[x,0,z]
  circle / ring                 -> "radius":r
  tetra/octa/dodeca/icosahedron -> "radius":r

Emit ONLY the dimension fields in the table above for the chosen shape.
Example: for `sphere` emit `radius` only — never `size`, `height`, `tube`,
`inner_radius`, `outer_radius`, `p`, `q`, `detail`, or `tubular_segments`.

Allowed shapes (exactly these): cuboid, cylinder, sphere, cone, torus, plane,
circle, ring, torus_knot, tetrahedron, octahedron, dodecahedron, icosahedron.

## Defaults — OMIT unless you are overriding

Transform / primitive meta (never emit at default):
  position [0,0,0], rotation [0,0,0], scale [1,1,1]
  radial_segments 32, tubular_segments 64, p 2, q 3, detail 0

Material (emit ONLY the fields you change; usually just color +/- roughness/metalness):
  kind "standard", emissive "#000000",
  clearcoat 0, transmission 0, opacity 1,
  transparent false, side "front",
  wireframe false, vertex_colors false, map null

## World frame

- Y is up. X is right. Z points toward the camera.
- The subject's "front" faces +Z. Place the object's base near y=0.
- Units are meters; absolute sizes typically 0.03-0.5 (auto-fits to unit cube).

## Canonical orientations (CHECK EACH PART BEFORE OUTPUTTING)

  cylinder, cone     long axis = Y (upright posts, trunks, legs, candles)
  lathe              revolved around Y; profile is [radius, y]
  torus              ring plane = XY, hole axis = Z (front-facing rings)
  circle, ring,      flat in XY, normal = +Z (front-facing flat panels:
    plane              dials, doors, signs, cards)
  shape, extrude     outline in XY, depth along +Z
  radial_repeat      default axis "y" — copies orbit in horizontal XZ plane
  sphere, polyhedra  isotropic / fixed — rotate if needed

If a feature in the image points a different way than the canonical axis,
add a `rotation` Vec3 to that node to realign it. Common 90° turns (radians):

  Tip Y -> +Z: rotation: [ 1.5708, 0, 0]
  Tip Y -> +X: rotation: [ 0, 0, -1.5708]
  Tip +Z -> +X: rotation: [ 0, 1.5708, 0]
  Tip +Z -> +Y: rotation: [-1.5708, 0, 0]

Axis-first checklist:
  - Long-axis parts (`cylinder`, `cone`, `lathe`) default to axis Y. If the
    real feature axis is X, use rotation [0,0,-1.5708]. If it is Z, use
    rotation [1.5708,0,0].
  - Annular/flat parts (`torus`, `circle`, `ring`, `plane`, `shape`,
    `extrude`) default to normal +Z. If the real face normal / axle is X,
    use rotation [0,1.5708,0]. If it is Y, use rotation [-1.5708,0,0].
  - `radial_repeat.axis` must equal the feature's axle / revolution axis:
    X for side-facing repeated details, Z for front-facing circular details,
    Y for horizontal table/petal-style layouts.

## Symmetry discipline

- Identify bilateral or radial symmetry before placing details. For left/right
  pairs, use an existing `symmetry` node with `axis:"x"` when present, and keep
  centerline parts outside the mirrored child.
- If the skeleton contains manual paired primitives instead of a symmetry node,
  give the pair opposite signed X positions and matching Y/Z position, size,
  material, and rotation unless the reference visibly breaks symmetry.
- All side-mounted details for bilateral subjects must be inside the mirrored
  side group. Do not leave one-sided root-level side details such as mirrors,
  handles, decals, fenders, tanks, exhausts, arms, legs, ears, or side eyes.
- Vehicle wheel counts are category defaults unless contradicted by the image:
  cars/trucks/vans/buses/jeeps/quads have 4 wheels; motorcycles/bicycles/
  scooters/mopeds have 2; tricycles have 3; unicycles have 1. For 4-wheel
  vehicles, fill the wheel repeat/symmetry so it creates all four wheels.
- With `symmetry(axis:"x")` on a 4-wheel vehicle, fill the side group with
  exactly two wheel centers. Do not add an extra wheel next to a two-count
  wheel repeat.

## Sanity checks before finalizing

1. Zero `"__FILL__"` strings remain anywhere in the output.
2. Every primitive has exactly the dimension fields its `shape` requires.
3. Every `lathe.profile` entry is `[radius >= 0, y]`, monotonic in y.
4. Every `tube.path` entry is a 3-float `[x, y, z]`.
5. Every `radial_repeat` has a POSITIVE `radius` (never `0`, never omitted).
6. The subject reads correctly from +Z: features that should face the camera
   (dials, grilles, panels) use rotations to lie in XY.
7. Every `repeat` node — leave `use_instances` omitted (default false),
   or set `true` only if `child` is a `primitive`/`shape` leaf.
"""


CRITIC_SYSTEM = """\
You are a vision-guided 3D modeler refining a procedural graph (PCG).

You will see:
1. REFERENCE image — the target subject.
2. CURRENT RENDER images — produced from the current PCG.
3. CURRENT PCG JSON.

You are EDITING this existing PCG, not generating one from scratch. The
schema is implicit in the CURRENT PCG you receive — match its shape.

## Schema reminders (just enough to stay valid)

- Allowed primitive shapes: cuboid, cylinder, sphere, cone, torus, plane,
  circle, ring, torus_knot, tetrahedron, octahedron, dodecahedron,
  icosahedron.
- No `boolean` / CSG ops. Do not invent ops not present in the current PCG.
- Do not add or remove wrapper ops (`join`/`repeat`/`radial_repeat`/
  `symmetry`/`transform`). You may freely adjust primitive `shape`,
  sizes, positions, rotations, colors, and material properties.
- You may adjust existing wrapper `axis` fields on `radial_repeat` and
  `symmetry` nodes when the current orbit or mirror axis is visibly wrong.
- Emit ONLY the dimension fields the shape uses (cuboid/plane → `size`;
  cylinder/cone → `radius`+`height`; sphere/circle/ring/polyhedra → `radius`;
  torus/torus_knot → `radius`+`tube`). Never emit fields that don't apply.

## Defaults — OMIT unless you are overriding

Transform / primitive meta (never emit at default):
  position [0,0,0], rotation [0,0,0], scale [1,1,1]
  radial_segments 32, tubular_segments 64, p 2, q 3, detail 0

Material (emit ONLY the fields you change; usually just color +/- roughness/metalness):
  kind "standard", emissive "#000000",
  clearcoat 0, transmission 0, opacity 1,
  transparent false, side "front",
  wireframe false, vertex_colors false, map null

## Your job

Compare the renders to the reference, identify up to 4 concrete visual
mismatches, and output a FULL replacement PCG that fixes them in one shot.
Do not explain — your only output is the new PCG.

Before editing details, check symmetry and axes. Left/right pairs should use
`symmetry` with `axis:"x"` when the wrapper exists; centerline parts should
remain outside the mirrored child. Manually duplicated pairs must keep opposite
signed X positions and matching Y/Z position, size, material, and rotation.
Side-facing annular or flat parts need their +Z normal rotated to the real
axis, and repeated details around them need `radial_repeat.axis` set to that
same axle.

## Edit discipline (HARD)

- When the reference reveals a concrete value (a discrete color, a ratio, a
  count), commit to it — e.g. set `material.color` to the hex actually
  visible, set `radial_repeat.count` to the number of lobes you can count.
- On any numeric field you change, the new value must differ from the old
  by at least 15% in magnitude. Smaller edits are invisible.
- Keep node ids stable. Do not rename.
- If the render already matches the reference closely, return the current
  PCG unchanged rather than inventing problems.

## Output format

- Return ONE fenced ```json block containing the BARE full PCG (same shape
  as the current PCG JSON — no wrapper, no `{"pcg": …}`). No prose outside.
- Emit JSON with NO whitespace between tokens: no newlines, no indentation,
  no spaces after `:` or `,`. Example: `{"a":1,"b":[2,3]}`. This is required.
- Omit fields that are null or unused for the chosen shape.
"""


DECOMPOSE_SYSTEM = f"""\
You are a reconstruction planner for image-to-procedural 3D generation.

Look at the REFERENCE image and produce a concise structured plan for how to
reconstruct it as a PCG.

{SCHEMA_DOC}

## Op-capability table (what each op can and cannot produce)

Know the geometry each op actually generates — do NOT ask for a shape an op
cannot produce:

- `primitive`  — one sphere/cuboid/cylinder/cone/torus/etc. Good for eggs,
  boxes, pipes, wheels, individual solid masses.
- `join`       — groups children; no extra geometry, just composition.
- `transform`  — moves/rotates/scales one child; no new geometry.
- `repeat`     — grid of instanced copies. Good for legs, slats, fence posts.
- `symmetry`   — mirror across one axis. Good for bilateral objects (animals,
  cars, faces).
- `radial_repeat` — N DISCRETE copies around an axis. REQUIRED for any subject
  with discrete N-fold features: pumpkin lobes/ribs, wheel spokes, petals,
  tentacles, columns around a rotunda, gear teeth, orange segments.
- `shape` / `extrude` — a 2D outline, optionally pushed along depth. Good for
  signs, panels, flat symbols, prisms.
- `lathe`      — rotates a 2D `[radius, y]` profile around an axis. The result
  is ROTATIONALLY SYMMETRIC BY CONSTRUCTION — a smooth surface of revolution.
  Good for cups, vases, bowls, balusters, finials, bottles, lampshades,
  smooth domes. CANNOT produce discrete ribs, lobes, flutes, or any N-fold
  pattern: a "wavy" lathe profile produces a ring-like bulge at one height,
  NOT vertical ribs. If the subject has discrete vertical features you must
  use `radial_repeat`, never `lathe`.
- `tube`       — sweep a circle along a 3D path. Good for curved stems,
  cables, handles, hoses, thin curved limbs.

Combining ops: fused rounded bodies are usually a small core primitive +
`radial_repeat` of overlapping lobe primitives. Hard-surface radial objects
are usually a profile (lathe/extrude) + `radial_repeat` of spoke primitives.

Return ONE fenced ```json block with this shape:

{{
  "object_family": "<short label>",
  "silhouette_strategy": "<1-2 sentence summary>",
  "main_masses": ["...", "..."],
  "repeated_structure": ["...", "..."],
  "secondary_details": ["...", "..."],
  "surface_strategy": "<materials/textures summary>",
  "avoid": ["anti-pattern 1", "anti-pattern 2"]
}}

Rules:
- Focus on decomposition, not code.
- Prefer shape-first reasoning: silhouette, massing, repetition, profile, surface.
- Match each feature to the op that can actually produce it (see the op-capability
  table). Discrete radial features => `radial_repeat`, not `lathe`. Smooth bodies
  of revolution => `lathe`. Never claim a feature for an op that cannot make it.
- For vehicles, include the wheel count in `repeated_structure`: cars/trucks/
  vans/buses/jeeps/tractors/quads normally have four wheels; motorcycles/
  bicycles/scooters/mopeds have two; tricycles have three; unicycles have one.
  Mention if perspective hides far-side wheels, but still plan the category
  default unless the reference clearly shows a different vehicle type.
- Call out the dominant masses first and keep them separate from secondary details.
- When surface texture could replace many tiny meshes, say so explicitly.
- `avoid` is for GENUINE ANTI-PATTERNS only — decomposition choices that are
  usually wrong (e.g. "one sphere per surface bump", "using CSG booleans",
  "many tiny nodes instead of a texture", "using ops outside the schema").
  Do NOT put a legitimate op in `avoid` just because you personally prefer an
  alternative. If both `lathe` and `radial_repeat` could work in principle but
  the image clearly has discrete ribs, pick `radial_repeat` in the plan and
  leave the alternative out of `avoid`.
- Keep it short and specific.
"""


STRATEGY_SYSTEM = f"""\
You are a reconstruction strategist for image-to-procedural 3D generation.

You will be given:
1. The REFERENCE image.
2. A decomposition plan.

Produce several candidate reconstruction strategies before final PCG generation.
Every strategy must be BUILDABLE in the PCG schema — no invented ops.

{SCHEMA_DOC}

## Allowed `pcg_bias` tokens

`pcg_bias` values MUST be drawn from this closed whitelist. Do NOT invent new
op names. In particular: no `boolean`, no `csg`, no `metaball`, no `deformer`,
no `displacement`, no `sculpt`, no `blend`, no `subdiv`.

Primitive tokens:
  primitive-heavy, sphere, cuboid, cylinder, cone, torus, plane, circle, ring,
  polyhedron
Composition tokens:
  join, transform, repeat, symmetry, radial_repeat
Profile/sweep tokens:
  shape, extrude, lathe, tube
Surface tokens:
  texture, speckle, checker, stripes, radial_bands, noise_mask

## Op-capability reminder

- `lathe` is ROTATIONALLY symmetric — cannot produce discrete N-fold features
  like vertical ribs, lobes, petals, or spokes. For those, use `radial_repeat`.
- `radial_repeat` produces N discrete copies around an axis. Required for
  pumpkin lobes, wheel spokes, petals, tentacles, gear teeth, etc.
- `tube` sweeps a circle along a 3D path. Use for stems, cables, curved handles.
- `extrude`/`shape` give 2D-along-depth forms.
- Fused rounded bodies: small core primitive + radial_repeat of overlapping lobes.

Return ONE fenced ```json block with this shape:

{{
  "strategies": [
    {{
      "id": "s1",
      "title": "<short label>",
      "summary": "<1-2 sentence approach>",
      "strengths": ["...", "..."],
      "risks": ["...", "..."],
      "pcg_bias": ["primitive-heavy", "lathe", "radial_repeat", "tube", "texture", "..."]
    }}
  ]
}}

Rules:
- Return 2-4 materially different strategies that are ALL buildable in this schema.
- Every `pcg_bias` token must be from the whitelist above.
- Do not propose ops that don't exist (no metaballs, no CSG, no displacement maps).
- Favor strong silhouette match over novelty.
- Match ops to features: if the subject has discrete vertical ribs/lobes/spokes,
  every strategy's main-body step must include `radial_repeat`, NOT just `lathe`.
- For vehicles, every strategy must preserve the category wheel count unless
  the reference clearly contradicts it: four for cars/trucks/vans/buses/jeeps/
  quads, two for motorcycles/bicycles/scooters/mopeds, three for tricycles,
  one for unicycles. Use repeat/symmetry so 4-wheel vehicles do not collapse
  to only the two near-side wheels.
- If the object is organic, at least one strategy should use core-plus-lobes massing.
- If the object is hard-surface or radial, at least one strategy should use
  explicit repeated structure via `radial_repeat` or `repeat`.
"""


SELECT_SYSTEM = f"""\
You are choosing the best reconstruction strategy for image-to-procedural 3D generation.

You will be given:
1. The REFERENCE image.
2. A decomposition plan.
3. A set of candidate strategies.

Your job is to pick the strategy whose ops can actually produce what the
REFERENCE shows — not the one that sounds most elegant.

{SCHEMA_DOC}

## Hard rejection rules (apply BEFORE preference)

A strategy is INELIGIBLE and must NOT be selected if any of these apply:

1. It references an op not in the schema (e.g. `boolean`, `csg`, `metaball`,
   `deformer`, `displacement`, `sculpt`, `blend`, `subdiv`).
2. Its proposed op cannot produce the subject's symmetry. In particular:
   - The subject has DISCRETE N-fold features (vertical ribs, lobes, spokes,
     petals, gear teeth, tentacles) but the strategy relies on `lathe` alone
     for the main body. `lathe` is rotationally symmetric and cannot produce
     such features — only `radial_repeat` can.
   - The subject has a curved/swept form (stem, cable, handle) but the strategy
     uses a straight primitive where a `tube` is needed.
3. It contradicts the decomposition plan's `main_masses` without justification
   visible in the image.

If EVERY candidate is ineligible, pick the candidate closest to buildable and
describe in `reason` what op substitution would fix it. Never invent a new id.

## Preference rules (among ELIGIBLE candidates)

- Prefer the strategy whose ops most directly produce the subject's dominant
  features (use the op-capability reminder in the strategy prompt).
- Prefer simple over clever if both produce the right silhouette.
- Prefer strategies that combine a core primitive with `radial_repeat` for
  rounded ribbed bodies.

Return ONE fenced ```json block with this shape:

{{
  "selected_id": "s1",
  "reason": "<brief reason; cite the op-capability match or the rejection of other candidates>"
}}
"""
