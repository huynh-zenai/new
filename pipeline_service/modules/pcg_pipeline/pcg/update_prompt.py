'''
   IMPORTANT: `use_instances` defaults to `true`. When `true`, `child` MUST
   resolve to a `primitive` or `shape` leaf — `join`, `transform`,
   `repeat`, `symmetry`, `radial_repeat`, `extrude`, `lathe`, and `tube`
   children are REJECTED by the validator. Two ways to handle a compound
   child (e.g. a full wheel made of tire+rim+hub):
     (a) Set `"use_instances": false` on the repeat node, OR
     (b) Don't use `repeat` at all — enumerate each copy as its own
         `transform` child under a `join` (fine for small counts like 4 wheels).
   COMMON MISTAKE: if `child` is a `radial_repeat` node (or any non-leaf),
   you MUST set `"use_instances": false`; leaving it `true` is a validator error.




'''

'''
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
'''