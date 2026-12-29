# Move a boundary and manage memory

Use an APIBM session to keep a grid between time steps. Run the example
from the checkout root. The first update translates the obstacle on the
existing grid. The remesh then adds a level around its new position.

```{literalinclude} ../../snippets/session.py
:language: python
```

| Operation | Grid | Arrays returned |
|---|---|---|
| `session.mesh` | Current | Independent writable copy |
| `session.snapshot()` | Current | Read-only shared storage |
| `update_ib(...)` | Same indices | Writable by default, shared with `copy=False` |
| `remesh(...)` | New indices | Writable by default, shared with `copy=False` |

The first read-only publication copies data to immutable buffers. Later
snapshots can reuse those buffers. Retained snapshots stay valid after an
update or destruction of the session and keep their memory alive.

## Choose the operation

- Use `update_ib` while the original background resolves the wall. By
  default, a warning reports intersections below the target level.
- Use `remesh` to rebuild refinement at the current pose. Rebuild index-based
  caches and transfer solver fields yourself, even if the cell count is
  unchanged. Pass `refinement_regions=[]` to clear regions. Omitting them
  or passing `None` keeps the existing regions.

Translation and rotation are **absolute**. Omitted components retain their
values. Rotation about the original origin precedes translation. Quaternions
use `[w, x, y, z]`. For a quarter turn, use
`quaternion_from_axis_angle(Axis.Z, 90, degrees=True)`.

Invalid input, a failed remesh or a warning raised as an exception leaves
the previous session state intact. Avoid concurrent mutation of a session.

See [the moving plate](../gallery/plot_06_moving.rst).
