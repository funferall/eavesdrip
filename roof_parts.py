"""Transfer V7 section planes and cap seats onto a closed Roofer envelope."""

import numpy as np
from partition import compact, validate, walls, volume
from reassemble import join
from verify import topology


def _solid(v, f):
    from manifold3d import Manifold, Mesh64

    solid = Manifold(
        Mesh64(
            np.ascontiguousarray(v, dtype=np.float64),
            np.ascontiguousarray(f, dtype=np.uint64),
        )
    )
    if solid.is_empty():
        raise ValueError("empty cutter")
    return solid.as_original()


def _seat(v, f, ceiling):
    """Extrude the old cap's lower surface upwards through the new roof."""
    a, b, c = v[f].transpose(1, 0, 2)
    down = np.cross(b - a, c - a)[:, 2] < -1e-9
    if not down.any():
        raise ValueError("missing cap seat")
    lower, t = compact(v, f[down, ::-1])
    upper = lower.copy()
    upper[:, 2] = ceiling
    return _solid(
        np.vstack([upper, lower]),
        np.vstack([t, t[:, ::-1] + len(lower), walls(t, len(lower))]),
    )


def _split(parent, a, b, origin):
    # Shared V7 wall vertices define the original vertical section cut.
    common = np.array(sorted(set(map(tuple, a[:, :2])) & set(map(tuple, b[:, :2]))))
    if len(common) < 2:
        raise ValueError("missing joint")
    d = common - common[0]
    x, y = d[np.argmax(np.linalg.norm(d, axis=1))]
    normal = np.array([-y, x, 0.0]) / np.hypot(x, y)
    offset = (common[0] - origin[:2]) @ normal[:2]
    if np.mean((a - origin) @ normal) < offset:
        normal, offset = -normal, -offset
    if (
        np.min((a - origin) @ normal) < offset - 1e-5
        or np.max((b - origin) @ normal) > offset + 1e-5
    ):
        raise ValueError("ambiguous section")
    return parent.split_by_plane(normal, offset)


def _conform(patch, nodes):
    """Split open boundary edges only at existing collinear vertices of the cut."""
    from partition import boundary

    xyz, inv = np.unique(patch.reshape(-1, 3), axis=0, return_inverse=True)
    t = inv.reshape(-1, 3)
    edges = boundary(t)
    if not len(edges):
        return patch
    faces = {
        tuple(e): i for i, face in enumerate(t) for e in zip(face, np.roll(face, -1))
    }
    rows = list(patch)
    for i, j in edges:
        a, b = xyz[i], xyz[j]
        edge = b - a
        d = nodes - a
        alpha = d @ edge / (edge @ edge)
        cut = (
            (alpha > 1.0e-8)
            & (alpha < 1 - 1.0e-8)
            & (np.linalg.norm(d - alpha[:, None] * edge, axis=1) < 1e-8)
        )
        if not cut.any():
            continue
        pos = faces[(i, j)]
        triangle = rows[pos]
        start = np.flatnonzero(np.all(triangle == a, axis=1))
        if not len(start) or not np.array_equal(triangle[(start[0] + 1) % 3], b):
            raise ValueError("complex boundary")
        c = triangle[(start[0] + 2) % 3]
        path = np.vstack([a, nodes[cut][np.argsort(alpha[cut])], b])
        rows[pos] = np.array([path[0], path[1], c])
        rows.extend(np.array([l, r, c]) for l, r in zip(path[1:-1], path[2:]))
    return np.array(rows)


def transfer(parts, v, f):
    origin = v.mean(0)
    parent = _solid(v - origin, f)
    bodies = [p for p in parts if p[2] != "RAISED"]
    if len(bodies) == 1:
        solids = {bodies[0][0]: parent}
    elif len(bodies) == 2:
        pieces = _split(parent, bodies[0][3], bodies[1][3], origin)
        solids = {p[0]: s for p, s in zip(bodies, pieces)}
    else:
        raise ValueError("complex section")
    for key, host, kind, a, b in parts:
        if kind == "RAISED":
            if host not in solids:
                raise ValueError("missing host")
            cutter = _seat(
                a - origin, b, max(a[:, 2].max(), v[:, 2].max()) - origin[2] + 1.0
            )
            solids[key], solids[host] = solids[host].split(cutter)
    # Manifold may triangulate opposite copies of a shared patch differently.
    # Keep the exterior from each result and use one canonical triangulation
    # for the two sides of each cutter. Reject intersecting/ambiguous cuts.
    exterior = {}
    interfaces = {}
    for key, item in solids.items():
        if item.is_empty():
            raise ValueError("empty part")
        mesh = item.to_mesh64()
        xyz = np.asarray(mesh.vert_properties)
        faces = np.asarray(mesh.tri_verts, dtype=np.int64)
        exterior[key] = []
        for source, start, stop in zip(
            mesh.run_original_id, mesh.run_index[:-1], mesh.run_index[1:]
        ):
            if stop <= start:
                continue
            patch = xyz[faces[int(start) // 3 : int(stop) // 3]]
            if source == parent.original_id():
                exterior[key].append(patch)
            else:
                interfaces.setdefault(int(source), {}).setdefault(key, []).append(patch)
    if len(interfaces) != len(parts) - 1:
        raise ValueError("lost joint")
    # Coplanar simplification may remove a different collinear vertex
    # on either side. Restore those nodes before mirroring the interface.
    nodes = np.unique(
        np.vstack(
            [
                patch.reshape(-1, 3)
                for sides in interfaces.values()
                for patches in sides.values()
                for patch in patches
            ]
        ),
        axis=0,
    )
    for key in exterior:
        exterior[key] = [_conform(np.concatenate(exterior[key]), nodes)]
    for sides in interfaces.values():
        if len(sides) != 2:
            raise ValueError("ambiguous joint")
        left, right = sides
        patch = _conform(np.concatenate(sides[left]), nodes)
        exterior[left].append(patch)
        exterior[right].append(patch[:, ::-1])
    result = []
    total = 0.0
    for key, host, kind, a, b in parts:
        raw = np.concatenate(exterior[key]).reshape(-1, 3)
        x, inv = np.unique(np.round(raw + origin, 7), axis=0, return_inverse=True)
        t = inv.reshape(-1, 3)
        vol = validate(x, t)
        if topology(t, len(x)):
            raise ValueError("part topology")
        # A vanished or radically different feature is not a safe ID transfer.
        ratio = vol / volume(a, b)
        if not (0.25 <= ratio <= 3.0 if kind == "RAISED" else 0.80 <= ratio <= 1.20):
            raise ValueError("part volume")
        total += vol
        result.append((key, host, kind, x, t))
    x, t, _, paired = join([(p[3], p[4]) for p in result])
    if paired < len(result) - 1 or topology(t, len(x)):
        raise ValueError("interface")
    actual = validate(x, t)
    if abs(actual - total) > 1e-5 or abs(actual - volume(v, f)) > 9e-5:
        raise ValueError("changed volume")
    return result
