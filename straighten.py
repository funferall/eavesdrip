"""Straighten LiDAR outlines before Roofer: snap near-axis edges, merge collinear runs
and remove short jogs. A changed outline is kept only when it stays close to the
original. All dimensions in metres."""

import numpy as np
import shapely as sh


def axis(a, b):
    e = b - a
    w = np.linalg.norm(e, axis=1) ** 1.65
    if w.sum() == 0:
        return 0.0
    return float(np.angle(np.average(np.exp(4j * np.arctan2(e[:, 1], e[:, 0])), weights=w)) / 4)


def _lines(pts, main, tol):
    """One (direction angle, offset, length) per edge, near-axis edges snapped."""
    a, b = pts, np.roll(pts, -1, axis=0)
    e = b - a
    length = np.linalg.norm(e, axis=1)
    ang = np.arctan2(e[:, 1], e[:, 0])
    snapped = main + np.rint((ang - main) / (np.pi / 2)) * (np.pi / 2)
    theta = np.where(abs(snapped - ang) < np.deg2rad(tol), snapped, ang)
    out = []
    for t, m, n, s in zip(theta, (a + b) / 2, length, abs(snapped - ang) < np.deg2rad(tol)):
        normal = np.array([-np.sin(t), np.cos(t)])
        out.append([t, float(normal @ m), float(n), bool(s)])
    return out


def _same(t1, t2):
    d = (t1 - t2) % (2 * np.pi)
    return min(d, 2 * np.pi - d) < 1e-9


def _merge(lines):
    """Merge neighbouring lines with the same direction (length-weighted offset)."""
    changed = True
    while changed and len(lines) > 3:
        changed = False
        for i in range(len(lines)):
            j = (i + 1) % len(lines)
            if _same(lines[i][0], lines[j][0]):
                t, d1, n1, s1 = lines[i]
                _, d2, n2, s2 = lines[j]
                lines[i] = [t, (d1 * n1 + d2 * n2) / (n1 + n2), n1 + n2, s1 or s2]
                del lines[j]
                changed = True
                break
    return lines


def _perpendicular(t1, t2):
    d = (t1 - t2) % np.pi
    return abs(d - np.pi / 2) < 1e-9


def _drop_jogs(lines, jog, chamfer):
    """Remove short steps between collinear lines and short cut corners between
    two snapped, perpendicular lines."""
    changed = True
    while changed and len(lines) > 4:
        changed = False
        for i in range(len(lines)):
            h, j = (i - 1) % len(lines), (i + 1) % len(lines)
            if lines[i][2] < jog and _same(lines[h][0], lines[j][0]):
                t, d1, n1, s1 = lines[h]
                _, d2, n2, s2 = lines[j]
                lines[h] = [t, (d1 * n1 + d2 * n2) / (n1 + n2), n1 + n2, s1 or s2]
                for k in sorted({i, j}, reverse=True):
                    del lines[k]
                changed = True
                break
            if (
                lines[i][2] < chamfer
                and not lines[i][3]
                and lines[h][3]
                and lines[j][3]
                and _perpendicular(lines[h][0], lines[j][0])
            ):
                del lines[i]
                changed = True
                break
    return lines


def _vertices(lines):
    out = []
    for i in range(len(lines)):
        t1, d1 = lines[i - 1][:2]
        t2, d2 = lines[i][:2]
        M = np.array([[-np.sin(t1), np.cos(t1)], [-np.sin(t2), np.cos(t2)]])
        if abs(np.linalg.det(M)) < 0.2:
            raise ValueError("near-parallel corner")
        out.append(np.linalg.solve(M, [d1, d2]))
    return np.array(out)


def ring(coords, main, tol, jog, chamfer):
    pts = np.asarray(coords)[:-1]
    lines = _drop_jogs(_merge(_lines(pts, main, tol)), jog, chamfer)
    lines = _merge(lines)
    if len(lines) < 3:
        raise ValueError("collapsed")
    return _vertices(lines)


def straighten(p, tol=25.0, jog=1.0, chamfer=2.0, max_shift=0.75, max_area=0.03):
    """Return (polygon, changed). Keeps the original on any doubt."""
    a = np.asarray(p.exterior.coords)[:-1]
    main = axis(a, np.roll(a, -1, axis=0))
    try:
        q = sh.Polygon(
            ring(p.exterior.coords, main, tol, jog, chamfer),
            [ring(r.coords, main, tol, jog, chamfer) for r in p.interiors],
        )
    except (ValueError, np.linalg.LinAlgError):
        return p, False
    if not q.is_valid:
        return p, False
    try:
        q = sh.set_precision(sh.set_precision(q, 0.001), 0.0)
    except sh.errors.GEOSException:
        return p, False
    if (
        q.geom_type != "Polygon"
        or not q.is_valid
        or len(q.interiors) != len(p.interiors)
        or abs(q.area / p.area - 1) > max_area
        or q.hausdorff_distance(p) > max_shift
    ):
        return p, False
    return q, True
