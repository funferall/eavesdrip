"""Reversible partitions of the paired roof and grade triangulations, in local meters."""

import numpy as np
import shapely as sh
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from roofs import design, facets, fit
from shapely.ops import split


def boundary(t):
    e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    _, idx, count = np.unique(
        np.sort(e, axis=1), axis=0, return_counts=True, return_index=True
    )
    if count.max() > 2:
        raise ValueError("nonmanifold edge")
    return e[idx[count == 1]]


def cut(points, t, dist, labels):
    """Split all incident faces together. One intersection point per undirected edge.
    Each new row interpolates x, y, roof z, grade z. Original nodes never move."""
    d = dist.copy()
    d[abs(d) < 1.0e-7] = 0
    h = d[t]
    cross = (h.min(1) < 0) & (h.max(1) > 0)
    if not cross.any():
        return points, t, d, labels
    spawned = []
    nodes = {}
    new = []
    owners = []

    def at(i, j):
        a, b = min(i, j), max(i, j)
        if (a, b) not in nodes:
            s = d[a] / (d[a] - d[b])
            nodes[a, b] = len(points) + len(spawned)
            spawned.append(points[a] + s * (points[b] - points[a]))
        return nodes[a, b]

    for k in np.flatnonzero(cross):
        tri = t[k].tolist()
        for side in (-1, 1):
            poly = []
            for i, j in zip(tri, tri[1:] + tri[:1]):
                if side * d[i] >= 0:
                    poly.append(i)
                if d[i] * d[j] < 0:
                    poly.append(at(i, j))
            for j in range(1, len(poly) - 1):
                new.append([poly[0], poly[j], poly[j + 1]])
                owners.append(labels[k])
    return (
        np.vstack([points, spawned]),
        np.vstack([t[~cross], new]),
        np.r_[d, np.zeros(len(spawned))],
        np.r_[labels[~cross], owners],
    )


def walls(t, n):
    # Choose the same diagonal for both incident solids regardless of ring winding.
    i, j = boundary(t).T
    ab = np.c_[j, i, i + n, j + n]
    swap = i > j
    ab[swap] = ab[swap][:, [1, 2, 3, 0]]
    return np.vstack([ab[:, [0, 1, 2]], ab[:, [0, 2, 3]]])


def compact(vertices, f):
    u, inv = np.unique(f.ravel(), return_inverse=True)
    return vertices[u], inv.reshape(-1, 3)


def volume(v, f):
    a, b, c = (v - v.mean(0))[f].transpose(1, 0, 2)
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6)


def validate(v, f):
    if not np.isfinite(v).all() or len(v) == 0:
        raise ValueError("empty or nonfinite")
    a, b, c = v[f].transpose(1, 0, 2)
    if np.min(np.linalg.norm(np.cross(b - a, c - a), axis=1)) < 1e-10:
        raise ValueError("sliver")
    i = f.ravel()
    j = np.roll(f, -1, axis=1).ravel()
    keys = np.sort(i * len(v) + j)
    if (np.diff(keys) == 0).any() or not np.array_equal(keys, np.sort(j * len(v) + i)):
        raise ValueError("open surface")
    if volume(v, f) <= 0:
        raise ValueError("orientation")
    return volume(v, f)


def graph_plan(pts, t):
    e = boundary(t)
    links = dict(e.tolist())
    if len(links) != len(e):
        raise ValueError("pinch")
    loops = []
    while links:
        i = next(iter(links))
        ring = [i]
        while i in links:
            i = links.pop(i)
            ring.append(i)
        if ring[0] != ring[-1]:
            raise ValueError("open ring")
        loops.append(pts[ring, :2])
    loops.sort(key=lambda q: -sh.Polygon(q).area)
    g = sh.Polygon(loops[0], loops[1:])
    if not g.is_valid:
        raise ValueError("invalid plan")
    return g


def wings(g, q):
    """Try straight cuts continuing an observed edge through a reentrant corner.
    Require improved rectangularity AND a change of roof slope or height."""
    if g.interiors or g.area < 52 or g.area > 6000:
        return
    p = sh.orient_polygons(g.simplify(0.30, preserve_topology=True))
    if p.geom_type != "Polygon":
        return
    rect = p.minimum_rotated_rectangle
    if p.area / rect.area > 0.92:
        return
    a = np.array(p.exterior.coords)[:-1]
    if len(a) > 100:
        return
    e = np.roll(a, -1, axis=0) - a
    L = np.linalg.norm(e, axis=1)
    u = e / L[:, None]
    prev = np.roll(u, 1, axis=0)
    reflex = prev[:, 0] * u[:, 1] - prev[:, 1] * u[:, 0] < -0.76
    score = 0
    best = None
    far = 3 * np.ptp(a, axis=0).max()
    for k in np.flatnonzero(reflex):
        for length, axis in [(L[k - 1], prev[k]), (L[k], -u[k])]:
            if length < 2.3:
                continue
            normal = np.array([-axis[1], axis[0]])
            # Move the split a few cm inside the longer wing to avoid tangencies.
            test = a[k] + 0.07 * normal
            if g.contains(sh.Point(test - 0.28 * axis)):
                test = a[k] - 0.07 * normal
            line = sh.LineString([test - far * axis, test + far * axis])
            chord = g.intersection(line)
            if chord.geom_type != "LineString" or chord.length < 2.5:
                continue
            seg = np.array(chord.coords)[[0, -1]]
            if np.linalg.norm(seg - a[k], axis=1).min() > 0.52:
                continue
            children = list(split(g, line).geoms)
            if len(children) != 2:
                continue
            areas = np.array([r.area for r in children])
            if (
                min(areas) < max(14, 0.07 * g.area)
                or chord.length > np.sqrt(min(areas)) * 1.85
            ):
                continue
            if min(r.buffer(-1).area for r in children) < 2:
                continue
            rects = [r.minimum_rotated_rectangle.area for r in children]
            gain = g.area / sum(rects) - g.area / g.minimum_rotated_rectangle.area
            if gain < 0.064 or min(areas / rects) < 0.54:
                continue
            # Establish evidence on both sides within two metres of the cut.
            side = (q[:, :2] - test) @ normal
            along = (q[:, :2] - seg[0]) @ axis
            ok = (along > 0.1) & (along < chord.length - 0.1)
            planes = []
            for sign in [-1, 1]:
                near = q[ok & (sign * side > 0.20) & (sign * side < 2.0)]
                if len(near) < 18:
                    break
                co = fit(near)
                for j in range(3):
                    err = abs(design(near) @ co - near[:, 2])
                    good = err <= max(0.12, np.median(err) * 1.6)
                    if good.sum() < 14:
                        break
                    co = fit(near[good])
                if np.median(err) > 0.33 or np.linalg.norm(co[:2]) > 1.6:
                    break
                planes.append(co)
            if len(planes) != 2:
                continue
            dc = planes[0] - planes[1]
            jump = abs(np.r_[seg.mean(0), 1] @ dc)
            turn = np.linalg.norm(dc[:2])
            if jump < 0.40 and turn < 0.31:
                continue
            val = gain * min(1.4, max(turn, jump)) * np.sqrt(min(areas)) / chord.length
            if val > score:
                score = val
                best = dict(
                    kind="WING",
                    line=seg,
                    parts=children,
                    signal=float(jump),
                    turn=float(turn),
                    gain=float(gain),
                )
    return best


def ground_regions(p, q, step=None, limit=5):
    """Recursively split plans. Each additional line later nodes the entire TIN."""
    regions = {0: p}
    cuts = []
    for k in range(limit):
        g = regions.get(k)
        if g is None or len(regions) >= limit:
            break
        local = q[sh.contains_xy(g, q[:, 0], q[:, 1])]
        if k == 0 and step is not None:
            ends = np.array(step, dtype=float)
            axis = ends[1] - ends[0]
            children = list(
                split(g, sh.LineString([ends[0] - axis, ends[1] + axis])).geoms
            )
            if len(children) == 2 and min(r.area for r in children) > 10:
                propose = dict(
                    kind="STEP",
                    line=ends,
                    parts=children,
                    signal=None,
                    turn=None,
                    gain=None,
                )
            else:
                propose = None
        else:
            propose = wings(g, local)
        if not propose:
            continue
        parts = propose.pop("parts")
        l = propose["line"]
        normal = np.array([l[0, 1] - l[1, 1], l[1, 0] - l[0, 0]])
        normal /= np.linalg.norm(normal)
        parts.sort(
            key=lambda child: (np.array(child.representative_point().coords[0]) - l[0])
            @ normal
        )
        dest = len(regions)
        regions[k] = parts[0]
        regions[dest] = parts[1]
        cuts.append(dict(src=k, dest=dest, normal=normal, **propose))
    return regions, cuts


def supported_caps(points, t, q, coeff):
    """Find elevated islands wholly surrounded by the roof, over a locally
    supported host plane. Exclude any island touching the eaves or a wing cut."""
    if len(q) < 90 or len(t) < 18:
        return []
    xy = points[:, :2]
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    outer = np.unique(boundary(t))
    tree = cKDTree(q[:, :2])
    candidates = []
    for co in coeff[:7]:
        dif = points[:, 2] - design(xy) @ co - 0.16
        high = dif > 0.00001
        if high.sum() < 3 or high.mean() > 0.8:
            continue
        good = edges[high[edges].all(1)]
        if not len(good):
            continue
        mat = coo_matrix((np.ones(len(good)), tuple(good.T)), shape=(len(xy), len(xy)))
        _, labs = connected_components(mat, directed=False)
        labs0 = np.unique(labs[outer])
        uniq, sz = np.unique(labs[high], return_counts=True)
        for k in uniq[(sz >= 3) & ~np.isin(uniq, labs0)]:
            which = np.flatnonzero(labs == k)
            if dif[which].max() < 0.57 or dif[which].max() > 5:
                continue
            shape = sh.MultiPoint(xy[which]).convex_hull
            diam = sh.length(shape.minimum_rotated_rectangle) / 2
            if shape.area < 0.5 or shape.area > 55 or diam > 21:
                continue
            center = np.array(shape.centroid.coords[0])
            ids = tree.query_ball_point(center, diam + 3)
            sample = q[ids]
            residual = sample[:, 2] - design(sample) @ co
            inner = sh.contains_xy(shape.buffer(0.32), *sample[:, :2].T)
            elevated = inner & (residual > 0.45) & (residual < 5.2)
            if elevated.sum() < 20 or elevated.sum() < inner.sum() * 0.52:
                continue
            support = (
                (~inner)
                & (abs(residual) < 0.17)
                & sh.contains_xy(shape.buffer(2.5), *sample[:, :2].T)
            )
            if support.sum() < 32:
                continue
            # A convex hull of surrounding returns must bracket the high cluster.
            surrounding = sample[support, :2] - center
            az = np.arctan2(surrounding[:, 1], surrounding[:, 0])
            sector = np.unique(np.floor((az + np.pi) * 8 / (2 * np.pi))).size
            if sector < 6 or not sh.MultiPoint(surrounding).convex_hull.contains(
                sh.Point(0, 0)
            ):
                continue
            # Require one planar patch on the top, to suppress tree-like clutter.
            top = sample[elevated]
            err = abs(design(top) @ coeff.T - top[:, 2, None])
            if (err < 0.18).sum(0).max() < max(13, len(top) * 0.37):
                continue
            candidates.append(
                (
                    sector + elevated.sum() / max(1, inner.sum()),
                    co,
                    which,
                    int(elevated.sum()),
                    int(support.sum()),
                )
            )
    return sorted(candidates, key=lambda a: -a[0])


def extract_caps(pts, t, q, coeff):
    """Use a support-plane contour as the zero-thickness rim of a cap.
    No vertical walls or projection to grade for these pieces."""
    choices = supported_caps(pts, t, q, coeff) if coeff is not None else []
    spans = []
    removed = set()
    for score, co, which, npt, around in choices:
        if removed.intersection(which):
            continue
        # Only split edges incident on this positive connected component.
        d = pts[:, 2] - design(pts) @ co - 0.16
        field = -np.maximum(abs(d), 1.0e-6)
        field[which] = d[which]
        if field[which].min() < 1.0e-5:
            continue
        mask = (field[t] > 0).any(axis=1)
        touch = np.unique(t[mask])
        if removed.intersection(touch):
            continue
        x, tt, h, _ = cut(pts, t, field, np.zeros(len(t), int))
        cap = h[tt].max(1) > 0
        local = tt[cap]
        try:
            footprint = graph_plan(x, local)
            lengths = np.linalg.norm(
                np.diff(
                    np.array(footprint.minimum_rotated_rectangle.exterior.coords),
                    axis=0,
                ),
                axis=1,
            )
            if (
                footprint.area <= 2
                or footprint.area > 70
                or lengths.max() <= 2
                or lengths.min() < 0.95
                or footprint.interiors
            ):
                continue
            if footprint.area < lengths[0] * lengths[1] * 0.35:
                continue
            # Closing the cap directly against a continuous reference plane.
            plane = x[which, :3].copy()
            plane[:, 2] -= h[which]
            if np.min(plane[:, 2] - x[which, 3]) < 1.35:
                continue
            bottom = np.arange(len(x))
            bottom[which] = len(x) + np.arange(len(which))
            g, f = compact(
                np.vstack([x[:, :3], plane]), np.vstack([local, bottom[local[:, ::-1]]])
            )
            vol = validate(g, f)
            if vol / footprint.area < 0.24:
                continue
            spans.append(
                dict(
                    v=g,
                    f=f,
                    nt=len(local),
                    plan=footprint,
                    kind="RAISED",
                    evidence="ISLAND",
                    height=h[which].max(),
                    samples=npt,
                    surround=around,
                    ref=co.tolist(),
                )
            )
            # Replace cap top by its exact underside in the host.
            pts, t = x, tt
            pts[which, 2] = plane[:, 2]
            removed.update(touch)
        except (ValueError, sh.errors.GEOSException):
            continue
    return pts, t, spans


def partition(v, f, nt, q, step=None, allow_caps=True):
    """Cut across paired roof/grade triangles. The original exterior is invariant."""
    n = len(v) // 2
    if not np.array_equal(v[:n, :2], v[n:, :2]) or not np.array_equal(
        f[nt : 2 * nt], f[:nt, ::-1] + n
    ):
        raise ValueError("expected paired roof and grade")
    pts = np.c_[v[:n, :], v[n:, 2]]
    t = f[:nt]
    p = graph_plan(pts, t)
    regions, cuts = ground_regions(p, q, step)
    lbl = np.zeros(len(t), int)
    for line in cuts:
        d = (pts[:, :2] - line["line"][0]) @ line["normal"]
        pts, t, h, lbl = cut(pts, t, d, lbl)
        to = (lbl == line["src"]) & (h[t].mean(1) > 0)
        lbl[to] = line["dest"]
    if set(lbl) != set(regions):
        raise ValueError("lost wing")
    result = []
    primary = max(regions, key=lambda k: regions[k].area)
    for k, poly in regions.items():
        xx, tt = compact(pts, t[lbl == k])
        plan = graph_plan(xx, tt)
        if plan.symmetric_difference(poly).area > 0.002:
            raise ValueError("partition mismatch")
        # Ordering is inherited from the common mesh so neighbouring wall diagonals match.
        caps = []
        coeff = None
        if allow_caps and len(tt) > 18 and len(tt) < 15000:
            samples = q[sh.contains_xy(plan.buffer(-0.15), *q[:, :2].T)]
            if 90 <= len(samples) <= 100000:
                try:
                    coeff = facets(samples, np)
                    xx, tt, caps = extract_caps(xx, tt, samples, coeff)
                except (ValueError, np.linalg.LinAlgError, sh.errors.GEOSException):
                    caps = []
        count = len(xx)
        g = np.vstack([xx[:, :3], xx[:, [0, 1, 3]]])
        shell = np.vstack([tt, tt[:, ::-1] + count, walls(tt, count)])
        result.append(
            dict(
                v=g,
                f=shell,
                nt=len(tt),
                plan=plan,
                kind="CORE" if k == primary else "SECTION",
                evidence=(
                    "BASE"
                    if not cuts
                    else "+".join(
                        sorted(
                            {c["kind"] for c in cuts if c["src"] == k or c["dest"] == k}
                        )
                    )
                ),
                slot=k,
                proposal=coeff,
            )
        )
        for cap in caps:
            result.append(dict(**cap, slot=k))
    return result, cuts
