"""Geometry regularization using only the returns available to the current fit."""

from itertools import combinations
import numpy as np
import shapely as sh
from scipy.spatial import Delaunay, cKDTree, QhullError
from roofs import solid, design, predict


def grammar(roof, C):
    """Select a union of convex roofs or its dual by greedy clipped error.
    Every branch and every join is continuous. No arbitrary smoothing at ridges."""
    if len(roof) > 11000:
        return
    C = C[:6]
    r = roof[:: max(1, len(roof) // 950)]
    H = design(r) @ C.T
    if (abs(H - r[:, 2, None]).min(1) < 0.22).mean() < 0.82:
        return
    groups = [
        ids
        for n in range(1, min(len(C), 4) + 1)
        for ids in combinations(range(len(C)), n)
    ]
    cost = np.array([0.005 * len(g) for g in groups])
    best = 0.136
    res = None
    for sign in (1, -1):
        A = sign * H
        z = np.array([A[:, g].min(1) for g in groups])
        cur = np.full(len(r), -np.inf)
        parts = []
        for _ in range(3):
            delta = abs(np.maximum(z, cur) - sign * r[:, 2])
            losses = np.minimum(delta, 0.65).mean(1) + cost
            j = losses.argmin()
            if parts and losses[j] + 0.009 >= err:
                break
            err = losses[j] - cost[j]
            parts.append(groups[j])
            cur = np.maximum(cur, z[j])
            score = err + 0.005 * len(set(sum(parts, ()))) + 0.009 * (len(parts) - 1)
            if score < best and (delta[j] < 0.26).mean() > 0.835:
                best = score
                res = sign, list(parts)
    if res is None:
        return
    sign, parts = res

    def surface(xy):
        h = sign * (design(xy) @ C.T)
        return sign * np.maximum.reduce([h[:, g].min(1) for g in parts])

    return surface, C[sorted(set(sum(parts, ())))]


def planar(p, roof, C):
    result = grammar(roof, C)
    if result is None:
        return
    surface, planes = result
    lines = [p.boundary]
    r = 2 * np.max(np.abs(p.bounds)) + 5
    for a, b in combinations(planes, 2):
        d = a - b
        norm = np.linalg.norm(d[:2])
        if norm < 1.0e-6 or abs(d[2]) > norm * r:
            continue
        mid = -d[2] * d[:2] / norm**2
        v = r * np.array([-d[1], d[0]]) / norm
        lines.append(sh.LineString([mid - v, mid + v]))
    regions = sh.get_parts(
        sh.polygonize(sh.get_parts(sh.union_all(lines, grid_size=0.0001)))
    )
    centers = sh.point_on_surface(regions)
    inside = sh.contains(p, centers)
    regions = regions[inside]
    if not len(regions):
        return
    xy = sh.get_coordinates(centers[inside])
    ids = np.argmin(abs(design(xy) @ planes.T - surface(xy)[:, None]), axis=1)
    # Dissolve inactive cuts. Preserve common vertices on both sides of active edges.
    pieces = [sh.coverage_union_all(regions[ids == i]) for i in np.unique(ids)]
    shapes = sh.get_parts(sh.constrained_delaunay_triangles(pieces))
    pts = sh.get_coordinates(shapes).reshape(-1, 4, 2)[:, :3]
    xy, T = np.unique(pts.reshape(-1, 2), axis=0, return_inverse=True)
    return xy, T.reshape(-1, 3), surface(xy)


def sparse(p, roof, C, v, f, n):
    """Retain every exterior and courtyard node. Add back interior detail until
    omitted source heights are represented to 9 cm at all original nodes."""
    a = v[: len(v) // 2]
    xy = a[:, :2]
    if len(xy) < 28 or len(xy) > 7000:
        return
    z = a[:, 2].copy()
    near, idx = cKDTree(roof[:, :2]).query(xy, k=18)
    model = design(xy) @ C.T
    # Vote only among planes close to the original height.
    samples = roof[idx]
    residual = abs(
        (design(samples.reshape(-1, 3)) @ C.T).reshape(len(a), 18, -1)
        - samples[:, :, 2, None]
    )
    count = ((residual < 0.135) & (near[:, :, None] < 1.25)).sum(1)
    count[abs(model - z[:, None]) > 0.145] = 0
    best = count.argmax(1)
    ok = count.max(1) >= 11
    z[ok] = model[np.arange(len(a)), best][ok]
    keep = np.zeros(len(a), bool)
    keep[f[2 * n :, 0]] = True
    # Delaunay edges on the domain boundary survive deletion of interior sites.
    # Verify area, boundary and topology again after reinsertion.
    for iteration in range(10):
        chosen = np.flatnonzero(keep)
        if len(chosen) > 0.84 * len(a):
            return
        mesh = Delaunay(xy[chosen])
        unused = np.flatnonzero(~keep)
        parent = mesh.find_simplex(xy[unused])
        if (parent < 0).any():
            return
        M = mesh.transform[parent]
        w = np.einsum("ijk,ik->ij", M[:, :2], xy[unused] - M[:, 2])
        pred = (np.c_[w, 1 - w.sum(1)] * z[chosen[mesh.simplices[parent]]]).sum(1)
        error = abs(pred - z[unused])
        bad = error > 0.09
        if not bad.any():
            break
        # Reinsert the largest miss per triangle on each pass.
        order = np.argsort(-error)
        chosen_bad = order[: bad.sum()]
        winners = np.unique(parent[chosen_bad], return_index=True)[1]
        keep[unused[chosen_bad[winners]]] = True
    else:
        return
    T = mesh.simplices
    pts = xy[chosen]
    mid = pts[T].mean(axis=1)
    T = T[sh.contains_xy(p, mid[:, 0], mid[:, 1])]
    return pts, T, z[chosen]


def refine(p, roof, C, base, V, F, n, vol):
    """Reject edits that degrade return fit, coverage, volume or height bounds."""
    if len(V) > 14000 or len(roof) < 40:
        return
    original = predict(V, F, n, roof)
    before = abs(original - roof[:, 2])
    old90 = np.quantile(before, 0.9)
    for kind in ("faceted", "adaptive", "patches"):
        try:
            prop = (
                planar(p, roof, C)
                if kind == "faceted"
                else (sparse if kind == "adaptive" else patches)(p, roof, C, V, F, n)
            )
            if prop is None:
                continue
            xy, T, z = prop
            if (
                len(T) > (0.89 if kind == "patches" else 0.82) * n
                or z.max() > V[:, 2].max() + 0.45
            ):
                continue
            v, f, volume = solid(p, xy, T, z, base)
            if abs(volume / vol - 1) > 0.02:
                continue
            pred = predict(v, f, len(T), roof)
            if not np.isfinite(pred).all():
                continue
            err = abs(pred - roof[:, 2])
            if (
                np.mean(err) > before.mean() + 0.008
                or np.quantile(err, 0.9) > old90 + 0.035
            ):
                continue
            if (err < 0.4).mean() < (before < 0.4).mean() - 0.009:
                continue
            if np.quantile(err, 0.5) > np.median(before) + 0.009:
                continue
            if kind == "adaptive":
                # Detect changes in steep triangles between retained nodes.
                mid = V[F[:n], :2].mean(1)
                mismatch = abs(predict(v, f, len(T), mid) - V[F[:n], 2].mean(1))
                if (
                    not np.isfinite(mismatch).all()
                    or mismatch.max() > 0.4
                    or np.quantile(mismatch, 0.95) > 0.14
                ):
                    continue
            if kind == "faceted":
                # Do not flatten measured appendages or masked ridges to simplify a roof.
                diff = abs(
                    predict(v, f, len(T), V[: len(V) // 2]) - V[: len(V) // 2, 2]
                )
                finite = diff[np.isfinite(diff)]
                if len(finite) == 0 or np.quantile(finite, 0.90) > 0.47:
                    continue
                if ((err > 0.65) & (before < 0.25)).mean() > 0.012:
                    continue
            return v, f, len(T), volume, kind
        except (
            ValueError,
            RuntimeError,
            sh.errors.GEOSException,
            np.linalg.LinAlgError,
            QhullError,
        ):
            continue


def patches(p, roof, C, v, f, n, tolerance=0.09, detail=False):
    """Collapse interiors of supported planes without retriangulating across seams."""
    xy = v[: len(v) // 2, :2]
    z = v[: len(xy), 2].copy()
    T = f[:n]
    h = design(xy) @ C.T
    support = abs(design(roof) @ C.T - roof[:, 2, None]) < 0.145
    d, idx = cKDTree(roof[:, :2]).query(xy, k=16)
    counts = (support[idx] & (d[:, :, None] < 1.15)).sum(1)
    costs = abs(h - z[:, None])
    costs[counts < (6 if detail else 9)] = np.inf
    winner = costs.argmin(1)
    good = costs.min(1) < tolerance
    if good.sum() < 10:
        return
    z[good] = h[good, winner[good]]
    # Flat-connected submeshes may have holes. Keep all perimeter nodes
    # including the boundary of any dormer or unsimplified portion.
    deviation = abs(h - z[:, None])
    valid = deviation[T].max(1) < 0.00006
    labels = np.where(valid.any(1), valid.argmax(1), -1)
    pieces = [xy[T[labels < 0]]]
    for i in np.unique(labels[labels >= 0]):
        polys = sh.polygons(xy[T[labels == i]])
        merged = sh.coverage_union_all(polys)
        tt = sh.get_parts(sh.constrained_delaunay_triangles(merged))
        pieces.append(sh.get_coordinates(tt).reshape(-1, 4, 2)[:, :3])
    pts, inv = np.unique(
        np.concatenate(pieces).reshape(-1, 2), axis=0, return_inverse=True
    )
    if not detail and len(pts) > 0.95 * len(xy):
        return
    dist, prior = cKDTree(xy).query(pts)
    if dist.max() > 1e-7:
        return
    return pts, inv.reshape(-1, 3), z[prior]
