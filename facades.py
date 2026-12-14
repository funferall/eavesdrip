"""Look for vertically distributed, collinear returns beneath each lidar-derived eave."""

import numpy as np
import shapely as sh
from scipy.spatial import cKDTree
from roofs import design, fit, solid


def near_edges(poly, V, F, nt, cloud):
    """All distances local. d positive inward. Excludes ordinary ground and roof returns."""
    from matplotlib.tri import Triangulation, LinearTriInterpolator

    n = len(V) // 2
    base = fit(V[n:])
    top = V[:n]
    tri = Triangulation(*top[:, :2].T, triangles=F[:nt])
    zfunc = LinearTriInterpolator(tri, top[:, 2])
    a = np.asarray(sh.orient_polygons(poly).exterior.coords)[:-1]
    edges = np.roll(a, -1, axis=0) - a
    lengths = np.linalg.norm(edges, axis=1)
    q = cloud[(cloud[:, 3] != 2) & (cloud[:, 2] > design(cloud) @ base + 0.85)]
    tree = cKDTree(q[:, :2])
    for i, L in enumerate(lengths):
        if L < 3.5:
            continue
        u = edges[i] / L
        v = np.array([-u[1], u[0]])
        origin = a[i] + u * L / 2
        s = tree.query_ball_point(origin, np.hypot(L / 2, 1.35))
        C = q[s]
        T = (C[:, :2] - origin) @ u
        D = (C[:, :2] - origin) @ v
        ok = (abs(T) < L / 2 - 0.28) & (D > -0.65) & (D < 1.35)
        C = C[ok]
        T = T[ok]
        D = D[ok]
        if not len(C):
            continue
        # Use both the local eave and the roof immediately over the point.
        xye = origin + T[:, None] * u + v * 0.16
        xyp = origin + T[:, None] * u + np.maximum(0.16, D)[:, None] * v
        ztop = np.minimum(zfunc(*xye.T).filled(np.nan), zfunc(*xyp.T).filled(np.nan))
        ok = C[:, 2] < ztop - 0.85
        if ok.any():
            yield i, L, origin, u, v, np.c_[T[ok], D[ok], C[ok, 2], C[ok, 3], C[ok, 4]]


def linefit(a):
    """Fit lateral distance as a linear function of along-edge position."""
    t, d = a[:, :2].T
    slopes = np.linspace(-0.12, 0.12, 25)
    h = d[:, None] - t[:, None] * slopes
    # Search a 20 cm strip in 5 cm increments. Count observations, then refit robustly.
    bins = np.floor((h + 1.0) / 0.05).astype(int)
    valid = (bins >= 0) & (bins < 56)
    H = np.bincount(
        (bins + np.arange(len(slopes)) * 56)[valid], minlength=56 * len(slopes)
    ).reshape(-1, 56)
    hsum = H[:, :-3] + H[:, 1:-2] + H[:, 2:-1] + H[:, 3:]
    i, j = np.unravel_index(hsum.argmax(), hsum.shape)
    m, b = slopes[i], (j + 2) * 0.05 - 1.0
    for tol in [0.15, 0.12, 0.105]:
        good = abs(d - m * t - b) < tol
        if good.sum() < 5 or np.ptp(t[good]) < 1.5:
            return None
        m, b = np.linalg.lstsq(
            np.c_[t[good], np.ones(good.sum())], d[good], rcond=None
        )[0]
    return np.array([m, b])


def distributed(inliers, L):
    t, d, z, _, _ = inliers.T
    if len(t) < 12 or np.ptp(t) < max(2.2, 0.52 * L) or np.ptp(z) < 1.4:
        return False
    # Two separate longitudinal sectors must each show vertical spread.
    bins = np.floor((t + L / 2) * 4 / L)
    return (
        sum((bins == k).sum() >= 3 and np.ptp(z[bins == k]) >= 0.85 for k in range(4))
        >= 2
    )


def inspect_edge(a, L):
    if len(a) < 12:
        return
    line = linefit(a)
    if line is None:
        return
    m, b = line
    if abs(m) > 0.118 or b < -0.5 or b > 1.2:
        return
    t, d, z, c, src = a.T
    res = abs(m * t + b - d)
    ok = res <= 0.115
    if not distributed(a[ok], L) or ok.mean() < 0.40:
        return
    if np.median(res[ok]) > 0.063:
        return
    # Confirm independently from two point-source IDs, or alternating spatial bands.
    ids, counts = np.unique(src, return_counts=True)
    ids = ids[np.argsort(-counts)]

    def pair(j, k):
        if min(j.sum(), k.sum()) < 6:
            return None
        m1 = linefit(a[j])
        m2 = linefit(a[k])
        if m1 is None or m2 is None:
            return None
        for part, coef in ((j, m1), (k, m2)):
            use = part & (abs(t * coef[0] + coef[1] - d) < 0.115)
            if (
                use.sum() < 5
                or np.ptp(t[use]) < max(1.8, 0.32 * L)
                or np.ptp(z[use]) < 0.9
            ):
                return None
        diff = abs((m1[0] - m2[0]) * np.array([-0.35 * L, 0.35 * L]) + m1[1] - m2[1])
        return float(diff.max())

    diff = (
        pair(src == ids[0], src == ids[1])
        if len(ids) > 1 and ids[1] != 0 and ids[0] != 0
        else None
    )
    split = "sources"
    if diff is None:
        j = (np.floor((t + L / 2) / 0.65) % 2) == 0
        diff = pair(j, ~j)
        split = "bands"
    if diff is None or diff > 0.16:
        return
    return dict(
        inset_m=b,
        slope=m,
        n_in=len(a[ok]),
        n_test=len(a),
        span_m=np.ptp(t[ok]),
        zspan_m=np.ptp(z[ok]),
        median_m=np.median(res[ok]),
        split=split,
        split_m=diff,
        vegetation=np.mean(np.isin(c[ok], [3, 4, 5])),
        n_sources=len(np.unique(src[ok])),
    )


def shift_lines(poly, selected):
    """Move selected edges to fitted lines and intersect neighbours at corners."""
    p = sh.orient_polygons(poly)
    a = np.array(p.exterior.coords)[:-1]
    e = np.roll(a, -1, axis=0) - a
    L = np.linalg.norm(e, axis=1)
    u = e / L[:, None]
    N = u[:, [1, 0]] * [-1, 1]
    mid = a + e / 2
    B = (mid * N).sum(1)
    for k, r in selected.items():
        N[k] -= u[k] * r["slope"]
        B[k] = mid[k] @ N[k] + r["inset_m"]
    w = a.copy()
    for k in range(len(a)):
        if k not in selected and (k - 1) % len(a) not in selected:
            continue
        M = N[[k - 1, k]]
        if abs(np.linalg.det(M)) < 0.38:
            raise ValueError("corner_angle")
        w[k] = np.linalg.solve(M, B[[k - 1, k]])
    if np.linalg.norm(w - a, axis=1).max() > 1.55:
        raise ValueError("corner_move")
    if (((np.roll(w, -1, axis=0) - w) * u).sum(1) < 0.10).any():
        raise ValueError("short_edge")
    moved = sh.Polygon(w, p.interiors)
    if not moved.is_valid or moved.area < 0.75 * p.area or moved.area >= p.area:
        raise ValueError("invalid_shift")
    if not p.buffer(0.0001, join_style=2).covers(moved):
        raise ValueError("outside_roof")
    return moved


def cut_solid(poly, V, F, nt):
    """Restrict the existing piecewise-linear height field to a smaller plan.
    New vertices inherit exact parent-plane heights. No new roof planes."""
    n = len(V) // 2
    old = V[F[:nt]]
    base = fit(V[n:])
    # Tiny expansion prevents clipping against a coincident edge after quantization.
    inner = poly.buffer(0.00003, join_style=2)
    triangles = sh.polygons(old[:, :, :2])
    full = sh.covers(inner, triangles)
    rest = ~full & sh.intersects(inner, triangles)
    pieces = sh.intersection(triangles[rest], inner)
    polys, parent = sh.get_parts(pieces, return_index=True)
    ok = (sh.get_type_id(polys) == 3) & (sh.area(polys) > 1.0e-10)
    xyz = old[full]
    if ok.any():
        t, owner = sh.get_parts(
            sh.constrained_delaunay_triangles(polys[ok]), return_index=True
        )
        xy = sh.get_coordinates(t).reshape(-1, 4, 2)[:, :3]
        original = old[rest][parent[ok][owner]]
        coeff = np.linalg.solve(
            np.concatenate([original[:, :, :2], np.ones((len(xy), 3, 1))], 2),
            original[:, :, 2:3],
        )
        z = xy @ coeff[:, :2] + coeff[:, 2:]
        xyz = np.vstack([xyz, np.concatenate([xy, z], axis=2)])
    flat = xyz.reshape(-1, 3)
    points, idx, inv = np.unique(
        flat[:, :2].round(5), axis=0, return_index=True, return_inverse=True
    )
    T = inv.reshape(-1, 3)
    if len(T) == 0:
        raise ValueError("empty_clip")
    v, f, vol = solid(poly, points, T, flat[idx, 2], base)
    return v, f, len(T), vol
