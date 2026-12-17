"""Metric coordinates relative to one building throughout. No raster extrusion."""

import numpy as np
from fast import unique_rows
import shapely as sh
from scipy.spatial import cKDTree, Delaunay, QhullError
from itertools import combinations


def design(xy):
    return np.column_stack([xy[:, :2], np.ones(len(xy))])


def fit(xyz):
    return np.linalg.lstsq(design(xyz), xyz[:, 2], rcond=None)[0]


def ground_plane(p, g):
    # Robust local grade over a ring, thinning dense scan overlap.
    region = p.buffer(8, quad_segs=3)
    l, b, r, t = region.bounds
    g = g[(g[:, 0] >= l) & (g[:, 0] <= r) & (g[:, 1] >= b) & (g[:, 1] <= t)]
    ring = sh.contains_xy(region, *g[:, :2].T)
    g = g[ring & ~sh.contains_xy(p.buffer(0.25), g[:, 0], g[:, 1])]
    if len(g) < 20:
        raise ValueError("little_ground")
    _, idx, _, _ = unique_rows(np.floor(g[:, :2] * 2).astype(int))
    g = g[idx]
    if len(g) < 12:
        raise ValueError("few_ground_cells")
    use = np.ones(len(g), bool)
    for _ in range(4):
        a = fit(g[use])
        e = g[:, 2] - design(g) @ a
        use = np.abs(e) < max(0.18, 2.8 * np.median(abs(e)))
    if np.linalg.norm(a[:2]) > 0.7:
        raise ValueError("steep_or_unstable_ground")
    corners = sh.get_coordinates(p)
    return a, np.percentile(abs(e), 90), cKDTree(g[:, :2]).query(corners)[0].max()


def score(A, z, planes, xp):
    if xp is not np:
        from gpu_score import winner

        best = winner(A, z, planes, xp)
        if best is not None:
            return best
    # CPU reference, also used for small jobs and close GPU votes.
    X = np.asarray(A, dtype=np.float32)
    y = np.asarray(z, dtype=np.float32)
    coeff = np.asarray(planes.T, dtype=np.float32)
    s = np.zeros(len(planes), dtype=np.float32)
    for i in range(0, len(X), 4096):
        buf = X[i : i + 4096] @ coeff
        buf -= y[i : i + 4096, None]
        np.abs(buf, out=buf)
        buf /= 0.24
        np.subtract(1, buf, out=buf)
        np.maximum(0, buf, out=buf)
        s += buf.sum(axis=0)
    return int(s.argmax().item())


def facets(points, xp):
    # Reproducible local and global hypotheses. Seek dominant surfaces first.
    rng = np.random.default_rng(17)
    q = points
    if len(q) > 16000:
        q = q[rng.choice(len(q), 16000, replace=False)]
    min_pts = max(16, min(150, int(0.035 * len(q))))
    coefs = []
    for k in range(10):
        if len(q) < min_pts:
            break
        ids = rng.integers(len(q), size=(320, 3))
        seeds, rev = np.unique(ids[:192, 0], return_inverse=True)
        near = cKDTree(q[:, :2]).query(q[seeds, :2], k=min(48, len(q)))[1][rev]
        ids[:192, 1:] = np.take_along_axis(
            near, rng.integers(1, near.shape[1], (192, 2)), axis=1
        )
        u, v, w = q[ids].transpose(1, 0, 2)
        normals = np.cross(v - u, w - u)
        ok = (abs(normals[:, 2]) > 0.14) & (
            np.linalg.norm(normals[:, :2], axis=1) < 1.8 * abs(normals[:, 2])
        )
        if not ok.any():
            break
        ab = -normals[ok, :2] / normals[ok, 2, None]
        planes = np.c_[ab, u[ok, 2] - (ab * u[ok, :2]).sum(axis=1)]
        A = design(q)
        a = planes[score(A, q[:, 2], planes, xp)]
        for threshold in (0.24, 0.18, 0.15):
            good = abs(A @ a - q[:, 2]) < threshold
            if good.sum() < min_pts:
                break
            a = fit(q[good])
        if good.sum() < min_pts:
            break
        if np.linalg.norm(a[:2]) <= 1.8:
            coefs.append(a)
        q = q[abs(A @ a - q[:, 2]) > 0.23]
    if not coefs:
        raise ValueError("no_supported_plane")
    return np.array(coefs)


def simple_model(q, C, p, base):
    # Plane, gable, valley or convex hip. Penalize extra facets.
    A = design(q)
    H = A @ C.T
    corners = design(sh.get_coordinates(p))
    best = 1e9
    result = None

    def consider(indices, sign):
        nonlocal best, result
        v = (H[:, indices] * sign).min(axis=1) * sign
        err = abs(v - q[:, 2])
        loss = np.minimum(err, 0.85).mean() + 0.013 * (len(indices) - 1)
        if loss >= best or np.mean(err < 0.32) < 0.925:
            return
        c = C[list(indices)]
        z = (corners @ c.T * sign).min(axis=1) * sign
        if (
            np.min(z - corners @ base) < 1.0
            or z.min() < np.percentile(q[:, 2], 1) - 1.65
        ):
            return
        # Reject intersections that rise far above measured peaks.
        if z.max() > q[:, 2].max() + 1.4:
            return
        best = loss
        result = (c, sign)

    consider((0,), 1)
    if best < 0.085:
        return result
    for n in range(2, min(4, len(C)) + 1):
        for indices in combinations(range(min(5, len(C))), n):
            if 0 not in indices:
                continue
            consider(indices, 1)
            if n == 2:
                consider(indices, -1)
    # Two intersecting gabled volumes can share one exact roof graph.
    if result is None and len(C) >= 4:
        for j in (1, 2, 3):
            order = [0, j] + [i for i in (1, 2, 3) if i != j]
            c = C[order]
            if c[0, :2] @ c[1, :2] >= 0 or c[2, :2] @ c[3, :2] >= 0:
                continue
            err = abs(envelope(A, c, 0) - q[:, 2])
            loss = np.minimum(err, 0.85).mean() + 0.04
            z = envelope(corners, c, 0)
            if (
                loss < best
                and np.mean(err < 0.32) > 0.925
                and np.min(z - corners @ base) > 1.0
                and z.min() > q[:, 2].min() - 1.25
                and z.max() < q[:, 2].max() + 1.0
            ):
                best = loss
                result = (c, 0)
    return result


def envelope(A, c, sign):
    z = A @ c.T
    if not sign:
        return np.maximum(z[:, :2].min(axis=1), z[:, 2:].min(axis=1))
    return (z * sign).min(axis=1) * sign


def analytic(p, c, sign):
    # Polygonize plane intersections together, so every facet shares ridge nodes.
    lines = [p.boundary]
    r = 2 * np.max(np.abs(p.bounds)) + 5
    for a, b in combinations(c, 2):
        d = a - b
        norm = np.linalg.norm(d[:2])
        if norm < 1e-7 or abs(d[2]) > r * norm:
            continue
        mid = -d[2] * d[:2] / norm**2
        vec = r * np.array([-d[1], d[0]]) / norm
        lines.append(sh.LineString([mid - vec, mid + vec]))
    faces = sh.get_parts(
        sh.polygonize(sh.get_parts(sh.union_all(lines, grid_size=0.001)))
    )
    faces = faces[sh.contains(p, sh.point_on_surface(faces))]
    t = sh.get_parts(sh.constrained_delaunay_triangles(faces))
    tri = sh.get_coordinates(t).reshape(-1, 4, 2)[:, :3]
    xy, idx = np.unique(tri.reshape(-1, 2), axis=0, return_inverse=True)
    return xy, idx.reshape(-1, 3), envelope(design(xy), c, sign)


def triangulate(p, step, ridges):
    # Recover boundary segments before discarding exterior triangles.
    pts = []
    for ring in [p.exterior, *p.interiors]:
        pts.append(np.array(sh.segmentize(ring, step).coords)[:-1])
    x, y, X, Y = p.bounds
    u, v = np.meshgrid(
        np.arange(x + step / 2, X, step), np.arange(y + step / 2, Y, step)
    )
    interior = sh.contains_xy(p.buffer(-step * 0.24), u, v)
    grid = np.c_[u[interior], v[interior]]
    if len(ridges):
        grid = np.vstack([ridges, grid[cKDTree(ridges).query(grid)[0] > 0.35 * step]])
    for _ in range(14):
        xy = np.vstack([*pts, grid])
        T = Delaunay(xy).simplices
        n = len(xy)
        e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        keys = e[:, 0] * n + e[:, 1]
        offset = 0
        fixed = []
        for a in pts:
            i = offset + np.arange(len(a))
            j = np.roll(i, -1)
            missing = ~np.isin(np.minimum(i, j) * n + np.maximum(i, j), keys)
            if missing.any():
                a = np.insert(
                    a,
                    np.flatnonzero(missing) + 1,
                    (xy[i[missing]] + xy[j[missing]]) / 2,
                    axis=0,
                )
            offset += len(i)
            fixed.append(a)
        if offset == sum(map(len, fixed)):
            a, b, c = xy[T].transpose(1, 0, 2)
            d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
                c[:, 0] - a[:, 0]
            )
            T = T[abs(d) > 1e-10]
            mid = xy[T].mean(axis=1)
            return xy, T[sh.contains_xy(p, mid[:, 0], mid[:, 1])]
        pts = fixed
    raise ValueError("boundary_recovery")


def mixed(p, q, c):
    # Complex roof. Blend nearby supported facets, limit distant extrapolation.
    step = max(1.05, np.sqrt(p.area / 22000))
    resid = abs(design(q) @ c.T - q[:, 2, None])
    label = resid.argmin(axis=1)
    keep = resid.min(axis=1) < 0.26
    s = q[keep]
    label = label[keep]
    # Insert sampled plane intersections only when returns on both sides
    # support that breakline. Keep them away from the outline to avoid slivers.
    ridge = []
    h = []
    inner = p.buffer(-0.22)
    trees = [cKDTree(s[label == i, :2]) for i in range(len(c))]
    radius = np.max(np.abs(p.bounds)) * 1.5
    for i, j in combinations(range(len(c)), 2):
        diff = c[i] - c[j]
        length = np.linalg.norm(diff[:2])
        if length < 0.3 or abs(diff[2]) > length * radius:
            continue
        mid = -diff[2] * diff[:2] / length**2
        along = np.array([-diff[1], diff[0]]) / length
        r = mid + np.arange(-radius, radius, step * 0.88)[:, None] * along
        r = r[sh.contains_xy(inner, *r.T)]
        if not len(r):
            continue
        valid = np.ones(len(r), bool)
        for k in [i, j]:
            d, _ = trees[k].query(r, k=4)
            valid &= d[:, -1] < 1.1
        if valid.any():
            ridge.extend(r[valid])
            h.extend(design(r[valid]) @ c[i])
    ridge = np.asarray(ridge)
    h = np.asarray(h)
    if len(ridge) > 0:
        pairs = cKDTree(ridge).query_pairs(0.32, output_type="ndarray")
        accept = np.ones(len(ridge), bool)
        accept[pairs[:, 1]] = False
        ridge = ridge[accept]
        h = h[accept]
    xy, T = triangulate(p, step, ridge)
    dist, ids = cKDTree(s[:, :2]).query(xy, k=min(18, len(s)))
    votes = label[ids]
    w = 1 / (0.20 + dist**2)
    w /= w.sum(axis=1, keepdims=True)
    pred = np.take_along_axis(design(xy) @ c.T, votes, axis=1)
    z = np.sum(w * np.clip(pred, s[ids, 2] - 1.6, s[ids, 2] + 1.6), axis=1)
    if len(ridge):
        distance, nearest = cKDTree(xy).query(ridge)
        z[nearest[distance < 1e-5]] = h[distance < 1e-5]
    return xy, T, z


def solid(p, xy, T, z, base):
    # A single continuous top graph, its grade graph and every open boundary.
    xy = np.round(xy, 5)
    ground = np.round(design(xy) @ base, 5)
    z = np.round(z, 5)
    h = z - ground
    if not np.isfinite(h).all() or h.min() < 0.6:
        raise ValueError("invalid_clearance")
    a, b, c = xy[T].transpose(1, 0, 2)
    twice = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
        c[:, 0] - a[:, 0]
    )
    T = T.copy()
    T[twice < 0] = T[twice < 0, ::-1]
    area = abs(twice) / 2
    if (
        not len(T)
        or area.min() < 1e-10
        or abs(area.sum() - p.area) > max(0.03, 0.0005 * p.area)
    ):
        raise ValueError("area_mismatch")
    edges = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    _, first, _, count = unique_rows(np.sort(edges, axis=1))
    i, j = edges[first[count == 1]].T
    if len(np.unique(i)) != len(i) or len(xy) - len(first) + len(T) != 1 - len(
        p.interiors
    ):
        raise ValueError("bad_topology")
    if abs(np.linalg.norm(xy[i] - xy[j], axis=1).sum() - p.length) > 0.05:
        raise ValueError("perimeter_mismatch")
    n = len(xy)
    F = np.vstack([T, T[:, ::-1] + n, np.c_[j, i, i + n], np.c_[j, i + n, j + n]])
    V = np.vstack([np.c_[xy, z], np.c_[xy, ground]])
    u = F.ravel()
    v = np.roll(F, -1, axis=1).ravel()
    forward = np.sort(u * (2 * n) + v)
    if (np.diff(forward) == 0).any() or not np.array_equal(
        forward, np.sort(v * (2 * n) + u)
    ):
        raise ValueError("open_or_nonmanifold")
    vol = float(area @ h[T].mean(axis=1))
    A, B, C = V[F].transpose(1, 0, 2)
    signed = np.einsum("ij,ij->", A, np.cross(B, C)) / 6
    if not np.isclose(vol, signed, atol=1e-5, rtol=1e-7):
        raise ValueError("volume_mismatch")
    return V, F, vol


def predict(V, F, nt, xy):
    from matplotlib.tri import Triangulation, LinearTriInterpolator

    top = V[: len(V) // 2]
    tin = Triangulation(*top[:, :2].T, triangles=F[:nt])
    return LinearTriInterpolator(tin, top[:, 2])(*xy[:, :2].T).filled(np.nan)


def coupled_hip(q, p, base):
    """Fit all four inward-facing slopes at once with a shared pitch and
    azimuth correction. Estimate separate eave heights and require actual
    measurements on every side. This is particularly useful for hidden peaks."""
    rect = sh.orient_polygons(p.minimum_rotated_rectangle)
    if p.area / rect.area < 0.83 or len(p.interiors) or len(q) < 90 or p.area > 600:
        return
    corners = np.array(rect.exterior.coords)[:-1]
    edge = np.roll(corners, -1, axis=0) - corners
    L = np.linalg.norm(edge, axis=1)
    if L.min() < 3.0 or L.max() / L.min() > 3.5:
        return
    dirs = edge / L[:, None]
    inward = dirs[:, [1, 0]] * [-1, 1]
    centers = corners + edge * 0.5
    D = q[:, :2] @ inward.T - (inward * centers).sum(1)
    U = q[:, :2] @ dirs.T - (dirs * centers).sum(1)
    y = q[:, 2]
    A = np.column_stack([D.min(1), np.ones(len(y))])
    guess = np.linalg.lstsq(A, y, rcond=None)[0]
    if not 0.13 < guess[0] < 1.55:
        return
    if np.median(abs(y - A @ guess)) > 0.32:
        return
    active = D.argmin(1)
    idx = np.arange(len(q))
    w = np.ones(len(q))
    for _ in range(7):
        X = np.column_stack((D[idx, active], U[idx, active], np.eye(4)[active]))
        pars = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        slope, twist = pars[:2]
        if not 0.13 < slope < 1.55 or abs(twist) > 0.20 * slope:
            return
        z = D * slope + U * twist + pars[2:]
        active = z.argmin(1)
        err = abs(z.min(1) - y)
        w = 1 / np.sqrt(1 + (err / 0.11) ** 2)
    if (
        np.ptp(pars[2:]) > 1.4
        or np.quantile(err, 0.90) > 0.16
        or np.median(err) > 0.075
    ):
        return
    for i in range(4):
        ok = (active == i) & (err < 0.16)
        if ok.sum() < 12 or np.ptp(U[ok, i]) < 1.25 or np.ptp(D[ok, i]) < 0.33:
            return
    ab = slope * inward + twist * dirs
    C = np.c_[ab, pars[2:] - (centers * ab).sum(1)]
    ext = design(sh.get_coordinates(p))
    if np.min((ext @ C.T).min(1) - ext @ base) < 1:
        return
    return C, 1


def reconstruct(p, cloud, xp=np, hide=None, shared_grade=None):
    """Columns x,y,z,class. Returns vertices, faces, roof triangle count and metrics."""
    base, grade_err, ground_gap = (
        shared_grade
        if shared_grade is not None
        else ground_plane(p, cloud[cloud[:, 3] == 2, :3])
    )
    inside = cloud[:, 3] == 6
    inside[inside] = sh.contains_xy(p.buffer(-0.22), *cloud[inside, :2].T)
    if hide is not None:
        inside &= ~hide
    roof = cloud[inside & (cloud[:, 3] == 6), :3]
    roof = roof[roof[:, 2] - design(roof) @ base > 1.45]
    if len(roof) < 25:
        raise ValueError("little_class6")
    # Isolated and tall canopy mislabels tend to lack neighboring returns at similar Z.
    tree = cKDTree(roof)
    roof = roof[tree.query(roof, k=5)[0][:, -1] < 1.6]
    if len(roof) < 25:
        raise ValueError("isolated_returns")
    c = facets(roof, xp)
    model = simple_model(roof, c, p, base)
    coupled = False
    if not model or len(model[0]) != 4 or model[1] == 0:
        prior = coupled_hip(roof, p, base)
        if prior is not None:

            def loss(m):
                err = abs(envelope(design(roof), *m) - roof[:, 2])
                return np.minimum(err, 0.65).mean()

            if not model or loss(prior) + 0.008 < loss(model):
                model = prior
                coupled = True
    flags = []
    if model:
        planes, sign = model
        try:
            xy, t, z = analytic(p, planes, sign)
            V, F, vol = solid(p, xy, t, z, base)
            method = {
                1: "plane",
                2: "gable" if sign == 1 else "valley",
                3: "hip3",
                4: "hip4" if sign else "cross_gable",
            }[len(planes)]
        except (ValueError, sh.errors.GEOSException):
            model = None
    baseline = {}
    if not model:
        xy, t, z = mixed(p, roof, c)
        V, F, vol = solid(p, xy, t, z, base)
        method = "mixed_TIN"
        flags.append("complex")
    nt = len(t)
    if method == "mixed_TIN":
        from architecture import refine

        baseline = dict(previous_nt=nt, previous_m3=vol)
        upgrade = refine(p, roof, c, base, V, F, nt, vol)
        if upgrade is not None:
            V, F, nt, vol, method = upgrade
            z = V[: len(V) // 2, 2]
    err = np.abs(predict(V, F, nt, roof) - roof[:, 2])
    if not np.isfinite(err).all():
        raise ValueError("invalid_roof_domain")
    measured = roof[err < 0.4]
    # Evaluate sampled area independently of raw point counts and flightline overlap.
    x, y, X, Y = p.bounds
    step = max(0.65, np.sqrt(p.area / 40000))
    u, v = np.meshgrid(
        np.arange(x + step / 2, X, step), np.arange(y + step / 2, Y, step)
    )
    test = sh.contains_xy(p, u, v)
    if not test.any() or len(measured) < 20:
        raise ValueError("little_support")
    dist = cKDTree(measured[:, :2]).query(np.c_[u[test], v[test]])[0]
    coverage = float(np.mean(dist <= 1.0))
    if coverage < 0.32:
        raise ValueError("sparse_support")
    if coverage < 0.8:
        flags.append("sparse")
    if dist.max() > 3:
        flags.append("gap")
    if grade_err > 0.40 or ground_gap > 7:
        flags.append("grade")
    if np.percentile(err, 90) > 0.5:
        flags.append("residual")
    if method == "plane" and coverage < 0.9:
        flags.append("check_plane")
    if vol / p.area < 1.8:
        flags.append("low")
    if z.max() > np.percentile(roof[:, 2], 99.5) + 1.5:
        flags.append("peak")
    n = len(V) // 2
    return (
        V,
        F,
        nt,
        dict(
            **baseline,
            roof_nt=nt,
            method=method,
            coupled_hip=int(coupled and method == "hip4"),
            area_m2=p.area,
            volume_m3=vol,
            mean_h_m=vol / p.area,
            max_h_m=max(V[:n, 2] - V[n:, 2]),
            roof_z_m=max(V[:, 2]),
            grade_z_m=base[2],
            n_roof=len(roof),
            support=coverage,
            gap_m=dist.max(),
            fit_med_m=np.median(err),
            fit_p90_m=np.percentile(err, 90),
            grade_p90_m=grade_err,
            ground_gap_m=ground_gap,
            status="REVIEW" if flags else "SCREENED",
            flags="|".join(flags),
        ),
    )


def inset_volume(p, V, F, n, offset):
    """Integrate linear height over a hypothetically inset wall polygon."""
    interior = p.buffer(-offset, join_style="mitre")
    if interior.is_empty:
        return 0.0
    top = V[: len(V) // 2]
    h = top[:, 2] - V[len(top) :, 2]
    tri = F[:n]
    xy = top[tri, :2]
    cuts = sh.intersection(sh.polygons(xy), interior)
    valid = sh.area(cuts) > 1e-12
    if not valid.any():
        return 0.0
    # Each triangle's height is affine, so its mean on any cut is the
    # height at the area centroid (including multipart cuts).
    centers = sh.get_coordinates(sh.centroid(cuts[valid]))
    mats = np.concatenate([xy[valid], np.ones((valid.sum(), 3, 1))], axis=2)
    coeff = np.linalg.solve(mats, h[tri[valid], None])[:, :, 0]
    return float(sh.area(cuts[valid]) @ np.sum(coeff * design(centers), axis=1))
