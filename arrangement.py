"""Joint pitch fit and a single continuous plane arrangement for a linked roof."""

from itertools import combinations
import numpy as np
import shapely as sh
from shapely.affinity import translate
from matplotlib.tri import Triangulation, LinearTriInterpolator
from partition import graph_plan, validate, walls
from roofs import design, fit
from regularize import estimate
from reassemble import join


def evaluate(C, groups, sign, xy):
    z = sign * (design(xy) @ C.T)
    selected = np.array([z[:, g].min(axis=1) for g in groups]).max(axis=0)
    return sign * selected, np.abs(z - selected[:, None]).argmin(1)


def search(C, q):
    """Search roofs made from intersections of planes, including crossing ridges."""
    sample = q[np.linspace(0, len(q) - 1, min(len(q), 900), dtype=int)]
    H = design(sample) @ C.T
    height = sample[:, 2]
    groups = [
        g
        for size in range(1, min(4, len(C)) + 1)
        for g in combinations(range(len(C)), size)
    ]
    penalty = np.array([0.003 * len(g) for g in groups])
    best = None
    for sign in (1, -1):
        z = sign * H
        choices = np.array([z[:, g].min(1) for g in groups])
        current = np.full(len(z), -np.inf)
        chosen = []
        for k in range(4):
            pred = np.maximum(choices, current)
            error = np.abs(pred - sign * height)
            score = np.minimum(error, 0.75).mean(1) + penalty
            ix = score.argmin()
            if groups[ix] in chosen:
                break
            current = pred[ix]
            chosen.append(groups[ix])
            cost = score[ix] + 0.005 * k + 0.002 * len(set(sum(chosen, ())))
            if best is None or cost < best[0]:
                best = (cost, chosen.copy(), sign)
    return best[1:]


def constrain(C, q, labels):
    """Jointly estimate a common rise/run and individual intercepts on aligned faces."""
    C = C.copy()
    mag = np.linalg.norm(C[:, :2], axis=1)
    angle = np.arctan2(C[:, 1], C[:, 0])
    unused = set(range(len(C)))
    shared = 0
    for i in range(len(C)):
        if i not in unused or mag[i] < 0.14:
            continue
        group = [
            j
            for j in sorted(unused)
            if abs(mag[i] - mag[j]) < 0.085
            and np.cos(4 * (angle[i] - angle[j])) > np.cos(np.radians(24))
            and (labels == j).sum() >= 16
        ]
        if len(group) < 2:
            continue
        mask = np.isin(labels, group)
        who = labels[mask]
        g = q[mask]
        axis = np.angle(np.exp(4j * angle[who]).mean()) / 4
        az = axis + np.rint((angle[group] - axis) / (np.pi / 2)) * np.pi / 2
        normals = np.c_[np.cos(az), np.sin(az)]
        indicator = (who[:, None] == group).astype(float)
        projection = (g[:, :2] * (indicator @ normals)).sum(1)
        pars = estimate(np.c_[projection, indicator], g[:, 2])
        proposed = np.c_[pars[0] * normals, pars[1:]]
        old = (design(g) * C[who]).sum(1)
        new = projection * pars[0] + indicator @ pars[1:]

        def error(h):
            return np.minimum(abs(h - g[:, 2]), 0.35).mean()

        if 0.12 < pars[0] < 1.8 and error(new) <= error(old) + 0.009:
            C[group] = proposed
            unused.difference_update(group)
            shared += len(group)
    return C, shared


def solve(q, seed):
    """Use survey planes only as initial hypotheses. Reassign samples after each fit."""
    A = design(q)
    init = []
    for b in seed[:8]:
        good = abs(A @ b - q[:, 2]) < 0.19
        if good.sum() >= 14:
            trial = estimate(A[good], q[good, 2])
            if np.linalg.norm(trial[:2] - b[:2]) < 0.13:
                init.append(trial)
    if not init:
        raise ValueError("no_planes")
    C = np.array(init)
    groups, sign = search(C, q)
    for _ in range(4):
        y, labels = evaluate(C, groups, sign, q)
        for i in np.unique(labels):
            ok = (labels == i) & (abs(q[:, 2] - y) < 0.29)
            if ok.sum() < 12:
                continue
            trial = estimate(A[ok], q[ok, 2])
            if np.linalg.norm(trial[:2] - C[i, :2]) < 0.09:
                C[i] = trial
    C, shared = constrain(C, q, labels)
    return C, groups, sign, shared


def regions(p, C, groups, sign):
    lines = [p.boundary]
    radius = 2 * np.max(np.abs(p.bounds)) + 5
    for i, j in combinations(sorted(set(sum(groups, ()))), 2):
        d = C[i] - C[j]
        scale = np.linalg.norm(d[:2])
        if scale < 1e-6 or abs(d[2]) > radius * scale:
            continue
        delta = np.array([-d[1], d[0]]) * radius / scale
        mid = -d[2] * d[:2] / scale**2
        lines.append(sh.LineString([mid - delta, mid + delta]))
    cells = sh.get_parts(
        sh.polygonize(sh.get_parts(sh.union_all(lines, grid_size=1e-7)))
    )
    cells = cells[sh.contains(p, sh.point_on_surface(cells))]
    if not len(cells):
        raise ValueError("empty_arrangement")
    _, idx = evaluate(C, groups, sign, sh.get_coordinates(sh.point_on_surface(cells)))
    return {int(i): sh.coverage_union_all(cells[idx == i]) for i in np.unique(idx)}


def sample_top(it, xy, origin):
    f = it["f"][: it["nt"]]
    ids, rev = np.unique(f.ravel(), return_inverse=True)
    v = it["v"][ids]
    tin = Triangulation(*(v[:, :2] - origin).T, triangles=rev.reshape(-1, 3))
    return LinearTriInterpolator(tin, v[:, 2])(*xy.T).filled(np.nan)


def build_host(item, caps, p, origin, C, groups, sign, faces):
    """Node all roof cuts once. Mirror each new interface exactly into its cap."""
    start = np.r_[origin, 0.0]
    revised = []
    tiles = []
    for cap in caps:
        plan = translate(cap["plan"], *(-origin))
        key = next(
            (j for j, poly in faces.items() if poly.contains_properly(plan)), None
        )
        if key is None:
            raise ValueError("cap_crosses_crease")
        faces[key] = faces[key].difference(plan)
        v = cap["v"].copy()
        m = len(v) // 2
        v[m:, 2] = np.round(design(v[m:, :2] - origin) @ C[key], 7)
        rise = v[:m, 2] - v[m:, 2]
        if rise.min() < 0.025:
            raise ValueError("cap_clearance")
        vcap = validate(v, cap["f"])
        if abs(vcap / cap["vol"] - 1) > 0.4:
            raise ValueError("cap_budget")
        revised.append(dict(cap, v=v, vol=vcap, height=rise.max()))
        tiles.append(v[cap["f"][: cap["nt"]], :2] - origin)
    for j, poly in faces.items():
        tri = sh.orient_polygons(sh.constrained_delaunay_triangles(poly))
        coords = sh.get_coordinates(tri).reshape(-1, 4, 2)[:, :3]
        pts = coords.reshape(-1, 2)
        expected = evaluate(C, groups, sign, pts)[0]
        if np.max(abs(expected - design(pts) @ C[j])) > 1e-5:
            raise ValueError("crease_mismatch")
        tiles.append(coords)
    xy, idx = np.unique(
        np.round(np.vstack(tiles).reshape(-1, 2), 7), axis=0, return_inverse=True
    )
    t = idx.reshape(-1, 3)
    roof = evaluate(C, groups, sign, xy)[0]
    old = item["v"] - start
    # Existing v5 host need not have paired vertex indexing. Downward faces are grade.
    tri = old[item["f"]]
    a, b, c = tri.transpose(1, 0, 2)
    grade = np.cross(b - a, c - a)[:, 2] < -1.0e-10
    floor = fit(tri[grade].reshape(-1, 3))
    lower = design(xy) @ floor
    if np.min(roof - lower) < 0.6:
        raise ValueError("clearance")
    n = len(xy)
    v = np.round(np.vstack([np.c_[xy, roof], np.c_[xy, lower]]) + start, 7)
    f = np.vstack([t, t[:, ::-1] + n, walls(t, n)])
    vol = validate(v, f)
    if graph_plan(v, t).symmetric_difference(item["plan"]).area > 0.0001:
        raise ValueError("outline")
    return [dict(item, v=v, f=f, nt=len(t), vol=vol, evidence="ARRANGEMENT"), *revised]


def selective(parts, q, train, gate, audit, C, origin, row):
    """Constrain a shared mesh to plane intersections. Keep unsupported triangles and cap interfaces."""
    from scipy.spatial import cKDTree
    from partition import boundary

    host = parts[0]
    ids, rev = np.unique(host["f"][: host["nt"]].ravel(), return_inverse=True)
    t = rev.reshape(-1, 3)
    old = host["v"][ids].copy()
    old[:, :2] -= origin
    v = old.copy()
    xy = v[:, :2]

    def area2(x):
        a, b, c = x[t].transpose(1, 0, 2)
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )

    area = area2(xy)
    if area.min() <= 1e-10:
        raise ValueError("thin_source")
    frozen = np.zeros(len(v), bool)
    for cap in parts[1:]:
        frozen |= sh.intersects_xy(
            translate(cap["plan"], *(-origin)).buffer(0.00001), *xy.T
        )
    locked = frozen.copy()
    locked[boundary(t).ravel()] = True
    s = q[train]
    dist, ix = cKDTree(s[:, :2]).query(xy, k=22)
    residual = abs(design(s) @ C.T - s[:, 2, None])
    votes = ((residual[ix] < 0.155) & (dist[:, :, None] < 1.55)).sum(1)
    cost = abs(design(xy) @ C.T - v[:, 2, None])
    ok = (cost < 0.175) & (votes >= 7) & (~frozen[:, None])
    best = np.argmin(np.where(ok, cost - 0.005 * votes, np.inf), 1)
    mask = ok.any(1)
    v[mask, 2] = (design(xy[mask]) * C[best[mask]]).sum(1)
    # Orthogonal projection to the actual intersection of each pair in plan.
    # A vertex can move only once, and never across an incident face.
    merit = np.full(len(v), np.inf)
    for i, j in combinations(range(len(C)), 2):
        d = C[i] - C[j]
        scale = np.linalg.norm(d[:2])
        if scale < 0.28:
            continue
        offset = (design(old) @ d) / scale
        allowed = (
            (~locked) & (abs(offset) < 0.20) & (votes[:, i] >= 5) & (votes[:, j] >= 5)
        )
        if not allowed.any():
            continue
        x = old[:, :2] - offset[:, None] * d[:2] / scale
        z = design(x) @ C[i]
        shift = abs(z - old[:, 2])
        score = abs(offset) + shift
        use = allowed & (shift < 0.20) & (score < merit)
        v[use] = np.c_[x[use], z[use]]
        merit[use] = score[use]
    # Reject local folds and near collapses. Retain the original geometry there.
    for _ in range(6):
        bad = area2(xy) < 0.22 * area
        if not bad.any():
            break
        v[t[bad]] = old[t[bad]]
    else:
        raise ValueError("fold")
    if np.min(area2(xy)) <= 0:
        raise ValueError("fold")

    # Score the fraction of roof plan area exactly on a supported common plane.
    def patches(x):
        diff = abs(design(x) @ C.T - x[:, 2, None])
        flat = diff[t].max(1) < 1e-5
        labels = np.where(flat.any(1), flat.argmax(1), -1)
        labels[frozen[t].all(1)] = -1
        edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        k = edges[:, 0] * len(x) + edges[:, 1]
        seq = k.argsort()
        pos = np.flatnonzero(np.diff(k[seq]) == 0)
        first = seq[pos]
        l = labels[first % len(t)]
        r = labels[seq[pos + 1] % len(t)]
        sharp = (
            (l >= 0) & (r >= 0) & (np.linalg.norm(C[l, :2] - C[r, :2], axis=1) > 0.28)
        )
        i, j = edges[first[sharp]].T
        length = np.linalg.norm(x[i, :2] - x[j, :2], axis=1).sum()
        return float(area2(x[:, :2])[labels >= 0].sum() / area.sum()), length, labels

    was, length, _ = patches(old)
    now, new_length, labels = patches(v)
    row.update(
        flat_before=was,
        flat_after=now,
        crease_before=length,
        crease_after=new_length,
        faces=len(np.unique(labels[labels >= 0])),
    )
    if now - was < 0.04 and new_length - length < 1.5:
        raise ValueError("small_gain")
    if now < was or new_length + 0.05 < length:
        raise ValueError("lost_crease")
    if not (labels >= 0).any():
        raise ValueError("unsupported")
    # Collapse only interiors on one plane. Preserve all border coordinates.
    chunks = [t[labels < 0]]
    for i in np.unique(labels[labels >= 0]):
        tri = t[labels == i]
        if len(tri) < 3:
            chunks.append(tri)
            continue
        merged = sh.coverage_union_all(sh.polygons(xy[tri]))
        block = sh.orient_polygons(sh.constrained_delaunay_triangles(merged))
        pts = sh.get_coordinates(block).reshape(-1, 4, 2)[:, :3].reshape(-1, 2)
        distance, index = cKDTree(xy).query(pts)
        if not len(index) or distance.max() > 1e-8:
            raise ValueError("remesh")
        chunks.append(index.reshape(-1, 3))
    T = np.vstack(chunks)
    V = host["v"].copy()
    V[ids] = np.round(v + np.r_[origin, 0.0], 7)
    F = np.vstack([ids[T], host["f"][host["nt"] :]])
    # Existing lower faces have their own indexing, including all mirrored caps.
    used, inverse = np.unique(F.ravel(), return_inverse=True)
    V, F = V[used], inverse.reshape(-1, 3)
    volume = validate(V, F)
    out = dict(host, v=V, f=F, nt=len(T), vol=volume, evidence="JOINT")
    if graph_plan(V, F[: len(T)]).symmetric_difference(host["plan"]).area > 0.0001:
        raise ValueError("outline")
    before = abs(sample_top(host, q[:, :2], origin) - q[:, 2])
    after = abs(sample_top(out, q[:, :2], origin) - q[:, 2])
    if not np.isfinite(before + after).all():
        raise ValueError("interpolation")
    row.update(new_n=len(T), old_n=host["nt"])
    for name, m in [("train", train), ("gate", gate), ("audit", audit)]:
        row[name] = int(m.sum())
        row[name + "_old"] = before[m].mean()
        row[name + "_new"] = after[m].mean()
    for m in (train, gate):
        if (
            after[m].mean() > before[m].mean()
            or np.quantile(after[m], 0.9) > np.quantile(before[m], 0.9) + 0.015
            or (after[m] > 0.45).mean() > (before[m] > 0.45).mean() + 0.007
        ):
            raise ValueError("error_gate")
    return [out, *parts[1:]]


def attempt(parts, cloud, meta, row):
    if len([i for i in parts if i["kind"] != "RAISED"]) != 1:
        raise ValueError("multiple_sections")
    host = parts[0]
    caps = parts[1:]
    full_allowed = all(c["evidence"] in ("GABLE", "LEVEL", "MONOPITCH") for c in caps)
    if host.get("proposal") is None or host["nt"] < 18:
        raise ValueError("simple_or_sparse")
    origin = np.floor(host["v"][:, :2].min(0))
    p = translate(host["plan"], *(-origin))
    q = cloud[cloud[:, 3] == 6, :3]
    q = q[sh.contains_xy(host["plan"].buffer(-0.18), *q[:, :2].T)]
    q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
    # Follow the pilot 5 split. Do not use audit cells in fitting or acceptance.
    ij = np.floor(q[:, :2] * 2).astype(np.int64)
    block = (ij[:, 0] + 3 * ij[:, 1]) % 6
    q[:, :2] -= origin
    outside = np.ones(len(q), bool)
    for cap in caps:
        outside &= ~sh.contains_xy(
            translate(cap["plan"], *(-origin)).buffer(0.06), *q[:, :2].T
        )
    train = (block >= 2) & outside
    gate = (block == 1) & outside
    audit = (block == 0) & outside
    if train.sum() < 70 or min(gate.sum(), audit.sum()) < 20:
        raise ValueError("sparse")
    C, groups, sign, shared = solve(q[train], host["proposal"])
    row.update(old_n=host["nt"], shared=shared, caps=len(caps))
    try:
        if not full_allowed:
            raise ValueError("unresolved_feature")
        z, labels = evaluate(C, groups, sign, q)
        before = abs(sample_top(host, q[:, :2], origin) - q[:, 2])
        after = abs(z - q[:, 2])
        if not np.isfinite(before + after).all():
            raise ValueError("interpolation")

        for name, mask in [("train", train), ("gate", gate), ("audit", audit)]:
            row[name] = int(mask.sum())
            row[name + "_old"] = before[mask].mean()
            row[name + "_new"] = after[mask].mean()
        for mask in (train, gate):
            if (
                after[mask].mean() > before[mask].mean() + 0.002
                or np.quantile(after[mask], 0.9)
                > np.quantile(before[mask], 0.9) + 0.025
                or (after[mask] > 0.45).mean() > (before[mask] > 0.45).mean() + 0.007
            ):
                raise ValueError("error_gate")
            if ((before[mask] < 0.22) & (after[mask] > 0.62)).mean() > 0.004:
                raise ValueError("lost_detail")
        vertices = host["v"][np.unique(host["f"][: host["nt"]])]
        displacement = abs(
            evaluate(C, groups, sign, vertices[:, :2] - origin)[0] - vertices[:, 2]
        )
        if np.quantile(displacement, 0.95) > 0.35 or displacement.max() > 0.9:
            raise ValueError("displacement")
        facets = regions(p, C, groups, sign)
        for j in facets:
            if ((labels == j) & train & (after < 0.2)).sum() < 12:
                raise ValueError("weak_face")
        row["faces"] = len(facets)
        new = build_host(host, caps, p, origin, C, groups, sign, facets)
        row["new_n"] = new[0]["nt"]
        # Pitch agreement can improve without fewer triangles. Count only real
        # changes on well-supported, common-pitch faces with stable height error.
        pitches = np.degrees(np.arctan(np.linalg.norm(C[list(facets), :2], axis=1)))
        a, b, c = host["v"][host["f"][: host["nt"]]].transpose(1, 0, 2)
        normal = np.cross(b - a, c - a)
        pitch = np.degrees(
            np.arctan2(np.linalg.norm(normal[:, :2], axis=1), normal[:, 2])
        )
        order = pitch.argsort()
        dist = np.cumsum(normal[order, 2])
        old_spread = np.ptp(
            pitch[order[np.searchsorted(dist, [0.05 * dist[-1], 0.95 * dist[-1]])]]
        )
        row.update(pitch_spread_old=old_spread, pitch_spread_new=np.ptp(pitches))
        matched = (
            len(facets) >= 2
            and shared >= len(facets)
            and np.ptp(pitches) < 0.01
            and old_spread > 0.2
            and row["new_n"] <= row["old_n"] + 12
            and row["gate_new"] <= row["gate_old"]
            and row["train_new"] <= row["train_old"]
        )
        if not matched and row["new_n"] > 0.76 * row["old_n"]:
            raise ValueError("small_gain")
        row["strategy"] = "full"
    except (ValueError, RuntimeError, sh.errors.GEOSException) as exc:
        row.update(full_reason=str(exc)[:70], strategy="selective")
        # Keep all survey-supported faces available even outside the simple envelope.
        new = selective(parts, q, train, gate, audit, C, origin, row)
    V, T, digest, pairs = join([(i["v"], i["f"]) for i in new])
    volume = validate(V, T)
    if (
        pairs != sum(c["nt"] for c in caps)
        or abs(volume - sum(i["vol"] for i in new)) > 1e-5
    ):
        raise ValueError("interface")
    row.update(
        old_m3=meta["TOTAL_M3"], new_m3=volume, delta_m3=volume - meta["TOTAL_M3"]
    )
    if (
        abs(volume / meta["TOTAL_M3"] - 1) > 0.01
        or abs(volume / row["baseline_m3"] - 1) > 0.01
    ):
        raise ValueError("volume_gate")
    parts[:] = new
    meta.update(SHELL_HASH=digest, TOTAL_M3=volume)
    return V, T


def arrange(parts, cloud, meta, v, f, baseline):
    row = dict(PARENT_ID=meta["PARENT_ID"], baseline_m3=baseline)
    try:
        v, f = attempt(parts, cloud, meta, row)
        row["decision"] = "accepted"
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as exc:
        row["decision"] = str(exc)[:120]
    return v, f, row
