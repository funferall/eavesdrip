"""Conservative roof detailing on existing supported islands. All dimensions in metres."""

import numpy as np
import shapely as sh
from partition import validate, walls, graph_plan
from fast import unique_rows
from reassemble import join
from roofs import design, fit


def estimate(A, z):
    w = np.ones(len(z))
    for i in range(6):
        b = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
        w = 1 / np.sqrt(1 + np.square((z - A @ b) / 0.115))
    return b


def frame(u):
    a = u / np.linalg.norm(u)
    return np.array([a, [-a[1], a[0]]]).T


def profile(x, b, r):
    return design(x) @ b[:3] + (b[3] * abs(x[:, 0] - r) if r is not None else 0)


def template(x, y):
    A = design(x)
    b = estimate(A, y)
    yield b, None
    low, high = np.percentile(x[:, 0], [4, 96])
    if high - low < 1.05:
        return
    for r in np.linspace(low * 0.7 + high * 0.3, low * 0.3 + high * 0.7, 7):
        if min(sum(x[:, 0] < r), sum(x[:, 0] > r)) < 7:
            continue
        coef = estimate(np.c_[A, abs(x[:, 0] - r)], y)
        if 0.15 + abs(coef[0]) < -coef[3] < 1.65 - abs(coef[0]) and abs(coef[1]) < 0.34:
            yield coef, r


def options(q, outer, origin, base):
    d = q[:, :2] - origin
    high = q[:, 2] - design(d) @ base > 0.235
    if high.sum() < 20:
        return
    axes = []
    if np.linalg.norm(base[:2]) > 0.12:
        axes.append(frame(np.array([base[1], -base[0]])))
    box = sh.minimum_rotated_rectangle(sh.MultiPoint(d[high]))
    if box.geom_type != "Polygon":
        return
    axes.extend(frame(e) for e in np.diff(np.array(box.exterior.coords), axis=0)[:2])
    floor = design(d) @ base
    for U in axes:
        xy = d @ U
        for b, r in template(xy[high], q[high, 2]):
            if np.linalg.norm(b[:2]) > 1.25:
                continue
            pred = profile(xy, b, r)
            ok = high & (abs(pred - q[:, 2]) < 0.23)
            if ok.sum() < max(18, 0.66 * high.sum()):
                continue
            low, hi = np.percentile(xy[ok], [1, 99], axis=0)
            for scale in [1.09, 1, 0.93, 0.85, 0.77]:
                a, c = (low + hi) / 2 - (hi - low) * scale / 2, (low + hi) / 2 + (
                    hi - low
                ) * scale / 2
                if (c - a).min() < 0.85:
                    continue
                x0, y0 = a
                x1, y1 = c
                corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
                if r is not None:
                    if min(r - x0, x1 - r) < 0.36:
                        continue
                    corners = np.vstack([corners, [[r, y0], [r, y1]]])
                    tri = np.array([[0, 4, 5], [0, 5, 3], [4, 1, 2], [4, 2, 5]])
                else:
                    tri = np.array([[0, 1, 2], [0, 2, 3]])
                z = profile(corners, b, r)
                world = np.round(origin + corners @ U.T, 7)
                h = design(world - origin) @ base
                if (z - h).min() < 0.04 or (z - h).max() > 5:
                    continue
                plan = sh.Polygon(world[[0, 4, 1, 2, 5, 3]] if r is not None else world)
                if plan.area < max(
                    0.22 * outer.area, 1.25
                ) or not outer.contains_properly(plan):
                    continue
                inside = ((xy >= a) & (xy <= c)).all(1)
                support = inside & ok
                if support.sum() < 0.69 * high.sum():
                    continue
                if (
                    r is not None
                    and min(
                        sum(support & (xy[:, 0] < r)), sum(support & (xy[:, 0] > r))
                    )
                    < 6
                ):
                    continue
                err = np.abs(np.where(inside, pred, floor) - q[:, 2])
                score = (
                    np.minimum(err, 0.75).mean()
                    + 0.2 * err.mean()
                    + 0.016 * (r is not None)
                )
                yield score, plan, world, z, h, tri, b, r, U


def model(cap, q, log):
    from matplotlib.tri import Triangulation, LinearTriInterpolator

    v, f, n = cap["v"], cap["f"], cap["nt"]
    outer = graph_plan(v, f[:n])
    origin = v[:, :2].mean(0)
    lower = v[np.unique(f[n:])] - np.r_[origin, 0]
    base = fit(lower)
    if max(abs(design(lower) @ base - lower[:, 2])) > 1e-5:
        return "nonplanar_base"
    q = q[sh.contains_xy(outer, *q[:, :2].T)]
    q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
    ij = np.floor(q[:, :2] * 2).astype(np.int64)
    block = (ij[:, 0] + 3 * ij[:, 1]) % 6
    train = block >= 2
    gate = block == 1
    audit = block == 0
    log.update(
        train=int(train.sum()),
        gate=int(gate.sum()),
        audit=int(audit.sum()),
        pitch_deg=np.degrees(np.arctan(np.linalg.norm(base[:2]))),
    )
    if train.sum() < 25 or gate.sum() < 8 or audit.sum() < 6:
        return "sparse"
    choice = min(
        options(q[train], outer, origin, base), key=lambda c: c[0], default=None
    )
    if choice is None:
        return "no_supported_fit"
    _, plan, world, z, h, tri, b, r, U = choice
    d = q[:, :2] - origin
    pred = np.where(
        sh.contains_xy(plan, *q[:, :2].T), profile(d @ U, b, r), design(d) @ base
    )
    ix, rev = np.unique(f[:n].ravel(), return_inverse=True)
    orig = LinearTriInterpolator(
        Triangulation(*(v[ix, :2] - origin).T, triangles=rev.reshape(-1, 3)), v[ix, 2]
    )(*d.T).filled(np.nan)
    if not np.isfinite(orig).all():
        return "invalid_tin"
    old, new = abs(orig - q[:, 2]), abs(pred - q[:, 2])
    form = (
        "GABLE"
        if r is not None
        else ("LEVEL" if np.linalg.norm(b[:2]) < 0.075 else "MONOPITCH")
    )
    log.update(
        form=form, old_n=n, new_n=len(tri), old_area=outer.area, new_area=plan.area
    )
    for name, mask in [("train", train), ("gate", gate), ("audit", audit)]:
        for label, err in [("old", old), ("new", new)]:
            log[name + "_" + label] = err[mask].mean()
    if (
        new[train].mean() >= old[train].mean()
        or new[gate].mean() + 0.01 >= old[gate].mean()
        or np.minimum(new[gate], 0.65).mean() >= np.minimum(old[gate], 0.65).mean()
        or new[gate].mean() > 0.28
    ):
        return "fit_gate"
    nv = np.round(np.vstack([np.c_[world, z], np.c_[world, h]]), 7)
    nf = np.vstack([tri, tri[:, ::-1] + len(z), walls(tri, len(z))])
    vol = validate(nv, nf)
    log.update(old_m3=cap["vol"], new_m3=vol)
    if not 0.45 < vol / cap["vol"] < 1.8:
        return "volume_gate"
    return dict(
        v=nv,
        f=nf,
        vol=vol,
        nt=len(tri),
        height=float(max(z - h)),
        plan=plan,
        evidence=form,
    )


def replace(host, cap, alt):
    """Exchange the matched interface, leaving adjacent roof coordinates unchanged."""
    v, f, n = host["v"], host["f"], host["nt"]
    cv, cf = cap["v"], cap["f"]
    bottom = cv[cf[cap["nt"] :]]
    outer = graph_plan(cv, cf[: cap["nt"]])
    inner = alt["plan"]
    ring = sh.Polygon(outer.exterior.coords, [inner.exterior.coords])
    if not ring.is_valid:
        raise ValueError("invalid_ring")
    nv, nf = alt["v"], alt["f"]
    bottom2 = nv[nf[alt["nt"] : 2 * alt["nt"], ::-1]]
    z = {
        tuple(x[:2]): x[2]
        for x in np.vstack([bottom.reshape(-1, 3), bottom2.reshape(-1, 3)])
    }
    points = (
        sh.get_coordinates(sh.orient_polygons(sh.constrained_delaunay_triangles(ring)))
        .reshape(-1, 4, 2)[:, :3, :]
        .reshape(-1, 2)
    )
    patch = np.c_[points, [z[tuple(x)] for x in points]].reshape(-1, 3, 3)

    def key(t):
        return tuple(sorted(map(tuple, t)))

    keys = set(map(key, bottom))
    keep = np.array([key(a) not in keys for a in v[f[:n]]])
    if (~keep).sum() != len(bottom):
        raise ValueError("unmatched_base")
    roof = np.vstack([v[f[:n][keep]], patch, bottom2])
    xyz, _, rev, _ = unique_rows(np.vstack([roof, v[f[n:]]]).reshape(-1, 3))
    faces = rev.reshape(-1, 3)
    vol = validate(xyz, faces)
    if abs(vol - host["vol"]) > 1e-4:
        raise ValueError("changed_host")
    return dict(v=xyz, f=faces, nt=len(roof), vol=vol)


def improve(parts, cloud, meta, whole, F, records, planes=None):
    if (
        len(parts) == 1
        and planes is not None
        and meta["METHOD"] in ("mixed_TIN", "patches", "adaptive")
    ):
        data = dict(PARENT_ID=meta["PARENT_ID"], method=meta["METHOD"])
        planes.append(data)
        try:
            result = main_roof(parts[0], cloud, data)
            if isinstance(result, str):
                data["decision"] = result
            else:
                V, T, digest, _ = join([(result["v"], result["f"])])
                measure = validate(V, T)
                if abs(measure - result["vol"]) > 1e-5:
                    raise ValueError("main roof volume")
                parts[0].update(result)
                meta.update(TOTAL_M3=measure, SHELL_HASH=digest)
                data.update(decision="accepted", delta_m3=measure - data["old_m3"])
                return V, T
        except (
            ValueError,
            RuntimeError,
            sh.errors.GEOSException,
            np.linalg.LinAlgError,
        ) as e:
            data.update(decision="geometry_rejected", reason=str(e))
    old = meta["TOTAL_M3"]
    budget = 0.0
    by_id = {i["id"]: i for i in parts}
    for cap in parts:
        if cap["kind"] != "RAISED":
            continue
        row = dict(PARENT_ID=meta["PARENT_ID"], PIECE_ID=cap["id"], HOST_ID=cap["host"])
        records.append(row)
        try:
            alt = model(cap, cloud[cloud[:, 3] == 6, :3], row)
            if isinstance(alt, str):
                row["decision"] = alt
                continue
            delta = alt["vol"] - cap["vol"]
            if budget + abs(delta) > 0.01 * old:
                row["decision"] = "parent_budget"
                continue
            host = by_id[cap["host"]]
            patch = replace(host, cap, alt)
            meshes = [alt if it is cap else patch if it is host else it for it in parts]
            V, T, digest, pairs = join([(it["v"], it["f"]) for it in meshes])
            volume = validate(V, T)
            if (
                abs(volume - sum(it["vol"] for it in meshes)) > 1e-5
                or pairs < len(parts) - 1
            ):
                raise ValueError("join")
            budget += abs(delta)
            host.update(patch)
            cap.update(alt)
            meta.update(TOTAL_M3=volume, SHELL_HASH=digest)
            row.update(decision="accepted", delta_m3=delta)
            whole, F = V, T
        except (
            ValueError,
            KeyError,
            RuntimeError,
            sh.errors.GEOSException,
            np.linalg.LinAlgError,
        ) as e:
            row.update(decision="geometry_rejected", reason=str(e))
    return whole, F


def main_roof(item, cloud, data):
    from architecture import patches
    from roofs import solid, predict
    from shapely.affinity import translate

    C = item.get("proposal")
    n = item["nt"]
    if C is None or n < 60 or n > 9000:
        return "unsupported"
    origin = item["origin"]
    local = np.r_[origin, 0.0]
    v = np.round(item["v"] - local, 5)
    f = item["f"]
    p = translate(item["plan"], *(-origin))
    g = cloud[cloud[:, 3] == 6, :3]
    g = g[sh.contains_xy(item["plan"].buffer(-0.22), *g[:, :2].T)]
    g = g[np.lexsort((g[:, 2], g[:, 1], g[:, 0]))]
    ij = np.floor(g[:, :2] * 2).astype(np.int64)
    block = (ij[:, 0] + 3 * ij[:, 1]) % 6
    q = g - local
    train = block >= 2
    gate = block == 1
    audit = block == 0
    if train.sum() < 75 or min(gate.sum(), audit.sum()) < 16:
        return "sparse"
    s = q[train]
    A = design(s)
    # Re-estimate existing candidate planes on the fitting subset.
    refined = []
    for c in C:
        use = abs(A @ c - s[:, 2]) < 0.155
        if sum(use) < 18:
            continue
        b = estimate(A[use], s[use, 2])
        if np.linalg.norm(b[:2] - c[:2]) < 0.08:
            refined.append(b)
    if not refined:
        return "sparse_planes"
    alt = patches(p, s, np.array(refined), v, f, n, tolerance=0.18, detail=True)
    if alt is None:
        return "no_simplification"
    xy, t, z = alt
    if len(t) > n:
        return "small_gain"
    floor = fit(v[len(v) // 2 :])
    V, T, vol = solid(p, xy, t, z, floor)
    if abs(vol / item["vol"] - 1) > 0.01:
        return "volume_gate"

    def coplanar_area(verts, tri):
        # Match adjacent normals within half a degree. Count plan area only
        # when at least one neighbor lies in the same connected flat patch.
        a, b, c = verts[tri].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        area = normals[:, 2] / 2
        normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        u = tri.ravel()
        w = np.roll(tri, -1, axis=1).ravel()
        keys = np.minimum(u, w) * len(verts) + np.maximum(u, w)
        ix = keys.argsort()
        start = np.flatnonzero(np.diff(keys[ix]) == 0)
        left, right = ix[start] // 3, ix[start + 1] // 3
        same = (normals[left] * normals[right]).sum(axis=1) > np.cos(np.radians(0.5))
        return float(area[np.unique(np.r_[left[same], right[same]])].sum() / area.sum())

    before = coplanar_area(v, f[:n])
    after = coplanar_area(V, T[: len(t)])
    data.update(flat_before=before, flat_after=after)
    if after < before or (after - before < 0.03 and len(t) > 0.9 * n):
        return "small_gain"
    check = predict(V, T, len(t), v[: len(v) // 2])
    if not np.isfinite(check).all() or abs(check - v[: len(check), 2]).max() > 0.185:
        return "displacement"
    old = abs(predict(v, f, n, q) - q[:, 2])
    new = abs(predict(V, T, len(t), q) - q[:, 2])
    if not np.isfinite(old + new).all():
        return "invalid_tin"
    data.update(old_n=n, new_n=len(t), old_m3=item["vol"], new_m3=vol)
    for key, group in [("train", train), ("gate", gate), ("audit", audit)]:
        data[key] = int(group.sum())
        data[key + "_old"] = old[group].mean()
        data[key + "_new"] = new[group].mean()
    if (
        new[train].mean() > old[train].mean()
        or new[gate].mean() > old[gate].mean()
        or np.quantile(new[gate], 0.9) > np.quantile(old[gate], 0.9) + 0.015
        or ((old[gate] < 0.4).mean() - (new[gate] < 0.4).mean() > 0.01)
    ):
        return "fit_gate"
    # Preserve original grade at every retained ground vertex (rounding included).
    ground = {tuple(row[:2]): row[2] for row in np.round(v[len(v) // 2 :], 5)}
    V[len(xy) :, 2] = [ground[tuple(x)] for x in V[len(xy) :, :2]]
    V = np.round(V + local, 7)
    vol = validate(V, T)
    if abs(vol / item["vol"] - 1) > 0.01:
        return "volume_gate"
    data.update(new_m3=vol)
    return dict(v=V, f=T, nt=len(t), vol=vol, evidence="REFINED")
