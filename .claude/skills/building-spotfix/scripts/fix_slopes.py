"""Rebuild a building with fitted sloped roofs (shed, gable, hip, mansard, gambrel) from LiDAR.

usage: python fix_slopes.py WORKSPACE KEY [--name slopes] [--ref top|dsm]

For the roofs fix_tiers.py refuses. The plan is cut into rectangular wings along its
main direction. Each wing gets the simplest roof that explains the LiDAR cells on it, and is
cut in two where that is clearly better. A wing's roof is a few planes, lowest one wins,
so the result is a closed solid with straight ridges and eaves. Where wings meet, the
higher roof wins, which draws the valleys. Dormers and chimneys are not modelled.

KEY: building PARENT_ID, or RP<STRUCT_ID> for a missed roofprint (uses the DSM).
Output: WORKSPACE/fixes/KEY/NAME/after_0.obj, regions.json, metrics.json.

The wing search and roof fitting (largest, wings, height, starts, fit, split, as_planes)
are adapted from building-models/draft.py in Open Cambridge
(https://github.com/burhanazeem/open-cambridge), MIT License, Copyright (c) 2026
Cambridge parcel atlas contributors. See THIRD_PARTY_NOTICES.md. Changed here: metres,
any building direction, 0.5 m height cells instead of points, more wings on long rows,
and a manifold solid that covers the whole plan.
"""

import argparse, json, shutil
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.optimize import least_squares

from common import (base, from_manifold, jdump, manifold_ok, prism, roof_shape, score, volume,
                    write_obj, ws_path)

# Error (m) a more complicated roof has to save before it is preferred.
COST = {"flat": 0.0, "shed": 0.018, "gable": 0.009, "hip": 0.018, "mansard": 0.024, "gambrel": 0.037}
CAP = 0.9  # misses above this (dormers, chimneys, trees) count no more than this
INSET = 0.5  # cells this close to the outline can be wall or eave returns
MIN_CELLS = 10  # per wing
REACH = (0.0, 1.0, 2.0, 4.0, 6.0)  # how far a wing's ridge may run on into its neighbours


# ------------------------------------------------------------ wings (adapted, see top)


def largest(m):
    """Largest all-true rectangle in a grid: (area, row0, row1, col0, col1)."""
    H, best = np.zeros(m.shape[1], int), (0,)
    for i, row in enumerate(m):
        H, st = np.where(row, H + 1, 0), []
        for j in range(len(H) + 1):
            h, s = H[j] if j < len(H) else 0, j
            while st and st[-1][1] >= h:
                s, hh = st.pop()
                if hh * (j - s) > best[0]:
                    best = (hh * (j - s), i - hh + 1, i + 1, s, j)
            st.append((s, h))
    return best


def wings(g, most=12, least=5.0):
    """Cover an axis-aligned plan with its largest rectangles: [x0, x1, y0, y1]."""
    x0, y0, x1, y1 = g.bounds
    st = max(0.2, max(x1 - x0, y1 - y0) / 200)
    xs, ys = np.arange(x0 + st / 2, x1, st), np.arange(y0 + st / 2, y1, st)
    X, Y = np.meshgrid(xs, ys)
    m = sh.contains_xy(g, X, Y)
    out = []
    for _ in range(most):
        b = largest(m)
        if b[0] * st**2 < (least if out else 4.0):
            break
        _, i0, i1, j0, j1 = b
        out.append([x0 + j0 * st, x0 + j1 * st, y0 + i0 * st, y0 + i1 * st])
        m[i0:i1, j0:j1] = False
    return out


# ------------------------------------------------------------ roofs (adapted, see top)


def height(k, p, u, v, a, b):
    """Roof height at u (along the ridge), v (across), from the middle of a 2a x 2b rectangle."""
    if k == "flat":
        return np.full(len(u), p[0])
    if k == "shed":
        return p[0] + p[1] * v + p[2] * u
    if k == "gable":
        return p[0] - abs(p[1]) * abs(v - p[2])
    if k == "hip":
        return p[0] - abs(p[1]) * np.maximum(abs(v - p[2]), abs(u) - (a - min(b, a) * np.clip(p[3], 0.1, 1.5)))
    d = np.minimum(a - abs(u), b - abs(v)) if k == "mansard" else b - abs(v)
    lo = p[1] + abs(p[2]) * d
    return np.minimum(lo, p[0] + (abs(p[3]) * d if k == "gambrel" else 0))


def starts(k, z, b):
    t, m, l = np.percentile(z, [97, 50, 8])
    s = max((t - l) / b, 0.2)
    return {
        "flat": [[m]],
        "shed": [[m, 0, 0]],
        "gable": [[t, s, 0], [t, 2 * s, 0]],
        "hip": [[t, s, 0, 1.0], [t, s, 0, 0.5]],
        "mansard": [[t, l, 3.0], [t, l - 1.5, 2.0]],
        "gambrel": [[t - 0.9, l - 0.9, 2.0, 0.4], [t - 1.8, l, 1.5, 0.6]],
    }[k]


def fit(q, r, kinds=tuple(COST), most=400):
    """Best roof for the cells inside rectangle r: dict(score, kind, swap, p), or None."""
    q = q[(q[:, 0] > r[0]) & (q[:, 0] < r[1]) & (q[:, 1] > r[2]) & (q[:, 1] < r[3])]
    if len(q) < MIN_CELLS:
        return None
    if len(q) < 40:  # too few cells to tell a gable from noise
        kinds = [k for k in kinds if k in ("flat", "shed")]
    if len(q) > most:
        q = q[np.random.default_rng(0).choice(len(q), most, False)]
    x, y, z = q[:, 0] - (r[0] + r[1]) / 2, q[:, 1] - (r[2] + r[3]) / 2, q[:, 2]
    hx, hy = (r[1] - r[0]) / 2, (r[3] - r[2]) / 2
    best = None
    for sw in (0, 1):
        u, v, a, b = (y, x, hy, hx) if sw else (x, y, hx, hy)
        for k in kinds:
            if sw and k in ("flat", "shed", "mansard"):
                continue
            for s in starts(k, z, b):
                f = least_squares(lambda p: height(k, p, u, v, a, b) - z, s, loss="soft_l1", f_scale=0.12, max_nfev=40)
                e = abs(height(k, f.x, u, v, a, b) - z)
                c = float(np.mean(np.minimum(e, CAP))) + COST[k]
                if best is None or c < best["score"]:
                    best = dict(score=c, kind=k, swap=sw, p=f.x.tolist(), n=len(q))
    return best


def steps(q, r, ax, most=3):
    """Places along an axis where the median roof height jumps by 1 m or more, biggest first."""
    q = q[(q[:, 0] > r[0]) & (q[:, 0] < r[1]) & (q[:, 1] > r[2]) & (q[:, 1] < r[3])]
    lo, hi = r[ax], r[ax + 1]
    n = int((hi - lo) / 0.5)
    if n < 8 or len(q) < 2 * MIN_CELLS:
        return []
    i = np.clip(((q[:, ax // 2] - lo) / (hi - lo) * n).astype(int), 0, n - 1)
    z = np.array([np.median(q[i == j, 2]) if (i == j).any() else np.nan for j in range(n)])
    jump = np.array([abs(np.nanmean(z[j:j + 2]) - np.nanmean(z[j - 2:j])) if np.isfinite(z[j - 2:j + 2]).all() else 0
                     for j in range(2, n - 1)])
    out = []
    for j in np.argsort(-jump, kind="stable"):
        t = (j + 2) / n
        if jump[j] < 1 or len(out) == most:
            break
        if all(abs(t - o) * n > 3 for o in out):
            out.append(float(t))
    return out


def split(q, r, depth):
    """Fit one rectangle, or cut it in two where that explains the LiDAR clearly better."""
    f = fit(q, r)
    if f is None or depth == 0 or f["score"] < 0.10:
        return [(r, f)]
    best = None
    for ax in (0, 2):
        L = r[ax + 1] - r[ax]
        for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, *steps(q, r, ax)):
            if min(t, 1 - t) * L < 1.5:
                continue
            a, b = list(r), list(r)
            a[ax + 1] = b[ax] = r[ax] + t * L
            fa, fb = (fit(q, s, ("flat", "shed", "gable"), 120) for s in (a, b))
            if fa and fb:
                sc = t * fa["score"] + (1 - t) * fb["score"]
                if best is None or sc < best[0]:
                    best = (sc, a, b)
    if best is None or best[0] > f["score"] * 0.85:
        return [(r, f)]
    return split(q, best[1], depth - 1) + split(q, best[2], depth - 1)


def as_planes(r, f):
    """The fitted roof as planes z = a x + b y + c; the lowest one is the roof."""
    cx, cy, hx, hy = (r[0] + r[1]) / 2, (r[2] + r[3]) / 2, (r[1] - r[0]) / 2, (r[3] - r[2]) / 2
    k, p, a, b = f["kind"], f["p"], *((hy, hx) if f["swap"] else (hx, hy))
    if k == "flat":
        P = [(0, 0, p[0])]
    elif k == "shed":
        P = [(p[2], p[1], p[0])]
    elif k in ("gable", "hip"):
        s = abs(p[1])
        P = [(0, s, p[0] - s * p[2]), (0, -s, p[0] + s * p[2])]
        if k == "hip":
            c = p[0] + s * (a - min(a, b) * np.clip(p[3], 0.1, 1.5))
            P += [(s, 0, c), (-s, 0, c)]
    else:
        s = abs(p[2])
        P = [(0, s, p[1] + s * b), (0, -s, p[1] + s * b)]
        if k == "mansard":
            P += [(s, 0, p[1] + s * a), (-s, 0, p[1] + s * a), (0, 0, p[0])]
        else:
            t = abs(p[3])
            P += [(0, t, p[0] + t * b), (0, -t, p[0] + t * b)]
    if f["swap"]:
        P = [(v, u, c) for u, v, c in P]
    return np.array([[u, v, c - u * cx - v * cy] for u, v, c in P], float)


# ------------------------------------------------------------ the building


def direction(g):
    """Main wall direction in radians, modulo 90 degrees, weighted by edge length."""
    d = np.diff(np.asarray(g.exterior.coords)[:, :2], axis=0)
    L, t = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    return float(np.angle(np.sum(L**2 * np.exp(4j * t))) / 4)


def turn(xy, t):
    c, s = np.cos(t), np.sin(t)
    return xy @ np.array([[c, -s], [s, c]])  # rotates by -t


def polygons(g, least=0.05):
    return [p for p in sh.get_parts(sh.make_valid(g)) if p.geom_type == "Polygon" and p.area >= least]


def shares(g, W):
    """Give every part of the plan to one wing, the one whose rectangle is nearest."""
    R = [sh.box(r[0], r[2], r[1], r[3]) for r, _ in W]
    own = [g.intersection(r) for r in R]
    left = g.difference(sh.union_all(R))
    for d in (0.5, 1, 2, 4, 8, 16, 32, 64):
        for i, r in enumerate(R):
            if left.is_empty:
                break
            grown = r.buffer(d, join_style="mitre")
            own[i] = sh.union_all([own[i], left.intersection(grown)])
            left = left.difference(grown)
    return own


def areas(g, W, own, reach):
    """Each wing's own share of the plan, run on by `reach` along its ridge into the neighbours."""
    out = []
    for (r, f), o in zip(W, own):
        if reach and f["kind"] in ("gable", "hip", "gambrel"):
            dx, dy = (0, reach) if f["swap"] else (reach, 0)
            o = sh.union_all([o, sh.box(r[0] - dx, r[2] - dy, r[1] + dx, r[3] + dy).intersection(g)])
        out.append(o)
    return out


def roof(P, A, xy, floor):
    """Height of the highest wing roof at each point."""
    z = np.full(len(xy), -np.inf)
    for pl, a, lo in zip(P, A, floor):
        i = sh.intersects_xy(a, xy[:, 0], xy[:, 1])
        h = (pl[:, 0] * xy[i, 0:1] + pl[:, 1] * xy[i, 1:2] + pl[:, 2]).min(1)
        z[i] = np.maximum(z[i], np.maximum(h, lo))
    return z


def model(g, q, base_z):
    """Fit roofs to cells q = [x, y, z] on plan g, both already axis-aligned.

    Returns wings [(rect, fit)], planes, areas and the lowest roof height per wing."""
    inner = g.buffer(-INSET)
    k = sh.contains_xy(inner, q[:, 0], q[:, 1]) if not inner.is_empty else np.zeros(len(q), bool)
    if k.sum() < MIN_CELLS:  # too narrow for the inset
        k[:] = True
    c = q[k]
    W = []
    for r in wings(g):
        long = max(r[1] - r[0], r[3] - r[2])
        W += split(c, r, 2 + int(np.ceil(np.log2(max(long / 20, 1)))))
    for i, (r, f) in enumerate(W):  # a narrow wing can lie wholly inside the inset
        W[i] = (r, f or fit(q, r, ("flat",)))
    W = [(r, f) for r, f in W if f is not None]
    if not W:
        raise SystemExit("no wing with enough LiDAR to fit a roof")
    P = [as_planes(r, f) for r, f in W]
    own = shares(g, W)
    # Never let a slope run far below the lowest LiDAR on that wing (long eaves, plan corners).
    # Every cell counts here, not just the inner ones, or the foot of a mansard is cut off.
    floor = []
    for o in own:
        z = q[sh.intersects_xy(o, q[:, 0], q[:, 1]), 2] if not o.is_empty else []
        floor.append(max(float(np.percentile(z, 2)) - 0.5 if len(z) else base_z, base_z + 0.5))
    best = min(REACH, key=lambda e: np.mean(np.minimum(abs(roof(P, areas(g, W, own, e), c[:, :2], floor) - c[:, 2]), CAP)))
    return W, P, areas(g, W, own, best), floor, best


def solid(P, A, floor, base_z):
    """Union of wing solids: vertical walls up to the lowest plane. Local, axis-aligned metres."""
    out = None
    for pl, a, lo in zip(P, A, floor):
        for g in polygons(a):
            c = np.asarray(g.exterior.coords)[:, :2]
            top = max(float((pl[:, 0] * c[:, 0:1] + pl[:, 1] * c[:, 1:2] + pl[:, 2]).max()), lo) + 1
            body = prism(g, base_z, top, np.zeros(3))
            if body is None:
                continue
            for x, y, d in pl:
                n = np.array([x, y, -1.0])  # keep the side where z <= x X + y Y + d
                body = body.trim_by_plane(n / np.linalg.norm(n), -d / np.linalg.norm(n))
            body = body + prism(g, base_z, lo, np.zeros(3))
            out = body if out is None else out + body
    return out


def rebuild(fp, ref, dem, base_z):
    """Fitted solid for one footprint. Returns (V, F, manifold, wings, reach) in absolute metres."""
    r0, r1, c0, c1 = ref.window(fp.bounds, pad=1.0)
    X, Y = ref.centres(r0, r1, c0, c1)
    z, g = ref.a[r0:r1, c0:c1].astype(float), dem.a[r0:r1, c0:c1].astype(float)
    ok = sh.contains_xy(fp, X, Y) & np.isfinite(z) & (z - g > 1.0)
    if ok.sum() < 24:
        raise SystemExit(f"only {ok.sum()} LiDAR cells on this footprint")
    c = fp.centroid
    o = np.array([np.floor(c.x), np.floor(c.y), np.floor(base_z)])
    t = direction(fp)
    q = np.c_[turn(np.c_[X[ok], Y[ok]] - o[:2], t), z[ok] - o[2]]
    plan = sh.transform(fp, lambda xy: turn(xy - o[:2], t))
    W, P, A, floor, reach = model(plan, q, base_z - o[2])
    M = solid(P, A, floor, base_z - o[2])
    if M is None or not manifold_ok(M):
        raise SystemExit("no closed solid built")
    V, F = from_manifold(M, np.zeros(3))
    V[:, :2] = turn(V[:, :2], -t)
    regs = []
    for (r, f), a in zip(W, A):
        w = sh.transform(a, lambda xy: turn(xy, -t) + o[:2])
        regs.append(dict(roof=f["kind"], fit_m=round(f["score"] - COST[f["kind"]], 3), area_m2=round(a.area, 1), wkt=w.wkt))
    return V + o, F, True, regs, reach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key")
    ap.add_argument("--name", default="slopes")
    ap.add_argument("--ref", choices=["top", "dsm"])
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    is_rp = a.key.startswith("RP")
    ref_name = a.ref or ("dsm" if is_rp else "top")
    ref = B[ref_name]
    out = ws / "fixes" / a.key / a.name
    if out.exists():
        shutil.rmtree(out)
    if is_rp:
        rp = next(r for r in B["roofprints"] if str(r["id"]) == a.key[2:])
        others = [p for p in B["plans"].values() if p.intersects(rp["geom"])]
        fp = rp["geom"].difference(sh.union_all(others).buffer(0.2)) if others else rp["geom"]
        r0, r1, c0, c1 = B["dem"].window(fp.bounds)
        X, Y = B["dem"].centres(r0, r1, c0, c1)
        base_z = float(np.nanmedian(B["dem"].a[r0:r1, c0:c1][sh.contains_xy(fp, X, Y)]))
        before = [B["meshes"][b] for b, p in B["plans"].items() if p.intersects(fp)]
        plan = None
    else:
        fp = plan = B["plans"][a.key]
        before = [B["meshes"][a.key]]
        base_z = float(before[0][0][:, 2].min())
    parts = polygons(fp, 1.0)
    if not parts:
        raise SystemExit("footprint is empty")
    fp = max(parts, key=lambda p: p.area)
    shape = roof_shape(fp, ref, B["dem"])
    if shape["grid_cover"] < 0.95:
        raise SystemExit(f"REFUSED: only {shape['grid_cover']:.0%} of the footprint lies inside the LiDAR grids "
                         "(tile or survey edge); the rest would be invented. Reject this candidate.")
    V, F, ok, regs, reach = rebuild(fp, ref, B["dem"], base_z)
    out.mkdir(parents=True)
    write_obj(out / "after_0.obj", V, F)
    whole = fp if plan is None else plan
    b, f = score(before, whole, ref, B["dem"]), score([(V, F)], whole, ref, B["dem"])
    jdump(out / "regions.json", [dict(label="footprint", wkt=fp.wkt)]
          + [dict(r, label=f"tier {i + 1}: {r['roof']} roof") for i, r in enumerate(regs)])
    m = dict(key=a.key, fix=a.name, method="slopes", ref=ref_name, base_z=round(base_z, 2), manifold=ok, shape=shape,
             roofs=[r["roof"] for r in regs], reach_m=reach, volume_m3=round(volume(V, F), 1), triangles=len(F),
             before=b, after=f, pieces=1)
    jdump(out / "metrics.json", m)
    print(json.dumps({k: m[k] for k in ("fix", "roofs", "manifold", "triangles")}),
          f"\nMAE before {b.get('mae_m')} m -> after {f.get('mae_m')} m (p90 {b.get('p90_m')} -> {f.get('p90_m')})\n-> {out}")


if __name__ == "__main__":
    main()
