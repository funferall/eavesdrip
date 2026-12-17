"""Roof levels, outline-based texture coordinates and mesh sampling."""

import mapbox_earcut as earcut
import numpy as np
import shapely
from rasterio.features import rasterize, shapes
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.polygon import orient

CELL = 0.5


def normals(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    a = np.linalg.norm(n, axis=1)
    return n / (a[:, None] + 1e-12), a / 2


def samples(t, area, step):
    n = np.clip(np.ceil(area / step**2).astype(int), 3, 40000)
    i = np.repeat(np.arange(len(t)), n)
    g = np.random.default_rng(0)
    r1 = np.sqrt(g.random(len(i)))
    r2 = g.random(len(i))
    T = t[i]
    return (
        T[:, 0] * (1 - r1)[:, None]
        + T[:, 1] * (r1 * (1 - r2))[:, None]
        + T[:, 2] * (r1 * r2)[:, None]
    )


# ------------------------------------------------------------------ geometry
def prism(poly, zb, z):
    """Triangles (CCW-outward) of a polygon extruded from zb to z: flat roof + vertical walls."""
    roof, walls = [], []
    for g in poly.geoms if isinstance(poly, MultiPolygon) else [poly]:
        g = orient(g, 1.0)
        rings = [np.asarray(g.exterior.coords)[:-1]] + [
            np.asarray(h.coords)[:-1] for h in g.interiors
        ]
        V = np.concatenate(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = earcut.triangulate_float64(V, ends).reshape(-1, 3)
        tri = np.c_[V[idx.ravel()], np.full(idx.size, z)].reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
        tri[n < 0] = tri[n < 0][:, ::-1]
        roof.append(tri)
        for r in rings:
            a, b = r, np.roll(r, -1, 0)
            ok = np.hypot(*(b - a).T) > 1e-7
            a, b = a[ok], b[ok]
            A0, B0 = np.c_[a, np.full(len(a), zb)], np.c_[b, np.full(len(b), zb)]
            A1, B1 = np.c_[a, np.full(len(a), z)], np.c_[b, np.full(len(b), z)]
            walls.append(np.stack([A0, B0, B1], 1))
            walls.append(np.stack([A0, B1, A1], 1))
    return np.concatenate(roof), np.concatenate(walls)


def blocks(t_roof, a_roof, fp, zb):
    """Spiky flat-roofed mesh -> clean levels cut to the roofprint."""
    mrr = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)
    e = mrr[1] - mrr[0]
    ang = np.degrees(np.arctan2(e[1], e[0]))
    c = fp.centroid
    P = affinity.rotate(fp, -ang, origin=c)
    s = samples(t_roof, a_roof, 0.2)
    th = np.radians(-ang)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (s[:, :2] - [c.x, c.y]) @ R.T + [c.x, c.y]
    x0, y0, x1, y1 = P.bounds
    x0 -= 1
    y0 -= 1
    nx, ny = int((x1 + 1 - x0) / CELL) + 1, int((y1 + 1 - y0) / CELL) + 1
    ci, ri = ((xy[:, 0] - x0) / CELL).astype(int), ((xy[:, 1] - y0) / CELL).astype(int)
    Z = np.full((ny, nx), -np.inf)
    np.maximum.at(Z, (ri.clip(0, ny - 1), ci.clip(0, nx - 1)), s[:, 2])
    grid = Affine(CELL, 0, x0, 0, CELL, y0)
    ins = rasterize([(P, 1)], out_shape=(ny, nx), transform=grid).astype(bool)
    have = np.isfinite(Z)
    if not ins.any():
        return [(fp, float(np.median(s[:, 2])))]
    if have.sum() < 10:
        return [(fp, float(np.median(s[:, 2])))]
    _, (ir, ic) = distance_transform_edt(~have, return_indices=True)
    Z = Z[ir, ic]
    zs = Z[ins]
    rem = zs.copy()
    levels = []
    while len(rem):
        h, ed = np.histogram(rem, bins=np.arange(rem.min(), rem.max() + 0.5, 0.25))
        z0 = ed[h.argmax()] + 0.125
        m = np.abs(rem - z0) < 1.2
        if m.sum() * CELL**2 < 20 and levels:
            break
        levels.append(float(np.median(rem[m])))
        rem = rem[~m]
    L = np.abs(Z[..., None] - np.array(levels)).argmin(-1)
    for _ in range(3):  # majority filter: smooth the label map
        votes = np.stack(
            [
                uniform_filter((L == i).astype(np.float32), (5, 5))
                for i in range(len(levels))
            ],
            -1,
        )
        L = votes.argmax(-1)
    order = np.argsort(levels)[::-1]
    taken = Polygon()
    out = []
    for i in order[:-1]:
        polys = []
        mask = (L == i) & ins
        for geom, _ in shapes(mask.astype(np.uint8), mask=mask, transform=grid):
            q = shape(geom).buffer(0)
            if q.area >= 15:
                polys.append(q)
        if not polys:
            continue
        q = shapely.union_all(polys).simplify(0.6)
        q = (
            affinity.rotate(q, ang, origin=c)
            .intersection(fp)
            .difference(taken)
            .buffer(0)
        )
        q = shapely.union_all(
            [
                g
                for g in getattr(q, "geoms", [q])
                if g.geom_type == "Polygon" and g.area >= 12
            ]
        )
        if q.is_empty:
            continue
        out.append((q, levels[i]))
        taken = taken.union(q)
    low = fp.difference(taken).buffer(0)
    low = shapely.union_all(
        [
            g
            for g in getattr(low, "geoms", [low])
            if g.geom_type == "Polygon" and g.area >= 0.5
        ]
    )
    if not low.is_empty:
        out.append((low, levels[order[-1]]))
    return out or [(fp, float(np.median(zs)))]


def wall_faces(tw, nw):
    """Group mesh wall triangles into planar faces; per triangle: tangent, face start and length."""
    ang = np.degrees(np.arctan2(nw[:, 1], nw[:, 0])) % 360
    cen = tw.mean(1)[:, :2]
    o = np.argsort(ang)
    groups, cur = [], [o[0]]
    for a_, b_ in zip(o[:-1], o[1:]):
        if ang[b_] - ang[a_] > 5:
            groups.append(cur)
            cur = []
        cur.append(b_)
    groups.append(cur)
    if len(groups) > 1 and (ang[groups[0][0]] + 360 - ang[groups[-1][-1]]) <= 5:
        groups[0] = groups[-1] + groups[0]
        groups.pop()
    S0, LEN, TAN = np.zeros(len(tw)), np.zeros(len(tw)), np.zeros((len(tw), 2))
    for g in groups:
        g = np.array(g)
        nm = nw[g, :2].mean(0)
        nm /= np.linalg.norm(nm) + 1e-9
        tg = np.array([-nm[1], nm[0]])
        d = cen[g] @ nm
        od = np.argsort(d)
        sub, cur = [], [g[od[0]]]
        for a_, b_ in zip(od[:-1], od[1:]):
            if d[b_] - d[a_] > 0.4:
                sub.append(cur)
                cur = []
            cur.append(g[b_])
        sub.append(cur)
        for q in sub:
            q = np.array(q)
            s = tw[q][:, :, :2] @ tg
            lo, hi = s.min(1), s.max(1)
            oo = np.argsort(lo)
            run, end = [q[oo[0]]], hi[oo[0]]
            runs = []
            for k in oo[1:]:
                if lo[k] > end + 0.5:
                    runs.append(run)
                    run = []
                run.append(q[k])
                end = max(end, hi[k])
            runs.append(run)
            for r in runs:
                r = np.array(r)
                s = tw[r][:, :, :2] @ tg
                S0[r] = s.min()
                LEN[r] = s.max() - s.min()
                TAN[r] = tg
    return TAN, S0, LEN


def ring_uv(fp, pts, bay, max_turn=20.0):
    """Bays along the roofprint outline: the ring is cut into runs at corners sharper than max_turn degrees
    (a curved wall stays one run); each run holds a whole number of bays. Returns u per point, run length."""
    ring = max(getattr(fp, "geoms", [fp]), key=lambda q: q.area).exterior
    C = np.asarray(ring.coords)[:-1, :2]
    d = np.roll(C, -1, 0) - C
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
    br = np.where(turn > max_turn)[0]
    st = br[0] if len(br) else 0
    C = np.roll(C, -st, 0)
    ring = shapely.LineString(np.r_[C, C[:1]])
    L = ring.length
    seg = np.hypot(*(np.roll(C, -1, 0) - C).T)
    cum = np.r_[0, np.cumsum(seg)]
    d = np.roll(C, -1, 0) - C
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    turn = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
    starts = cum[:-1][turn > max_turn] if (turn > max_turn).any() else np.array([0.0])
    ends = np.r_[starts[1:], L]
    pts = pts.reshape(-1, 3)
    s = shapely.line_locate_point(ring, shapely.points(pts[:, :2])).reshape(-1, 3)
    lo = s.min(1, keepdims=True)
    s = np.where(s - lo > L / 2, s - L, s)
    s = np.where(
        s.mean(1, keepdims=True) < 0, s + L, s
    )  # triangles across the ring start
    run = np.clip(
        np.searchsorted(starts, s.mean(1), side="right") - 1, 0, len(starts) - 1
    )
    rl = (ends - starts)[run]
    nb = np.maximum(1, np.round(rl / bay))
    u = (s - starts[run][:, None]) / (rl / nb)[:, None]
    return (
        u.ravel(),
        np.repeat(rl, 3),
        shapely.distance(ring, shapely.points(pts[:, :2])).reshape(-1, 3).max(1),
    )


# ------------------------------------------------------------------ measurement
