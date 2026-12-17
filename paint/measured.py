"""Measured facades: colour and window layout measured from several years of orthos, drawn crisp.

Near-nadir orthos see a wall at only 8-25 cm of image per metre of height, so wall pixels stretched onto a
wall come out as streaks. What they CAN measure is the wall colour, the height and (with a roof) the
building type. So the wall colour is measured, and the facade is drawn sharp from typical values:

  geometry  Roofer buildings keep their mesh. Other flat-roofed meshes, whose roof edges are spiky, are
            rebuilt as clean stepped blocks: roof heights rasterised at 0.5 m in the building's own axis
            frame, grouped into levels, each level cut to the roofprint and extruded (LoD 1.3). Pitched
            non-Roofer roofs keep their mesh.
  colour    wall colour = median of wall pixels that lean toward the camera and are not hidden, over every
            available year (trees and deep shadow dropped; shadow-only buildings are brightened by the
            sunlit/shadow ratio measured on the other buildings that year).
  type      house if the eave is under 14 m and the plan under 500 m2, else office.
  layout    offices: floors fitted to the eave (about 3.9 m), brick / stone / concrete picked from the
            colour, slab lines, mullions, storefront. Houses: fixed ~3 m storeys, one window row per
            storey (3 rows on full-size houses, never more than 4), windows about 3 m apart.
  texture   one strip per building (one bay wide, ground to top), repeated along every wall; whole bays
            per straight run of the roofprint. Optional AI material grain (swatches/) only changes
            brightness; colour and layout stay measured.
  roofs     lean-corrected 2023 ortho where the camera saw the roof, else the roof's median colour.

What is made up: window positions and sizes (typical values for the type) and the material grain.
"""

import io, os
import numpy as np, cv2, shapefile, shapely
import mapbox_earcut as earcut
from multiprocessing import get_context
from shapely.geometry import Polygon, MultiPolygon
from shapely.geometry.polygon import orient
from shapely import affinity
from PIL import Image
from scipy.ndimage import map_coordinates, distance_transform_edt

ZRES = 0.3; CELL = 0.5; FPX = 128
SUN = np.array([0.55, -0.55, 0.63]); SUN /= np.linalg.norm(SUN)
TYPES = {   # storey heights (m), parapet, default bay, window width share, glass colour, fallback wall colour
    "office": dict(gh=4.5, fh=3.9, top=0.8, bay=1.6, wfrac=0.62, glass=(0.24, 0.29, 0.35), wall=(0.70, 0.69, 0.66)),
    "house":  dict(gh=3.2, fh=2.9, top=0.5, bay=3.0, wfrac=0.29, glass=(0.16, 0.18, 0.21), wall=(0.80, 0.78, 0.73)),
}

def normals(t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1)
    return n / (a[:, None] + 1e-12), a / 2

def samples(t, area, step):
    n = np.clip(np.ceil(area / step**2).astype(int), 3, 40000)
    i = np.repeat(np.arange(len(t)), n); g = np.random.default_rng(0); r1 = np.sqrt(g.random(len(i))); r2 = g.random(len(i))
    T = t[i]; return T[:, 0] * (1 - r1)[:, None] + T[:, 1] * (r1 * (1 - r2))[:, None] + T[:, 2] * (r1 * r2)[:, None]

def load_roofs(path):
    FP = {}
    with shapefile.Reader(path) as r:
        for s in r.iterShapeRecords():
            pts = s.shape.points; parts = list(s.shape.parts) + [len(pts)]
            P = max([Polygon(pts[parts[i]:parts[i + 1]]) for i in range(len(parts) - 1)], key=lambda q: abs(q.area))
            FP[s.record["BID"]] = orient(P.buffer(0), 1.0)
    return FP

# ------------------------------------------------------------------ geometry
def prism(poly, zb, z):
    """Triangles (CCW-outward) of a polygon extruded from zb to z: flat roof + vertical walls."""
    roof, walls = [], []
    for g in (poly.geoms if isinstance(poly, MultiPolygon) else [poly]):
        g = orient(g, 1.0)
        rings = [np.asarray(g.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in g.interiors]
        V = np.concatenate(rings); ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = earcut.triangulate_float64(V, ends).reshape(-1, 3)
        tri = np.c_[V[idx.ravel()], np.full(idx.size, z)].reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]; tri[n < 0] = tri[n < 0][:, ::-1]
        roof.append(tri)
        for r in rings:
            a, b = r, np.roll(r, -1, 0); ok = np.hypot(*(b - a).T) > 0.05; a, b = a[ok], b[ok]
            A0, B0 = np.c_[a, np.full(len(a), zb)], np.c_[b, np.full(len(b), zb)]
            A1, B1 = np.c_[a, np.full(len(a), z)], np.c_[b, np.full(len(b), z)]
            walls.append(np.stack([A0, B0, B1], 1)); walls.append(np.stack([A0, B1, A1], 1))
    return np.concatenate(roof), np.concatenate(walls)

def blocks(t_roof, a_roof, fp, zb):
    """Spiky flat-roofed mesh -> clean levels cut to the roofprint."""
    mrr = np.asarray(fp.minimum_rotated_rectangle.exterior.coords); e = mrr[1] - mrr[0]
    ang = np.degrees(np.arctan2(e[1], e[0])); c = fp.centroid; P = affinity.rotate(fp, -ang, origin=c)
    s = samples(t_roof, a_roof, 0.2); th = np.radians(-ang); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    xy = (s[:, :2] - [c.x, c.y]) @ R.T + [c.x, c.y]
    x0, y0, x1, y1 = P.bounds; x0 -= 1; y0 -= 1
    nx, ny = int((x1 + 1 - x0) / CELL) + 1, int((y1 + 1 - y0) / CELL) + 1
    ci, ri = ((xy[:, 0] - x0) / CELL).astype(int), ((xy[:, 1] - y0) / CELL).astype(int)
    Z = np.full((ny, nx), -np.inf); np.maximum.at(Z, (ri.clip(0, ny - 1), ci.clip(0, nx - 1)), s[:, 2])
    ins = np.zeros((ny, nx), np.uint8)
    for g in (P.geoms if isinstance(P, MultiPolygon) else [P]):
        cv2.fillPoly(ins, [np.round((np.asarray(g.exterior.coords)[:, :2] - [x0, y0]) / CELL - 0.5).astype(np.int32)], 1)
    ins = ins.astype(bool); have = np.isfinite(Z)
    if have.sum() < 10: return [(fp, float(np.median(s[:, 2])))]
    _, (ir, ic) = distance_transform_edt(~have, return_indices=True); Z = Z[ir, ic]
    zs = Z[ins]; rem = zs.copy(); levels = []
    while len(rem):
        h, ed = np.histogram(rem, bins=np.arange(rem.min(), rem.max() + 0.5, 0.25))
        z0 = ed[h.argmax()] + 0.125; m = np.abs(rem - z0) < 1.2
        if m.sum() * CELL**2 < 20 and levels: break
        levels.append(float(np.median(rem[m]))); rem = rem[~m]
    L = np.abs(Z[..., None] - np.array(levels)).argmin(-1)
    for _ in range(3):                                                  # majority filter: smooth the label map
        votes = np.stack([cv2.blur((L == i).astype(np.float32), (5, 5)) for i in range(len(levels))], -1); L = votes.argmax(-1)
    order = np.argsort(levels)[::-1]; taken = Polygon(); out = []
    for i in order[:-1]:
        cs, hi = cv2.findContours(((L == i) & ins).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hi is None: continue
        polys = []
        for j, cn in enumerate(cs):
            if hi[0][j][3] >= 0 or len(cn) < 3: continue
            holes = [(h_[:, 0] + 0.5) * CELL + [x0, y0] for k, h_ in enumerate(cs) if hi[0][k][3] == j and len(h_) >= 3]
            q = Polygon((cn[:, 0] + 0.5) * CELL + [x0, y0], holes).buffer(0)
            if q.area >= 15: polys.append(q)
        if not polys: continue
        q = shapely.union_all(polys).buffer(CELL * 0.6, join_style="mitre").simplify(0.6)
        q = affinity.rotate(q, ang, origin=c).intersection(fp).difference(taken).buffer(0)
        q = shapely.union_all([g for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon" and g.area >= 12])
        if q.is_empty: continue
        out.append((q, levels[i])); taken = taken.union(q)
    low = fp.difference(taken).buffer(0)
    low = shapely.union_all([g for g in getattr(low, "geoms", [low]) if g.geom_type == "Polygon" and g.area >= 0.5])
    if not low.is_empty: out.append((low, levels[order[-1]]))
    return out

def wall_faces(tw, nw):
    """Group mesh wall triangles into planar faces; per triangle: tangent, face start and length."""
    ang = np.degrees(np.arctan2(nw[:, 1], nw[:, 0])) % 360; tan = np.c_[-nw[:, 1], nw[:, 0]]; tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-9
    cen = tw.mean(1)[:, :2]; face = np.full(len(tw), -1); nf = 0
    o = np.argsort(ang); groups, cur = [], [o[0]]
    for a_, b_ in zip(o[:-1], o[1:]):
        if ang[b_] - ang[a_] > 5: groups.append(cur); cur = []
        cur.append(b_)
    groups.append(cur)
    if len(groups) > 1 and (ang[groups[0][0]] + 360 - ang[groups[-1][-1]]) <= 5: groups[0] = groups[-1] + groups[0]; groups.pop()
    S0, LEN, TAN = np.zeros(len(tw)), np.zeros(len(tw)), np.zeros((len(tw), 2))
    for g in groups:
        g = np.array(g); nm = nw[g, :2].mean(0); nm /= np.linalg.norm(nm) + 1e-9; tg = np.array([-nm[1], nm[0]])
        d = cen[g] @ nm; od = np.argsort(d); sub, cur = [], [g[od[0]]]
        for a_, b_ in zip(od[:-1], od[1:]):
            if d[b_] - d[a_] > 0.4: sub.append(cur); cur = []
            cur.append(g[b_])
        sub.append(cur)
        for q in sub:
            q = np.array(q); s = tw[q][:, :, :2] @ tg; lo, hi = s.min(1), s.max(1); oo = np.argsort(lo); run, end = [q[oo[0]]], hi[oo[0]]
            runs = []
            for k in oo[1:]:
                if lo[k] > end + 0.5: runs.append(run); run = []
                run.append(q[k]); end = max(end, hi[k])
            runs.append(run)
            for r in runs:
                r = np.array(r); s = tw[r][:, :, :2] @ tg
                S0[r] = s.min(); LEN[r] = s.max() - s.min(); TAN[r] = tg
    return TAN, S0, LEN

def ring_uv(fp, pts, bay, max_turn=20.0):
    """Bays along the roofprint outline: the ring is cut into runs at corners sharper than max_turn degrees
    (a curved wall stays one run); each run holds a whole number of bays. Returns u per point, run length."""
    ring = max(getattr(fp, "geoms", [fp]), key=lambda q: q.area).exterior; C = np.asarray(ring.coords)[:-1, :2]
    d = np.roll(C, -1, 0) - C; a = np.degrees(np.arctan2(d[:, 1], d[:, 0])); turn = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
    br = np.where(turn > max_turn)[0]; st = br[0] if len(br) else 0
    C = np.roll(C, -st, 0); ring = shapely.LineString(np.r_[C, C[:1]]); L = ring.length
    seg = np.hypot(*(np.roll(C, -1, 0) - C).T); cum = np.r_[0, np.cumsum(seg)]
    d = np.roll(C, -1, 0) - C; a = np.degrees(np.arctan2(d[:, 1], d[:, 0])); turn = np.abs((a - np.roll(a, 1) + 180) % 360 - 180)
    starts = cum[:-1][turn > max_turn] if (turn > max_turn).any() else np.array([0.0])
    ends = np.r_[starts[1:], L]
    pts = pts.reshape(-1, 3); s = shapely.line_locate_point(ring, shapely.points(pts[:, :2])).reshape(-1, 3)
    lo = s.min(1, keepdims=True); s = np.where(s - lo > L / 2, s - L, s)              # triangles across the ring start
    run = np.clip(np.searchsorted(starts, s.mean(1), side="right") - 1, 0, len(starts) - 1)
    rl = (ends - starts)[run]; nb = np.maximum(1, np.round(rl / bay))
    u = (s - starts[run][:, None]) / (rl / nb)[:, None]
    return u.ravel(), np.repeat(rl, 3), shapely.distance(ring, shapely.points(pts[:, :2])).reshape(-1, 3).max(1)

# ------------------------------------------------------------------ drawing
def material(SWD, name, Hp, ppm_h, ppm_v, metres):
    """Brightness grain from an AI swatch at its real-world scale (swatch = `metres` wide), mean 1."""
    if not SWD or not os.path.exists(f"{SWD}/{name}.jpg"): return None
    s = np.asarray(Image.open(f"{SWD}/{name}.jpg").convert("L"), np.float32)
    s = s / (cv2.GaussianBlur(s, (0, 0), 40) + 1); w = max(4, int(round(metres * ppm_h))); h = max(4, int(round(metres * ppm_v)))
    s = cv2.resize(s, (w, h), interpolation=cv2.INTER_AREA)
    reps = (int(np.ceil(Hp / h)) + 1, int(np.ceil(FPX / w)) + 1)
    return np.tile(s, reps)[:Hp, :FPX]

def draw_strip(kind, P, Hm, ppm_v, SWD, mat, seed, rows=None):
    """One bay wide, ground (bottom) to Hm (top). Returns uint8 image."""
    ppm_h = FPX / P["bay"]; Hp = max(8, int(round(Hm * ppm_v))); rng = np.random.default_rng(seed)
    Cw, Cg = np.array(P["wall"], np.float32), np.array(P["glass"], np.float32)
    img = np.ones((Hp, FPX, 3), np.float32) * Cw
    grain = material(SWD, mat, Hp, ppm_h, ppm_v, {"brick": 0.8, "clapboard": 10, "vinyl": 1.0, "concrete": 4, "stone": 4, "metal": 3}.get(mat, 3))
    if grain is not None: img *= (1 + {"brick": 0.45, "vinyl": 0.12}.get(mat, 0.3) * (grain - 1))[..., None]
    row = lambda z: int(round(Hp - z * ppm_v)); col = lambda u: int(round(u * FPX))
    def box(z0, z1, u0, u1, c, mul=False):
        r0, r1, c0, c1 = max(row(z1), 0), min(row(z0), Hp), max(col(u0), 0), min(col(u1), FPX)
        if r1 > r0 and c1 > c0:
            if mul: img[r0:r1, c0:c1] *= c
            else: img[r0:r1, c0:c1] = c
    def glass(z0, z1, u0, u1, base):
        r0, r1, c0, c1 = max(row(z1), 0), min(row(z0), Hp), max(col(u0), 0), min(col(u1), FPX)
        if r1 <= r0 or c1 <= c0: return
        g = np.linspace(1.25, 0.8, r1 - r0)[:, None, None] * base * rng.uniform(0.9, 1.1)
        img[r0:r1, c0:c1] = g
        if rng.random() < 0.3: img[r0:r0 + max(1, (r1 - r0) // 3), c0:c1] = np.array([0.82, 0.8, 0.74]) * rng.uniform(0.8, 1.0)   # blind
    floors = [(0.0, P["gh"])]
    while floors[-1][1] + 0.5 < Hm: floors.append((floors[-1][1], floors[-1][1] + P["fh"]))
    wf = P["wfrac"]; u0, u1 = 0.5 - wf / 2, 0.5 + wf / 2
    if kind == "office":
        for i, (z0, z1) in enumerate(floors):
            box(z0, z0 + 0.25, 0, 1, 0.82, mul=True)                                  # slab edge
            if i == 0 and P["gh"] >= 4:                                                # storefront
                glass(0.35, z1 - 0.9, 0.06, 0.94, Cg * 0.8); box(z1 - 0.9, z1 - 0.7, 0, 1, 0.7, mul=True)
                box(0.35, z1 - 0.9, 0.49, 0.51, Cw * 0.6)
            else:
                glass(z0 + 0.9, z1 - 0.45, u0, u1, Cg)
                box(z0 + 0.85, z0 + 0.9, u0 - 0.02, u1 + 0.02, Cw * 1.05)               # sill
                if wf * P["bay"] > 1.3: box(z0 + 0.9, z1 - 0.45, 0.495, 0.505, Cw * 0.55)  # mullion
        box(Hm - P["top"], Hm, 0, 1, 1.08, mul=True)                                   # parapet band
    else:
        box(0, 0.7, 0, 1, np.array([0.52, 0.47, 0.44]))                               # brick/stone foundation
        trim = np.array([0.93, 0.93, 0.9])
        for i, (z0, z1) in enumerate(floors):
            s0 = z0 + (1.5 if i == 0 else 0.8); s1 = s0 + 1.5
            if s1 > Hm - 0.2 or (rows is not None and i >= rows): break
            box(s0 - 0.12, s1 + 0.15, u0 - 0.06, u1 + 0.06, trim)                       # casing
            glass(s0, s1, u0, u1, Cg)
            box((s0 + s1) / 2 - 0.03, (s0 + s1) / 2 + 0.03, u0, u1, trim)               # meeting rail
            box(s0 - 0.18, s0 - 0.12, u0 - 0.09, u1 + 0.09, trim * 0.92)                # sill
        box(Hm - 0.35, Hm - 0.05, 0, 1, trim * 0.95)                                    # frieze board
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


# ------------------------------------------------------------------ orthos
class Years:
    """Ortho mosaics of several years on one pixel grid (uint8 in memory), colour-matched to a reference year."""

    def __init__(self, paths, ref="2023"):
        import rasterio
        self.O, self.gain, self.bias = {}, {}, {}
        T = None
        for y, p in sorted(paths.items()):
            with rasterio.open(p) as r:
                if T is not None and (r.transform != T or (r.height, r.width) != shape):
                    raise ValueError(f"{p} is not on the same grid as the other years")
                T, shape = r.transform, (r.height, r.width)
                self.O[y] = r.read([1, 2, 3])
        self.T, self.px, (self.H, self.W) = T, T.a, shape
        self.ref = ref if ref in self.O else sorted(self.O)[-1]
        rng = np.random.default_rng(0)
        i = rng.integers(0, self.H, 200000)
        j = rng.integers(0, self.W, 200000)
        R = self.O[self.ref][:, i, j].astype(np.float32) / 255
        for y, O in self.O.items():  # match colours to the reference year (mean/std per channel)
            o = O[:, i, j].astype(np.float32) / 255
            ok = (o.sum(0) > 0) & (R.sum(0) > 0)  # ignore no-data
            g = R[:, ok].std(1) / (o[:, ok].std(1) + 1e-6)
            self.gain[y], self.bias[y] = g, R[:, ok].mean(1) - g * o[:, ok].mean(1)

    def to_px(self, xy):
        return (xy[:, 0] - self.T.c) / self.px - 0.5, (self.T.f - xy[:, 1]) / self.px - 0.5

    def sample(self, y, xy):
        c, r = self.to_px(xy)
        O = self.O[y]
        v = np.stack([map_coordinates(O[b], [r, c], order=1, mode="nearest") for b in range(3)], 1).astype(np.float32) / 255
        return np.clip(v * self.gain[y] + self.bias[y], 0, 1)


# ------------------------------------------------------------------ buildings
def prepare(at, t, fp):
    """One building: drop downward faces, rebuild spiky flat roofs as clean blocks, split roof and walls."""
    pid = at["PARENT_ID"]
    n, a = normals(t)
    keep = n[:, 2] > -0.3
    t, n, a = t[keep], n[keep], a[keep]
    zb = float(t[:, :, 2].min())
    c = t[:, :, :2].reshape(-1, 2).mean(0)
    roof = n[:, 2] > 0.3
    b = dict(pid=pid, src=str(at.get("SOURCE", "")), zb=zb, cx=float(c[0]), cy=float(c[1]),
             plan=float(at.get("PLAN_M2") or 0))
    pitched = a[roof & (n[:, 2] > 0.5) & (n[:, 2] < 0.95)].sum() / max(a[roof].sum(), 1e-6)
    b["geom"] = "mesh"
    if b["src"] != "ROOFER" and fp is not None and pitched < 0.45 and roof.any():
        try:
            rt, wt = [], []
            for poly, z in blocks(t[roof], a[roof], fp, zb):
                r_, w_ = prism(poly, zb, z)
                rt.append(r_)
                wt.append(w_)
            b["geom"], b["roof"], b["wall"] = "blocks", np.concatenate(rt), np.concatenate(wt)
        except Exception as e:  # keep the mesh when the clean rebuild fails
            b["block_error"] = repr(e)
    if b["geom"] == "mesh":
        b["roof"], b["wall"] = t[roof], t[~roof]
    b["rn"], b["ra"] = normals(b["roof"])
    b["wn"], b["wa"] = normals(b["wall"]) if len(b["wall"]) else (np.zeros((0, 3)), np.zeros(0))
    return b


_G = {}


def _prepare(job):
    return prepare(*job)


def _paint(i):
    return paint_one(_G["B"][i], _G)


def run(parents, FP, years, leans, box, swatches=None, grain="houses", workers=1, log=print):
    """parents: [(attrs, triangles)], FP: {pid: roofprint polygon}, leans: {year: {pid: {k_used}}}.
    Returns (list of painted buildings, summary)."""
    jobs = [(at, t, FP.get(at["PARENT_ID"])) for at, t in parents]
    pool = get_context("fork").Pool(workers) if workers > 1 else None
    B = pool.map(_prepare, jobs, chunksize=16) if pool else [prepare(*j) for j in jobs]
    if pool:
        pool.close()
    for b in B:
        b["k"] = {y: np.array(leans[y].get(b["pid"], {}).get("k_used", [0.0, 0.0])) for y in years.O}
        b["inbox"] = bool(box[0] <= b["cx"] < box[2] and box[1] <= b["cy"] < box[3])
    log(f"{len(B)} buildings, {sum(b['inbox'] for b in B)} in the tile, {sum(b['geom'] == 'blocks' for b in B)} rebuilt as clean blocks")
    T, px = years.T, years.px
    ZW, ZH = int(years.W * px / ZRES) + 1, int(years.H * px / ZRES) + 1

    def zcell(xy):
        return ((T.f - xy[:, 1]) / ZRES).astype(int).clip(0, ZH - 1), ((xy[:, 0] - T.c) / ZRES).astype(int).clip(0, ZW - 1)

    # z-buffers per year: highest surface seen in each ortho cell, with that year's lean
    ZB = {}
    for y in years.O:
        zbuf = np.full((ZH, ZW), -1e9, np.float32)
        for b in B:
            for tt, aa in ((b["roof"], b["ra"]), (b["wall"], b["wa"])):
                if len(tt):
                    s = samples(tt, aa, 0.3)
                    r, c = zcell(s[:, :2] + b["k"][y][None] * (s[:, 2:3] - b["zb"]))
                    np.maximum.at(zbuf, (r, c), s[:, 2].astype(np.float32))
        ZB[y] = zbuf
    # wall colours per facing direction (8 bins) and year; only walls that lean toward the camera and are not hidden
    WB = {}
    for b in [b for b in B if b["inbox"]]:
        wt, wn, wa = b["wall"], b["wn"], b["wa"]
        WB[b["pid"]] = {}
        if not len(wt):
            continue
        az = ((np.degrees(np.arctan2(wn[:, 1], wn[:, 0])) % 360 + 22.5) // 45).astype(int) % 8
        for y in years.O:
            ky = b["k"][y]
            kn = -(wn[:, 0] * ky[0] + wn[:, 1] * ky[1])
            use = np.where(kn >= 0.05)[0]
            if not len(use):
                continue
            n_ = np.clip(np.ceil(wa[use] / 0.25**2).astype(int), 3, 40000)
            ti = np.repeat(use, n_)
            s = samples(wt[use], wa[use], 0.25)
            r, c = zcell(s[:, :2] + ky[None] * (s[:, 2:3] - b["zb"]))
            tol = 0.4 + ZRES / max(float(np.median(kn[use])), 0.05)
            ok = (s[:, 2] >= ZB[y][r, c] - tol) & (s[:, 2] > b["zb"] + 2.5)  # visible; not cars, fences, hedges
            s, ti = s[ok], ti[ok]
            if len(s) < 15:
                continue
            col = years.sample(y, s[:, :2] + ky[None] * (s[:, 2:3] - b["zb"]))
            exg = col[:, 1] - (col[:, 0] + col[:, 2]) / 2
            for q in range(8):
                m = (az[ti] == q) & (exg < 0.03)
                if m.sum() >= 15:
                    WB[b["pid"]].setdefault(y, {})[q] = np.median(col[m], 0)
    WCOL, SUNBIN, RATIO = {}, {}, {}
    for y in years.O:
        lum = {q: [d[y][q].mean() for d in WB.values() if y in d and q in d[y]] for q in range(8)}
        med = {q: np.median(v) for q, v in lum.items() if len(v) >= 3 and q in (5, 6, 7)}  # the sun is to the south
        if not med:
            continue
        sb = max(med, key=med.get)
        lit = {(sb - 1) % 8, sb, (sb + 1) % 8}
        SUNBIN[y] = int(sb)
        rr = [np.median([d[y][q] for q in d[y] if q in lit], 0) / (np.median([d[y][q] for q in d[y] if q not in lit], 0) + 1e-3)
              for d in WB.values() if y in d and any(q in lit for q in d[y]) and any(q not in lit for q in d[y])]
        RATIO[y] = np.clip(np.median(rr, 0), 1.0, 4.0) if len(rr) >= 3 else np.array([1.6, 1.6, 1.4])
        for pid, d in WB.items():
            if y not in d:
                continue
            lc = [d[y][q] for q in d[y] if q in lit]
            WB[pid][y] = ("lit", np.median(lc, 0)) if lc else ("shadow", np.clip(np.median(list(d[y].values()), 0) * RATIO[y], 0, 1))
    for pid, d in WB.items():
        v = [d[y] for y in d if isinstance(d[y], tuple)]
        if v:
            nl = sum(t_ == "lit" for t_, _ in v)
            WCOL[pid] = (np.median([c_ for _, c_ in v], 0), f"ortho walls, {len(v)} years ({nl} sunlit, {len(v) - nl} shadow-corrected)")
    log(f"sun-facing wall bin per year (0=E, 2=N, 4=W, 6=S): {SUNBIN}")
    _G.update(B=B, years=years, ZB=ZB, WCOL=WCOL, FP=FP, zcell=zcell, swatches=swatches, grain=grain)
    idx = [i for i, b in enumerate(B) if b["inbox"]]
    if workers > 1:
        # a fresh fork so the workers see the shared state filled in above
        with get_context("fork").Pool(workers) as pool:
            out = pool.map(_paint, idx, chunksize=8)
    else:
        out = [_paint(i) for i in idx]
    _G.clear()
    summary = dict(sun_bin=SUNBIN, sunlit_shadow_ratio={y: np.round(r, 2).tolist() for y, r in RATIO.items()})
    return [o for o in out if o], summary


def paint_one(b, G):
    years, ZB, WCOL, FP, zcell = G["years"], G["ZB"], G["WCOL"], G["FP"], G["zcell"]
    pid = b["pid"]
    ref = years.ref
    k = b["k"][ref]
    rt, wt, wn = b["roof"], b["wall"], b["wn"]
    if not len(rt):
        return None
    # --- heights
    if b["geom"] == "blocks":
        lev = {}
        for z, a_ in zip(rt[:, 0, 2], b["ra"]):
            lev[round(z, 2)] = lev.get(round(z, 2), 0) + a_
        Hmain = max(lev, key=lev.get) - b["zb"]
    else:
        tops = []
        for tr in wt:
            for i, j in ((0, 1), (1, 2), (2, 0)):
                e = tr[[i, j]]
                if abs(e[0, 2] - e[1, 2]) < 0.2 and min(e[:, 2]) >= tr[:, 2].max() - 0.2 and np.hypot(*(e[1, :2] - e[0, :2])) > 0.5:
                    tops.append((e[:, 2].mean(), np.hypot(*(e[1, :2] - e[0, :2]))))
        if tops:
            z_, w_ = np.array(tops).T
            o = np.argsort(z_)
            cw = np.cumsum(w_[o])
            Hmain = float(z_[o][np.searchsorted(cw, cw[-1] / 2)]) - b["zb"]
        else:
            Hmain = float(np.percentile(rt[:, :, 2], 25)) - b["zb"]
    Htop = float(max(rt[:, :, 2].max(), wt[:, :, 2].max() if len(wt) else 0)) - b["zb"]
    Hmain = max(min(Hmain, Htop), 1.0)
    kind = "house" if (Hmain < 14 and (b["plan"] or 1e9) < 500) else "office"
    P = dict(TYPES[kind])
    P["wall"], P["glass"] = np.array(P["wall"]), np.array(P["glass"])
    src = {}
    roof_pts = rt.reshape(-1, 3)
    roof_col = np.median(years.sample(ref, roof_pts[:, :2] + k[None] * (roof_pts[:, 2:3] - b["zb"])), 0)
    if pid in WCOL:
        P["wall"] = np.clip(WCOL[pid][0], 0, 1)
        src["wall"] = WCOL[pid][1]
    else:
        if kind == "office":
            P["wall"] = 0.4 * roof_col + 0.6 * P["wall"]
        src["wall"] = "default for type"
    # --- storeys
    rows = None
    if kind == "house":
        sill = lambda i: P["gh"] + (i - 1) * P["fh"] + 0.8 if i else 1.5
        fits = lambda i, lim: sill(i) + 1.5 <= lim
        nf = sum(1 for i in range(6) if fits(i, Hmain - 0.2)) or 1
        rows = nf + (1 if Htop - Hmain >= 2.5 and fits(nf, Htop - 0.6) else 0)
        if (b["plan"] or 0) >= 60 and Htop >= 8.5:
            rows = max(rows, sum(1 for i in range(3) if fits(i, Htop - 0.4)))
        rows = max(1, min(rows, 4))
        nf = rows
    else:
        nf = max(1, int(round((Hmain - P["top"] - P["gh"]) / P["fh"])) + 1)
        if nf > 1:
            P["fh"] = (Hmain - P["top"] - P["gh"]) / (nf - 1)
        else:
            P["gh"] = max(2.5, Hmain - P["top"])
    warm = P["wall"][0] - P["wall"][2]
    if kind == "house":
        mat = "clapboard" if int(pid[:2], 16) % 3 else "vinyl"
    else:
        mat = "brick" if warm > 0.07 else "stone" if P["wall"].mean() > 0.62 else "concrete"
    grain = G["grain"] == "all" or (G["grain"] == "houses" and kind == "house")
    SWD = G["swatches"] if grain else None
    ppm_v = min(FPX / P["bay"], 4096 / max(Htop, 1))
    strip = draw_strip(kind, P, Htop, ppm_v, SWD, mat, int(pid[:8], 16), rows)
    jb = io.BytesIO()
    Image.fromarray(strip).save(jb, "JPEG", quality=88)
    meta = dict(type=kind, geometry=b["geom"], source=b["src"], eave_m=round(Hmain, 1), height_m=round(Htop, 1),
                floors=nf, storey_m=round(P["fh"], 2), ground_storey_m=round(P["gh"], 2), bay_m=P["bay"],
                window_share=round(P["wfrac"], 2), wall_rgb=[int(v * 255) for v in P["wall"]],
                glass_rgb=[int(v * 255) for v in P["glass"]], roof_rgb=[int(v * 255) for v in roof_col],
                material=mat if SWD else "plain", sources=src, k=[round(float(v), 3) for v in k])
    prims = []
    # --- roofs: lean-corrected ortho where visible, else flat roof colour
    bc = np.array([[1 / 3, 1 / 3, 1 / 3], [.7, .15, .15], [.15, .7, .15], [.15, .15, .7]])
    pts = np.einsum("pj,tjd->tpd", bc, rt).reshape(-1, 3)
    r, c = zcell(pts[:, :2] + k[None] * (pts[:, 2:3] - b["zb"]))
    vis = (pts[:, 2] >= ZB[ref][r, c] - 0.5).reshape(-1, 4).sum(1) >= 3
    if vis.any():
        tt = rt[vis].reshape(-1, 3)
        cc, rr = years.to_px(tt[:, :2] + k[None] * (tt[:, 2:3] - b["zb"]))
        c0, c1 = max(int(np.floor(cc.min())) - 2, 0), min(int(np.ceil(cc.max())) + 3, years.W)
        r0, r1 = max(int(np.floor(rr.min())) - 2, 0), min(int(np.ceil(rr.max())) + 3, years.H)
        if c1 > c0 + 1 and r1 > r0 + 1:
            crop = np.ascontiguousarray(np.moveaxis(years.O[ref][:, r0:r1, c0:c1], 0, -1))
            h0, w0 = crop.shape[:2]
            sc = min(1.0, 2048 / max(h0, w0))
            if sc < 1:
                crop = cv2.resize(crop, (int(w0 * sc), int(h0 * sc)), interpolation=cv2.INTER_AREA)
            jr = io.BytesIO()
            Image.fromarray(crop).save(jr, "JPEG", quality=85)
            uv = np.c_[(cc + 0.5 - c0) / (c1 - c0), (rr + 0.5 - r0) / (r1 - r0)]
            prims.append(dict(kind="roof", tri=rt[vis], uv=uv.reshape(-1, 3, 2), image=jr.getvalue(), repeat=False))
        else:
            vis[:] = False
    if (~vis).any():
        prims.append(dict(kind="roof", tri=rt[~vis], color=roof_col))
    # --- walls: u = whole bays per face, v = ground .. top of the building
    if len(wt):
        TAN, S0, LEN = wall_faces(wt, wn)
        nb = np.maximum(1, np.round(LEN / P["bay"]))
        bw = LEN / nb
        pp = wt.reshape(-1, 3)
        s = np.einsum("ij,ij->i", pp[:, :2], np.repeat(TAN, 3, 0))
        u = (s - np.repeat(S0, 3)) / np.repeat(bw, 3)
        u = np.where(np.repeat(LEN, 3) < 0.6 * P["bay"], 0.03, u)  # slivers: plain wall
        if pid in FP:  # walls on the roofprint outline: bays along the outline
            try:
                ur, rl, dist = ring_uv(FP[pid], wt, P["bay"])
                on = np.repeat(dist < 0.8, 3)
                ur = np.where(rl < 0.6 * P["bay"], 0.03, ur)
                u = np.where(on, ur, u)
            except Exception:
                pass
        v = (b["zb"] + Htop - pp[:, 2]) / Htop
        sh = np.repeat(0.7 + 0.3 * np.clip(wn @ SUN, 0, 1), 3)
        prims.append(dict(kind="wall", tri=wt, uv=np.c_[u, v].reshape(-1, 3, 2), shade=sh.reshape(-1, 3),
                          image=jb.getvalue(), repeat=True, color=P["wall"]))
    return dict(pid=pid, cx=b["cx"], cy=b["cy"], zb=b["zb"], meta=meta, prims=prims, strip=strip)
