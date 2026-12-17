"""Rebuild a building as flat height tiers from LiDAR (or one flat block with --flat).

usage: python fix_tiers.py WORKSPACE KEY [--name tiers] [--footprint plan|roofprint]
          [--ref top|dsm] [--tol 1.0] [--min-area 6] [--flat]
          [--from-fix NAME --piece N]

KEY: building PARENT_ID, or RP<STRUCT_ID> for a missed roofprint (footprint =
roofprint minus existing plans, --ref dsm and --flat recommended for dark or
unclassified roofs).
--from-fix NAME --piece N: rebuild only piece N of an earlier fix (e.g. one
house of a split) and keep the other pieces as they are.
Output: WORKSPACE/fixes/KEY/NAME/after_*.obj, regions.json, metrics.json.
"""

import argparse, json, shutil
from pathlib import Path

import numpy as np
import shapely as sh
from scipy import ndimage as ndi

from common import (base, from_manifold, jdump, manifold_ok, polygonize, prism, read_obj,
                    roof_shape, score, volume, write_obj, ws_path)


def levels_from(h, tol, min_cells):
    """Height levels: peaks of the height histogram with enough area."""
    lo, hi = np.floor(h.min()), np.ceil(h.max()) + 0.01
    step = tol / 4
    bins = np.arange(lo, hi + step, step)
    hist, _ = np.histogram(h, bins)
    sm = ndi.gaussian_filter1d(hist.astype(float), 1.0)
    peaks = [i for i in range(len(sm)) if sm[i] > 0 and sm[i] >= sm[max(i - 1, 0)] and sm[i] >= sm[min(i + 1, len(sm) - 1)]]
    cand = []
    for i in peaks:
        c = (bins[i] + bins[i + 1]) / 2
        mass = int(((h > c - tol / 2) & (h <= c + tol / 2)).sum())
        if mass >= min_cells:
            cand.append((mass, c))
    cand.sort(reverse=True)
    keep = []
    for mass, c in cand:
        if all(abs(c - k) >= tol for k in keep):
            keep.append(c)
    if not keep:
        keep = [float(np.median(h))]
    return np.array(sorted(keep))


def tiers(fp, ref, dem, base_z, tol, min_area, flat, origin):
    r0, r1, c0, c1 = ref.window(fp.bounds, pad=1.0)
    X, Y = ref.centres(r0, r1, c0, c1)
    inside = sh.contains_xy(fp, X, Y)
    if inside.sum() < 4:
        raise SystemExit("footprint too small")
    h = ref.a[r0:r1, c0:c1].astype(float)
    g = dem.a[r0:r1, c0:c1].astype(float)
    good = np.isfinite(h) & (h - g > 1.0)
    cover = (good & inside).sum() / inside.sum()
    if cover < 0.2:
        raise SystemExit(f"only {cover:.0%} of the footprint has roof returns in this reference; try --ref dsm")
    idx = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
    h = h[tuple(idx)]
    h = ndi.median_filter(h, size=3)
    cell = ref.cell
    vals = h[inside]
    if flat:
        lv = np.array([float(np.median(vals[np.isfinite(vals)]))])
    else:
        lv = levels_from(vals, tol, max(4, int(min_area / cell**2)))
    lab = np.abs(h[..., None] - lv).argmin(-1)
    lab[~inside] = -1
    # Remove specks smaller than min_area; give their cells to the nearest kept tier.
    min_cells = max(1, int(min_area / cell**2))
    for _ in range(2):
        keep = np.zeros(lab.shape, bool)
        for k in range(len(lv)):
            comp, n = ndi.label(lab == k)
            if n:
                sizes = np.bincount(comp.ravel())
                big = sizes >= min_cells
                big[0] = False
                keep |= big[comp]
        if keep[inside].all():
            break
        idx = ndi.distance_transform_edt(~keep, return_distances=False, return_indices=True)
        lab = np.where(inside, lab[tuple(idx)], -1)
    # Refine each level to the median of its cells.
    used = [k for k in range(len(lv)) if (lab == k).any()]
    lv = np.array([np.median(h[lab == k]) for k in used])
    remap = {k: i for i, k in enumerate(used)}
    lab = np.vectorize(lambda v: remap.get(v, -1))(lab) if len(used) else lab
    order = np.argsort(lv)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    lab = np.where(lab >= 0, rank[np.maximum(lab, 0)], -1)
    lv = lv[order]
    x0 = X[0, 0] - cell / 2
    y0 = Y[0, 0] + cell / 2
    solid, regions, prev = None, [], base_z
    for i, L in enumerate(lv):
        if i == 0:
            reg = fp
        else:
            reg = polygonize(lab >= i, x0, y0, cell, simplify=0.35).intersection(fp)
            reg = sh.make_valid(reg)
            parts = [p for p in getattr(reg, "geoms", [reg]) if p.geom_type == "Polygon" and p.area >= min_area]
            if not parts:
                prev = L
                continue
            reg = sh.MultiPolygon(parts) if len(parts) > 1 else parts[0]
        s = prism(reg, prev, L, origin)
        if s is None:
            continue
        solid = s if solid is None else solid + s
        regions.append(dict(level_m=round(float(L), 2), area_m2=round(reg.area, 1), wkt=reg.wkt))
        prev = L
    return solid, regions, lv, cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key")
    ap.add_argument("--name")
    ap.add_argument("--footprint", choices=["plan", "roofprint"])
    ap.add_argument("--ref", choices=["top", "dsm"])
    ap.add_argument("--tol", type=float, default=1.0, help="minimum height step between tiers (m)")
    ap.add_argument("--min-area", type=float, default=6.0, help="smallest tier or rooftop block kept (m2)")
    ap.add_argument("--flat", action="store_true", help="one flat roof at the median height")
    ap.add_argument("--allow-sloped", default="",
                    help="reason, required to tier/flatten a roof whose LiDAR is mostly sloped")
    ap.add_argument("--from-fix")
    ap.add_argument("--piece", type=int)
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    is_rp = a.key.startswith("RP")
    ref_name = a.ref or ("dsm" if is_rp else "top")
    ref = B[ref_name]
    name = a.name or ("flat" if a.flat else "tiers") + (f"_p{a.piece}" if a.from_fix else "")
    out = ws / "fixes" / a.key / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    keep_pieces = []
    if a.from_fix:
        src = ws / "fixes" / a.key / a.from_fix
        regs = json.loads((src / "regions.json").read_text())
        fp = sh.from_wkt(regs[a.piece]["wkt"])
        pieces = sorted(src.glob("after_*.obj"))
        V0, F0 = read_obj(src / f"after_{a.piece}.obj")
        base_z = V0[:, 2].min()
        for p in pieces:
            if p.name != f"after_{a.piece}.obj":
                keep_pieces.append(p)
        before_meshes = [read_obj(p) for p in pieces]
        before_fp = sh.union_all([sh.from_wkt(r["wkt"]) for r in regs])
        carried = [r for i, r in enumerate(regs) if i != a.piece]
    elif is_rp:
        rid = a.key[2:]
        rp = next(r for r in B["roofprints"] if str(r["id"]) == rid)
        others = [p for b, p in B["plans"].items() if p.intersects(rp["geom"])]
        fp = rp["geom"].difference(sh.union_all(others).buffer(0.2)) if others else rp["geom"]
        fp = sh.make_valid(fp)
        if fp.geom_type == "MultiPolygon":
            fp = max(fp.geoms, key=lambda g: g.area)
        r0, r1, c0, c1 = B["dem"].window(fp.bounds)
        X, Y = B["dem"].centres(r0, r1, c0, c1)
        base_z = float(np.nanmedian(B["dem"].a[r0:r1, c0:c1][sh.contains_xy(fp, X, Y)]))
        before_meshes = [B["meshes"][b] for b, p in B["plans"].items() if p.intersects(fp)]
        before_fp = fp
        carried = []
    else:
        V0, F0 = B["meshes"][a.key]
        base_z = V0[:, 2].min()
        fp = B["plans"][a.key]
        if a.footprint == "roofprint":
            hits = [r["geom"] for r in B["roofprints"] if r["geom"].intersects(fp)]
            fp = sh.make_valid(sh.union_all(hits)) if hits else fp
        before_meshes = [(V0, F0)]
        before_fp = B["plans"][a.key]
        carried = []

    shape = roof_shape(fp, ref, B["dem"])
    if shape["grid_cover"] < 0.95:
        raise SystemExit(f"REFUSED: only {shape['grid_cover']:.0%} of the footprint lies inside the LiDAR grids "
                         "(tile or survey edge); the rest would be invented. Reject this candidate.")
    if shape["sloped_frac"] > 0.35 and not a.allow_sloped:
        raise SystemExit(f"REFUSED: {shape['sloped_frac']:.0%} of the roof slopes 12-60 degrees (gable, hip or "
                         "mansard). Tiers or a flat block would turn it into steps. Reject this candidate with reason "
                         "'sloped roof; needs a roof fit', unless the aerial shows a flat roof (then --allow-sloped \"why\").")
    c = fp.centroid
    origin = np.array([np.floor(c.x), np.floor(c.y), np.floor(base_z)])
    solid, regions, lv, cover = tiers(fp, ref, B["dem"], base_z, a.tol, a.min_area, a.flat, origin)
    if solid is None:
        raise SystemExit("no solid built")
    ok = manifold_ok(solid)
    V, F = from_manifold(solid, origin)
    files = []
    i = 0
    for p in keep_pieces:
        shutil.copy(p, out / f"after_{i}.obj")
        files.append(out / f"after_{i}.obj")
        i += 1
    write_obj(out / f"after_{i}.obj", V, F)
    files.append(out / f"after_{i}.obj")
    eval_fp = sh.union_all([before_fp, fp])
    before = score(before_meshes, eval_fp, ref, B["dem"])
    after_meshes = [read_obj(p) for p in files]
    after = score(after_meshes, eval_fp, ref, B["dem"])
    regs = carried + [dict(level_m=r["level_m"], area_m2=r["area_m2"], wkt=r["wkt"], tier=True) for r in regions]
    if not a.from_fix:
        regs = [dict(label="footprint", wkt=fp.wkt)] + [dict(r, label=f"tier {r['level_m']} m") for r in regions[1:]]
    else:
        regs = carried + [dict(label=f"piece {a.piece} rebuilt", wkt=fp.wkt)]
    jdump(out / "regions.json", regs)
    m = dict(key=a.key, fix=name, method="flat" if a.flat else "tiers", ref=ref_name, tol=a.tol,
             min_area=a.min_area, levels_m=[round(float(x), 2) for x in lv], roof_cover=round(float(cover), 3),
             base_z=round(float(base_z), 2), manifold=bool(ok), shape=shape, allow_sloped=a.allow_sloped, volume_m3=round(volume(V, F), 1),
             before=before, after=after, pieces=len(files))
    jdump(out / "metrics.json", m)
    print(json.dumps({k: m[k] for k in ("fix", "levels_m", "manifold", "pieces")}),
          f"\nMAE before {before.get('mae_m')} m -> after {after.get('mae_m')} m "
          f"(p90 {before.get('p90_m')} -> {after.get('p90_m')})\n-> {out}")


if __name__ == "__main__":
    main()
