"""Score final roof surfaces of one or more runs against the SAME class 6 point set.

For each sampled point, interpolate the top modelled roof (upward roof triangles from
buildings.gpkg) at its XY and take |z_point - z_roof|. Per-parent MAE uses parents with
>= 25 scored points. Points outside every roof triangle are skipped.

usage: python rescore.py POINTS.laz CLASSES xmin ymin xmax ymax RUN_GPKG [RUN_GPKG ...]
  CLASSES: comma list of classes treated as building returns, e.g. 6  or  6,64
"""
import sys, statistics as st, collections
import numpy as np, laspy, shapely
from osgeo import ogr

laz, classes = sys.argv[1], [int(c) for c in sys.argv[2].split(",")]
box = list(map(float, sys.argv[3:7])); gpkgs = sys.argv[7:]
las = laspy.read(laz)
m = np.isin(np.asarray(las.classification), classes)
x, y, z = np.asarray(las.x)[m], np.asarray(las.y)[m], np.asarray(las.z)[m]
inb = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
x, y, z = x[inb], y[inb], z[inb]
idx = np.random.default_rng(0).choice(len(x), size=min(2_000_000, len(x)), replace=False)
x, y, z = x[idx], y[idx], z[idx]
pts = shapely.points(x, y)

for g in gpkgs:
    ds = ogr.Open(g); lyr = ds.GetLayerByName("roof_triangles")
    tri, pid = [], []
    for f in lyr:
        ring = f.GetGeometryRef().GetGeometryRef(0)
        tri.append([ring.GetPoint(i) for i in range(3)]); pid.append(f.GetField("PARENT_ID"))
    tri = np.asarray(tri)                                  # (T, 3, 3)
    hmap = {f.GetField("PARENT_ID"): f.GetField("MEAN_H_M") for f in ds.GetLayerByName("buildings")}
    polys = shapely.polygons(tri[:, :, :2])
    tree = shapely.STRtree(polys)
    pi, ti = tree.query(pts, predicate="intersects")
    a, b, c = tri[ti, 0], tri[ti, 1], tri[ti, 2]
    px, py = x[pi], y[pi]
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(det) > 1e-12
    l1 = np.where(ok, ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / np.where(ok, det, 1), np.nan)
    l2 = np.where(ok, ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / np.where(ok, det, 1), np.nan)
    zr = l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2]
    # top surface per point
    top = collections.defaultdict(lambda: (-1e9, None))
    for p, zz, t in zip(pi.tolist(), zr.tolist(), ti.tolist()):
        if zz == zz and zz > top[p][0]:
            top[p] = (zz, pid[t])
    outl = shapely.union_all([shapely.from_wkb(bytes(f.GetGeometryRef().ExportToWkb())) for f in ds.GetLayerByName("buildings")]).boundary
    shapely.prepare(outl)
    ps = np.array(list(top.keys())); res = np.array([z[p] - top[p][0] for p in ps])
    for lab, sel in (("ABOVE >1 m", res > 1), ("BELOW >1 m", res < -1), ("within 30 cm", np.abs(res) < .3)):
        q = ps[sel][:200000]
        d = shapely.distance(shapely.points(x[q], y[q]), outl)
        print(f"   {lab:13s}: {100*np.mean(d < 1):5.1f}% within 1 m of outline edge, median edge distance {np.median(d):.2f} m")
    per = collections.defaultdict(list); sgn = collections.defaultdict(list)
    for p, (zz, par) in top.items():
        per[par].append(abs(z[p] - zz)); sgn[par].append(z[p] - zz)
    mae = {k: float(np.mean(v)) for k, v in per.items() if len(v) >= 25}
    vals = list(mae.values())
    print(f"== {g}  points scored {len(top):,} of {len(x):,} | parents {len(vals)} | median per-parent MAE {100*st.median(vals):.1f} cm | p90 {100*np.percentile(vals,90):.1f} cm")
    for lo, hi, lab in ((0, 6, "<6 m"), (6, 10, "6-10 m"), (10, 15, "10-15 m"), (15, 25, "15-25 m"), (25, 1e9, ">25 m")):
        v = [mae[k] for k in mae if hmap.get(k) is not None and lo <= hmap[k] < hi]
        if v: print(f"     {lab:8s} n={len(v):4d} median {100*st.median(v):6.1f} cm")
        if v:
            r = np.concatenate([np.asarray(sgn[k]) for k in mae if hmap.get(k) is not None and lo <= hmap[k] < hi])
            print(f"              points >1 m ABOVE roof {100*np.mean(r > 1):5.1f}% | >1 m BELOW roof {100*np.mean(r < -1):5.1f}% | within 30 cm {100*np.mean(np.abs(r) < .3):5.1f}%")
