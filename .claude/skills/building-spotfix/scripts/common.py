"""Shared loading, rasterizing, scoring and mesh helpers for building spot fixes."""

import json, pickle, sys, warnings
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import gdal, ogr

gdal.UseExceptions()
ogr.UseExceptions()
warnings.filterwarnings("ignore", category=FutureWarning)

CELL = 0.5


def ws_path(ws):
    ws = Path(ws)
    if not (ws / "config.json").exists():
        sys.exit(f"no config.json in {ws}; run prepare.py first")
    return ws


def cfg(ws):
    return json.loads((Path(ws) / "config.json").read_text())


_BASE = {}


def base(ws):
    """Everything prepare.py cached: meshes, plans, attrs, roofprints, parcels, grids."""
    ws = str(Path(ws).resolve())
    if ws not in _BASE:
        with open(Path(ws) / "cache" / "base.pkl", "rb") as f:
            _BASE[ws] = pickle.load(f)
    return _BASE[ws]


# ---------------------------------------------------------------- grids


class Grid:
    """North-up raster: origin (x0, y0) is the top-left corner."""

    def __init__(self, a, x0, y0, cell=CELL):
        self.a, self.x0, self.y0, self.cell = a, x0, y0, cell

    def window(self, bounds, pad=0.0):
        xmin, ymin, xmax, ymax = bounds
        c0 = max(0, int(np.floor((xmin - pad - self.x0) / self.cell)))
        c1 = min(self.a.shape[1], int(np.ceil((xmax + pad - self.x0) / self.cell)))
        r0 = max(0, int(np.floor((self.y0 - ymax - pad) / self.cell)))
        r1 = min(self.a.shape[0], int(np.ceil((self.y0 - ymin + pad) / self.cell)))
        return r0, r1, c0, c1

    def centres(self, r0, r1, c0, c1):
        xs = self.x0 + (np.arange(c0, c1) + 0.5) * self.cell
        ys = self.y0 - (np.arange(r0, r1) + 0.5) * self.cell
        return np.meshgrid(xs, ys)


def read_tif(path):
    ds = gdal.Open(str(path))
    gt = ds.GetGeoTransform()
    b = ds.GetRasterBand(1)
    a = b.ReadAsArray().astype(np.float64)
    nd = b.GetNoDataValue()
    if nd is not None:
        a[a == nd] = np.nan
    return Grid(a, gt[0], gt[3], gt[1])


# ---------------------------------------------------------------- meshes


def mesh_top(V, F, X, Y):
    """Highest upward-facing model surface at each XY (nan where no roof)."""
    out = np.full(X.shape, np.nan)
    if len(F) == 0:
        return out
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    T = T[n[:, 2] > 1e-9]
    if not len(T):
        return out
    x0, y0 = X[0, 0], Y[0, 0]
    cell = X[0, 1] - X[0, 0] if X.shape[1] > 1 else CELL
    flat = out.ravel()
    lo = T[:, :, :2].min(1)
    hi = T[:, :, :2].max(1)
    c0 = np.clip(np.ceil((lo[:, 0] - x0) / cell - 1e-9), 0, X.shape[1]).astype(int)
    c1 = np.clip(np.floor((hi[:, 0] - x0) / cell + 1e-9) + 1, 0, X.shape[1]).astype(int)
    r0 = np.clip(np.ceil((y0 - hi[:, 1]) / cell - 1e-9), 0, X.shape[0]).astype(int)
    r1 = np.clip(np.floor((y0 - lo[:, 1]) / cell + 1e-9) + 1, 0, X.shape[0]).astype(int)
    nc, nr = np.maximum(c1 - c0, 0), np.maximum(r1 - r0, 0)
    cnt = nc * nr
    keep = cnt > 0
    T, c0, r0, nc, cnt = T[keep], c0[keep], r0[keep], nc[keep], cnt[keep]
    for s in range(0, len(T), 20000):
        sl = slice(s, s + 20000)
        k = np.repeat(np.arange(len(T[sl])), cnt[sl])
        start = np.repeat(np.cumsum(cnt[sl]) - cnt[sl], cnt[sl])
        j = np.arange(len(k)) - start
        cc = c0[sl][k] + j % nc[sl][k]
        rr = r0[sl][k] + j // nc[sl][k]
        px = x0 + cc * cell
        py = y0 - rr * cell
        a, b, c = T[sl][k, 0], T[sl][k, 1], T[sl][k, 2]
        det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        ok = np.abs(det) > 1e-12
        det = np.where(ok, det, 1)
        l1 = ((b[:, 1] - c[:, 1]) * (px - c[:, 0]) + (c[:, 0] - b[:, 0]) * (py - c[:, 1])) / det
        l2 = ((c[:, 1] - a[:, 1]) * (px - c[:, 0]) + (a[:, 0] - c[:, 0]) * (py - c[:, 1])) / det
        l3 = 1 - l1 - l2
        e = -1e-7
        inside = ok & (l1 >= e) & (l2 >= e) & (l3 >= e)
        z = l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2]
        idx = (rr * X.shape[1] + cc)[inside]
        z = z[inside]
        cur = flat[idx]
        np.fmax.at(flat, idx, z)
    return out


def score(meshes, footprint, ref, dem=None):
    """Roof error of model top vs LiDAR top on 0.5 m cells inside footprint.

    meshes: list of (V, F). ref: Grid of LiDAR top heights."""
    r0, r1, c0, c1 = ref.window(footprint.bounds, pad=1.0)
    X, Y = ref.centres(r0, r1, c0, c1)
    inside = sh.contains_xy(footprint, X, Y)
    top = np.full(X.shape, np.nan)
    for V, F in meshes:
        top = np.fmax(top, mesh_top(V, F, X, Y))
    lid = ref.a[r0:r1, c0:c1]
    n = int(inside.sum())
    has_ref = inside & np.isfinite(lid)
    both = has_ref & np.isfinite(top)
    d = (top - lid)[both]
    res = dict(
        cells=n,
        lidar_cover=round(float(has_ref.sum() / max(n, 1)), 3),
        model_cover=round(float((inside & np.isfinite(top)).sum() / max(n, 1)), 3),
        compared=int(both.sum()),
    )
    if len(d):
        res.update(
            mae_m=round(float(np.abs(d).mean()), 3),
            p90_m=round(float(np.quantile(np.abs(d), 0.9)), 3),
            bias_m=round(float(np.median(d)), 3),
            under_1m=round(float((d < -1).mean()), 3),
            over_1m=round(float((d > 1).mean()), 3),
        )
    if dem is not None and has_ref.any():
        g = dem.a[r0:r1, c0:c1][has_ref]
        res["roof_agl_max_m"] = round(float(np.nanquantile(lid[has_ref] - g, 0.98)), 2)
    return res


def volume(V, F):
    T = V[F]
    return float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6)


def write_obj(path, V, F, origin=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write("# absolute EPSG:6348 metres, NAVD88 heights\n")
        for v in V:
            f.write(f"v {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}\n")
        for t in F + 1:
            f.write(f"f {t[0]} {t[1]} {t[2]}\n")


def read_obj(path):
    V, F = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("v "):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(x.split("/")[0]) - 1 for x in line.split()[1:4]])
    return np.array(V), np.array(F, dtype=np.int64)


def to_manifold(V, F, origin):
    import manifold3d as m3

    mesh = m3.Mesh(
        vert_properties=np.ascontiguousarray((V - origin).astype(np.float32)),
        tri_verts=np.ascontiguousarray(F.astype(np.uint32)),
    )
    mesh.merge()
    return m3.Manifold(mesh)


def from_manifold(m, origin):
    mesh = m.to_mesh()
    V = np.asarray(mesh.vert_properties)[:, :3].astype(np.float64) + origin
    F = np.asarray(mesh.tri_verts).astype(np.int64)
    return V, F


def prism(poly, z0, z1, origin):
    """Extrude a shapely Polygon/MultiPolygon between z0 and z1 (absolute)."""
    import manifold3d as m3

    polys = [poly] if poly.geom_type == "Polygon" else list(poly.geoms)
    out = None
    for p in polys:
        if p.is_empty or p.area < 0.05:
            continue
        p = sh.orient_polygons(p)
        rings = [np.asarray(p.exterior.coords)[:-1] - origin[:2]]
        rings += [np.asarray(r.coords)[:-1] - origin[:2] for r in p.interiors]
        cs = m3.CrossSection([r.astype(np.float64) for r in rings])  # holes CW, positive fill
        s = m3.Manifold.extrude(cs, float(z1 - z0)).translate((0.0, 0.0, float(z0 - origin[2])))
        out = s if out is None else out + s
    return out


def manifold_ok(m):
    import manifold3d as m3

    return m.status() == m3.Error.NoError and not m.is_empty()


def polygonize(mask, x0, y0, cell, simplify=0.3):
    """Boolean raster (row 0 = north edge at y0) to a shapely geometry."""
    if not mask.any():
        return sh.Polygon()
    drv = gdal.GetDriverByName("MEM")
    ds = drv.Create("", mask.shape[1], mask.shape[0], 1, gdal.GDT_Byte)
    ds.SetGeoTransform((x0, cell, 0, y0, 0, -cell))
    ds.GetRasterBand(1).WriteArray(mask.astype(np.uint8))
    vd = ogr.GetDriverByName("Memory").CreateDataSource("")
    lyr = vd.CreateLayer("p")
    lyr.CreateField(ogr.FieldDefn("v", ogr.OFTInteger))
    gdal.Polygonize(ds.GetRasterBand(1), ds.GetRasterBand(1), lyr, 0)
    geoms = [sh.from_wkb(bytes(f.GetGeometryRef().ExportToWkb())) for f in lyr if f.GetField(0) == 1]
    g = sh.union_all(geoms)
    if simplify:
        g = g.simplify(simplify, preserve_topology=True)
    return sh.make_valid(g).buffer(0)


def label_of(geom):
    return geom.geom_type


def jdump(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=float))


def roof_shape(footprint, ref, dem):
    """How much LiDAR is there, and how sloped is the roof inside a footprint.

    grid_cover: share of cells inside any LiDAR grid (low = beyond the data edge).
    roof_cover: share of cells with a roof return more than 1 m above ground.
    sloped_frac: share of interior roof cells sloping 12-60 degrees (gables, hips,
    mansards). Vertical steps (parapets, rooftop plant) are > 60 degrees and do not count."""
    from scipy import ndimage as ndi

    r0, r1, c0, c1 = ref.window(footprint.bounds, pad=1.0)
    X, Y = ref.centres(r0, r1, c0, c1)
    inside = sh.contains_xy(footprint, X, Y)
    n = max(int(inside.sum()), 1)
    h = ref.a[r0:r1, c0:c1].astype(float)
    g = dem.a[r0:r1, c0:c1].astype(float)
    grid_cover = float((inside & np.isfinite(g)).sum() / n)
    good = np.isfinite(h) & np.isfinite(g) & (h - g > 1.0)
    roof_cover = float((inside & good).sum() / n)
    sloped = 0.0
    if (inside & good).sum() >= 20:
        idx = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
        f = ndi.median_filter(h[tuple(idx)], size=3)
        gy, gx = np.gradient(f, ref.cell)
        deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        core = footprint.buffer(-1.0)
        inner = sh.contains_xy(core, X, Y) & good if not core.is_empty else inside & good
        if inner.sum() >= 10:
            sloped = float(((deg > 12) & (deg < 60))[inner].mean())
    return dict(grid_cover=round(grid_cover, 3), roof_cover=round(roof_cover, 3), sloped_frac=round(sloped, 3))


class Lock:
    """Crude cross-process lock: an exclusive lock file next to the target."""

    def __init__(self, path, timeout=120):
        self.path, self.timeout = Path(str(path) + ".lock"), timeout

    def __enter__(self):
        import os, time

        t0 = time.time()
        while True:
            try:
                self.fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.time() - t0 > self.timeout:
                    try:
                        self.path.unlink()  # stale
                    except OSError:
                        pass
                time.sleep(0.2)

    def __exit__(self, *exc):
        import os

        os.close(self.fd)
        try:
            self.path.unlink()
        except OSError:
            pass
