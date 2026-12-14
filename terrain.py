"""Metric terrain and surface grids from staged survey points. GDAL CLI for export."""

from pathlib import Path
import argparse, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
import shapely as sh
from pyproj import CRS, Transformer
from tiles import Mosaic

CELL = 0.5
HALO = 48
LIMIT = 24
NODATA = -9999


def grid(bounds):
    a = np.array(bounds, float)
    if (
        a.shape != (4,)
        or not np.isfinite(a).all()
        or np.any(a[2:] <= a[:2])
        or np.any(a % CELL)
    ):
        raise ValueError("Use increasing projected bounds aligned to the 0.5 m lattice")
    return tuple((a / CELL).astype(int))


def pad(b, n):
    l, d, r, t = b
    return (l - n, d - n, r + n, t + n)


def survey(cache, bounds):
    grid(bounds)
    db = [json.loads(f.read_text()) for f in sorted(cache.glob("*/info.json"))]
    m = Mosaic(cache, db, pad(bounds, HALO))
    if not m.cover.covers(sh.box(*bounds)):
        raise ValueError("Incomplete core coverage")
    crs = None
    for s in m.stores:
        if s.meta.get("schema") != 2:
            raise ValueError("Need a schema 2 cache")
        src = CRS(s.meta["crs"])
        if not src.is_compound or len(src.sub_crs_list) != 2:
            raise ValueError("Need a compound survey CRS")
        h, v = src.sub_crs_list
        if (
            not h.is_projected
            or not v.is_vertical
            or v.to_epsg() is None
            or h.to_epsg() is None
            or h.to_epsg() != s.meta["epsg"]
            or any(a.unit_conversion_factor != 1 for a in src.axis_info)
        ):
            raise ValueError("Require matching metric horizontal and vertical CRS")
        if crs is not None and (src != crs or v.name != crs.sub_crs_list[1].name):
            raise ValueError("Mixed survey CRS")
        crs = src
    return m, crs


def _parallel(fn, jobs, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        for job in jobs:
            fn(job)
    else:
        with ThreadPoolExecutor(workers) as pool:
            # Consume exceptions before using any output arrays.
            for _ in pool.map(fn, jobs):
                pass


def aggregate(m, bounds, workers=1, need_dsm=True):
    # Each task owns disjoint half-open rows. Bin in the original integer
    # millimetres, retaining the survey's float64 -> float32 height conversion.
    l, d, r, t = grid(bounds)
    shape = (t - d, r - l)
    g = np.full(shape, np.nan, "f4")
    roof = np.full(shape, -np.inf, "f4")
    dsm = roof.copy() if need_dsm else None

    def strip(j):
        k = min(j + 64, t)
        extent = (l * CELL, j * CELL, r * CELL, k * CELL)
        roi = np.s_[t - k : t - j, :]
        count = np.zeros(g[roi].shape, "i4")
        total = np.zeros(g[roi].shape, "i8")
        for x, y, mm, c in _samples(m, extent):
            good = (x >= l) & (x < r) & (y >= j) & (y < k)
            ids = (k - 1 - y[good]) * (r - l) + x[good] - l
            h = mm[good]
            cls = c[good]
            z = (h * 0.001).astype("f4")
            if need_dsm:
                np.maximum.at(dsm[roi].ravel(), ids, z)
            a = cls == 6
            np.maximum.at(roof[roi].ravel(), ids[a], z[a])
            a = cls == 2
            np.add.at(count.ravel(), ids[a], 1)
            np.add.at(total.ravel(), ids[a], h[a])
        np.divide(
            total,
            count * 1000.0,
            out=g[roi],
            where=(count > 0) & ~np.isfinite(roof[roi]),
        )

    _parallel(strip, range(d, t, 64), workers)
    for a in (dsm, roof):
        if a is not None:
            a[~np.isfinite(a)] = np.nan
    return g, dsm, roof


def _samples(m, extent):
    if not isinstance(m, Mosaic):
        q = m.query(extent, facade=True)
        x, y = np.floor(q[:, :2].T / CELL).astype("i8")
        yield x, y, np.rint(q[:, 2] * 1000).astype("i8"), q[:, 3]
        return
    for store in m.stores:
        # stage_one sets origin to floor(min) - 1 in each projected axis.
        ox, oy = store.lo
        if not (ox.is_integer() and oy.is_integer()):
            raise ValueError("Expected a whole-metre schema 2 origin")
        for points in store.blocks(extent):
            x, y, z, c, _ = np.asarray(points).T
            yield x // 500 + int(2 * ox), y // 500 + int(2 * oy), z, c


def interpolate(g, targets=None):
    valid = np.isfinite(g)
    if not valid.any():
        return g.copy(), np.full_like(g, np.nan)
    gap = distance_transform_edt(~valid).astype("f4") * CELL
    gap[gap > LIMIT] = np.nan
    dem = g.copy()
    # Blend estimates at adjacent scales to avoid distance-band steps.
    weights = np.zeros_like(g, dtype=float)
    sums = weights.copy()
    scale = np.log2(np.maximum(1, gap / CELL)).clip(0, 5)
    for k in range(6):
        use = (abs(scale - k) < 1) & ~valid
        if targets is not None:
            use &= targets
        if not use.any():
            continue
        roi = np.s_[:, :]
        if targets is not None:
            a, b = np.nonzero(use)
            n = 3 * 2**k
            roi = np.s_[
                max(0, a.min() - n) : a.max() + n + 1,
                max(0, b.min() - n) : b.max() + n + 1,
            ]
        raw = np.where(valid[roi], g[roi], 0.0)

        def smooth(a):
            return gaussian_filter(
                a.astype(float), sigma=2**k, mode="constant", truncate=3
            )[use[roi]]

        den = smooth(valid[roi])
        w = (1 - abs(scale[use] - k)) * (den > 1e-10)
        weights[use] += w
        sums[use] += w * smooth(raw) / np.maximum(den, 1e-10)
    np.divide(sums, weights, out=dem, where=weights > 0)
    return dem, gap


def export(path, a, bounds, crs):
    h, w = a.shape
    x, y, X, Y = bounds
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmp = Path(tmp)
        np.where(np.isfinite(a), a, NODATA).astype("<f4").tofile(tmp / "band.bin")
        vrt = tmp / "band.vrt"
        vrt.write_text(f"""<VRTDataset rasterXSize="{w}" rasterYSize="{h}">
  <VRTRasterBand dataType="Float32" band="1" subClass="VRTRawRasterBand">
  <SourceFilename relativeToVRT="1">band.bin</SourceFilename>
  <ImageOffset>0</ImageOffset><PixelOffset>4</PixelOffset><LineOffset>{4*w}</LineOffset>
  <ByteOrder>LSB</ByteOrder><UnitType>m</UnitType></VRTRasterBand></VRTDataset>""")
        subprocess.run(
            [
                "gdal_translate",
                "-q",
                "-of",
                "GTiff",
                "-a_srs",
                crs.to_wkt(),
                "-a_ullr",
                *map(str, (x, Y, X, y)),
                "-a_nodata",
                str(NODATA),
                "-co",
                "COMPRESS=DEFLATE",
                "-co",
                "PREDICTOR=3",
                "-co",
                "TILED=YES",
                "-co",
                "GEOTIFF_VERSION=1.1",
                str(vrt),
                str(path),
            ],
            check=True,
        )
    info = json.loads(subprocess.check_output(["gdalinfo", "-json", str(path)]))
    actual = CRS(info["coordinateSystem"]["wkt"])

    def codes(c):
        return [v.to_epsg() for v in c.sub_crs_list] if c.is_compound else [c.to_epsg()]

    if (
        codes(actual) != codes(crs)
        or info["geoTransform"] != [x, CELL, 0, Y, 0, -CELL]
        or info["size"] != [w, h]
        or info["bands"][0]["noDataValue"] != NODATA
    ):
        raise ValueError(
            f"GeoTIFF metadata mismatch {path}: {codes(actual)} / {codes(crs)}"
        )


def grid_dem(g, workers):
    # The 48 m overlap contains both the 24 m distance limit and the
    # widest Gaussian kernel (sigma 32 cells, truncated at 3 sigma).
    margin = int(HALO / CELL)
    size = 640
    dem = np.empty_like(g)
    gap = np.empty_like(g)
    h, w = g.shape

    def tile(ij):
        i, j = ij
        y, x = max(i - margin, 0), max(j - margin, 0)
        slab = g[y : i + size + margin, x : j + size + margin]
        mask = np.zeros_like(slab, dtype=bool)
        local = np.s_[i - y : i - y + size, j - x : j - x + size]
        mask[local] = True
        z, d = interpolate(slab, mask)
        core = np.s_[i : i + size, j : j + size]
        dem[core] = z[local]
        gap[core] = d[local]

    _parallel(
        tile, ((i, j) for i in range(0, h, size) for j in range(0, w, size)), workers
    )
    return dem, gap


def layers(m, bounds, workers=1, observed=None):
    g, dsm, roof = (
        aggregate(m, pad(bounds, HALO), workers) if observed is None else observed
    )
    dem, gap = grid_dem(g, workers)
    n = int(HALO / CELL)
    core = np.s_[n:-n, n:-n]
    return {
        k: a[core]
        for k, a in dict(
            dem=dem, dsm=dsm, ndsm=dsm - dem, roof_agl=roof - dem, ground_gap=gap
        ).items()
    }


def produce(m, bounds, crs, out, workers=1, observed=None):
    out.mkdir(parents=True, exist_ok=False)
    data = layers(m, bounds, workers, observed)
    h, v = crs.sub_crs_list
    xy = sh.get_coordinates(sh.box(*bounds)).T
    tr = Transformer.from_crs(h, h.geodetic_crs, always_xy=True)
    err = np.hypot(
        *(np.array(tr.transform(*tr.transform(*xy), direction="INVERSE")) - xy)
    )
    meta = dict(
        bounds=list(bounds),
        cell_m=CELL,
        halo_m=HALO,
        max_gap_m=LIMIT,
        horizontal_epsg=h.to_epsg(),
        vertical_epsg=v.to_epsg(),
        vertical_name=v.name,
        corner_roundtrip_m=float(err.max()),
        full_halo=bool(m.cover.covers(sh.box(*pad(bounds, HALO)))),
        sources=[s.meta["tile"] for s in m.stores],
        valid_cells={},
    )

    def write(k):
        a = data[k]
        export(out / (k + ".tif"), a, bounds, crs if k in ("dem", "dsm") else h)

    _parallel(write, data, min(workers, len(data)))
    for k, a in data.items():
        meta["valid_cells"][k] = int(np.isfinite(a).sum())
    (out / "survey.wkt").write_text(crs.to_wkt(pretty=True))
    (out / "grid.json").write_text(json.dumps(meta, indent=2))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    m, c = survey(a.cache, a.bounds)
    produce(m, a.bounds, c, a.out, a.workers)
