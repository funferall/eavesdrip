"""Metric terrain and surface grids from staged survey points. GDAL CLI for export."""

from pathlib import Path
import argparse, json, subprocess, tempfile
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


def aggregate(m, bounds):
    # Half-open ownership, with the same origin in every batch. Integer mm sums.
    l, d, r, t = grid(bounds)
    shape = (t - d, r - l)
    count = np.zeros(shape, "i4")
    total = np.zeros(shape, "i8")
    dsm = np.full(shape, -np.inf, "f4")
    roof = dsm.copy()
    for j in range(d, t, 128):
        k = min(t, j + 128)
        q = m.query((l * CELL, j * CELL, r * CELL, k * CELL), facade=True)
        x, y = np.floor(q[:, :2].T / CELL).astype("i8")
        good = (x >= l) & (x < r) & (y >= j) & (y < k)
        ids = (t - 1 - y[good]) * (r - l) + x[good] - l
        z = q[good, 2]
        c = q[good, 3]
        np.maximum.at(dsm.ravel(), ids, z)
        a = c == 6
        np.maximum.at(roof.ravel(), ids[a], z[a])
        a = c == 2
        np.add.at(count.ravel(), ids[a], 1)
        np.add.at(total.ravel(), ids[a], np.rint(z[a] * 1000).astype("i8"))
    g = np.full(shape, np.nan, "f4")
    np.divide(total, count * 1000.0, out=g, where=(count > 0) & ~np.isfinite(roof))
    for a in (dsm, roof):
        a[~np.isfinite(a)] = np.nan
    return g, dsm, roof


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


def layers(m, bounds):
    g, dsm, roof = aggregate(m, pad(bounds, HALO))
    dem, gap = interpolate(g)
    n = int(HALO / CELL)
    core = np.s_[n:-n, n:-n]
    return {
        k: a[core]
        for k, a in dict(
            dem=dem, dsm=dsm, ndsm=dsm - dem, roof_agl=roof - dem, ground_gap=gap
        ).items()
    }


def produce(m, bounds, crs, out):
    out.mkdir(parents=True, exist_ok=False)
    data = layers(m, bounds)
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
    for k, a in data.items():
        export(out / (k + ".tif"), a, bounds, crs if k in ("dem", "dsm") else h)
        meta["valid_cells"][k] = int(np.isfinite(a).sum())
    (out / "survey.wkt").write_text(crs.to_wkt(pretty=True))
    (out / "grid.json").write_text(json.dumps(meta, indent=2))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    a = p.parse_args()
    m, c = survey(a.cache, a.bounds)
    produce(m, a.bounds, c, a.out)
