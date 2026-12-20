"""Color finished Eavesdrip buildings using aligned RGB orthos. First raster supplies roofs."""

import argparse
import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import rasterio
import shapefile
import shapely
from pyproj import CRS

from .export import Frame, fitted_layer, multipatch, tiles
from .facades import measure_patch
from .measure import Scene
from .relief import estimate


def inputs(directory, roofs):
    parents = directory / "parents.shp"
    survey = directory / "survey.wkt"
    crs = CRS.from_wkt(
        (survey if survey.exists() else parents.with_suffix(".prj")).read_text()
    )
    horizontal = crs.sub_crs_list[0] if crs.is_compound else crs
    if not horizontal.is_projected or any(
        abs(a.unit_conversion_factor - 1) > 1e-8 for a in crs.axis_info
    ):
        raise ValueError("Projected metric XYZ required")
    for layer in (parents, roofs):
        if not horizontal.equals(
            CRS.from_wkt(layer.with_suffix(".prj").read_text()), ignore_axis_order=True
        ):
            raise ValueError(f"CRS mismatch: {layer}")
    plans = {}
    with shapefile.Reader(str(roofs)) as reader:
        for rec in reader.iterShapeRecords():
            key = rec.record.BID
            p = shapely.geometry.shape(rec.shape.__geo_interface__)
            if key in plans or not p.is_valid or p.area <= 0:
                raise ValueError(f"Duplicate or invalid footprint {key}")
            plans[key] = shapely.orient_polygons(p)
    features = []
    seen = set()
    with shapefile.Reader(str(parents)) as reader:
        for rec in reader.iterShapeRecords():
            uid, s = rec.record.PARENT_ID, rec.shape
            if not uid or uid in seen or uid not in plans:
                raise ValueError(f"Duplicate, empty or unmatched parent {uid}")
            seen.add(uid)
            if (
                s.shapeType != shapefile.MULTIPATCH
                or set(s.partTypes) != {shapefile.TRIANGLE_FAN}
                or not np.all(np.diff([*s.parts, len(s.points)]) == 3)
            ):
                raise ValueError(f"Expected Eavesdrip triangle fans on {uid}")
            t = np.c_[s.points, s.z].reshape(-1, 3, 3)
            if not np.isfinite(t).all():
                raise ValueError(f"Nonfinite mesh {uid}")
            features.append((rec.record.as_dict(), t))
    if not features:
        raise ValueError("No parents")
    return features, plans, crs, horizontal


def imagery(paths, features, crs, out, workers):
    years = {}
    grid = None
    for path in paths:
        if path.stem in years:
            raise ValueError("Use distinct raster stems, one per vintage")
        with rasterio.open(path) as r:
            T = r.transform
            if (
                not r.crs
                or not crs.equals(CRS(r.crs), ignore_axis_order=True)
                or T.a <= 0
                or not np.allclose([T.b, T.d, T.e], [0, 0, -T.a])
            ):
                raise ValueError(
                    f"Require matching CRS and square north-up pixels: {path}"
                )
            if grid is not None and grid != (T, r.shape):
                raise ValueError("Orthos must have identical grids")
            grid = T, r.shape
            if r.count < 3 or set(r.dtypes[:3]) != {"uint8"}:
                raise ValueError("Expected 8-bit RGB")
            rgb = r.read([1, 2, 3])
            if not any(
                r.bounds.left <= at[0] <= r.bounds.right
                and r.bounds.bottom <= at[1] <= r.bounds.top
                for at in (t[0, 0] for _, t in features)
            ):
                raise ValueError("No spatial overlap with ortho")
        print("Estimating lean", path, flush=True)
        lean = estimate(features, rgb, T, workers)
        years[path.stem] = dict(O=rgb, R=lean)
        (out / f"lean_{path.stem}.json").write_text(json.dumps(lean, allow_nan=False))
    return years, T


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path, help="hybrid_finish.py result directory")
    p.add_argument("orthos", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument(
        "--roofs",
        type=Path,
        help="Optional Roofer inputs/roofs.shp instead of buildings/plans.shp",
    )
    geo = p.add_mutually_exclusive_group(required=True)
    geo.add_argument(
        "--geoid-grid",
        type=Path,
        help="NOAA us_noaa_g2018u0.tif for NAD83(2011) + NAVD88",
    )
    geo.add_argument(
        "--geoid",
        type=float,
        help="Legacy approximate constant in metres, no DEM fitting",
    )
    p.add_argument(
        "--epoch", type=float, help="Coordinate epoch in decimal years, default 2010.0"
    )
    p.add_argument(
        "--max-shift",
        type=float,
        default=1.5,
        help="Review instead of fitting above this shift in metres",
    )
    p.add_argument(
        "--keep-base", action="store_true", help="Disable DEM fitting in grid mode"
    )
    p.add_argument("--cell", type=int, default=200)
    p.add_argument("--style", choices=["measured", "measured_ai"], default="measured")
    p.add_argument("--swatches", type=Path)
    p.add_argument(
        "--patches", type=Path, help="Optional 15_patches.py output directory"
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Threads for per-building lean estimation",
    )
    p.add_argument(
        "--ground",
        action="store_true",
        help="Preview the ortho over result/grids/dem.tif in Cesium",
    )
    p.add_argument("--gdb", action="store_true")
    p.add_argument("--slpk", action="store_true")
    p.add_argument(
        "--compression",
        choices=["jpeg", "draco"],
        default="draco",
        help="Draco also runs Khronos validation",
    )
    p.add_argument(
        "--validate", action="store_true", help="Validate even with --compression jpeg"
    )
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("Require positive worker count")
    if a.geoid is not None and a.epoch is not None:
        p.error("--epoch requires --geoid-grid")
    if not np.isfinite(a.max_shift) or a.max_shift <= 0:
        p.error("Require positive finite shift limit")
    if a.cell <= 0 or (a.geoid is not None and not np.isfinite(a.geoid)):
        p.error("Require positive cell and finite geoid")
    if a.style == "measured_ai":
        if not a.swatches or not all(
            (a.swatches / (m + ".jpg")).is_file()
            for m in ["brick", "stone", "concrete", "clapboard", "vinyl"]
        ):
            p.error("measured_ai requires --swatches with material JPEGs")
    elif a.swatches:
        p.error("Use --style measured_ai with --swatches")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = last = time.perf_counter()
    times = {}

    def mark(key):
        nonlocal last
        now = time.perf_counter()
        times[key] = round(now - last, 3)
        last = now
        print(key, times[key], "s", flush=True)

    d = a.result / "buildings"
    features, plans, survey, crs = inputs(d, a.roofs or d / "plans.shp")
    with rasterio.open(a.orthos[0]) as ortho:
        bounds = ortho.bounds
        center = (
            (bounds.left + bounds.right) * 0.5,
            (bounds.top + bounds.bottom) * 0.5,
        )
    frame = Frame(
        survey,
        center,
        a.geoid,
        grid=a.geoid_grid,
        epoch=2010.0 if a.epoch is None else a.epoch,
    )
    dem = a.result / "grids" / "dem.tif"
    terrain = contacts = display = counts = None
    if a.geoid_grid and not a.keep_base:
        from .contact import Terrain, prepare, save_report

        terrain = Terrain(dem, survey)
        fitted, contacts, display = prepare(features, terrain, a.max_shift)
        mark("inputs_and_fit")
    patch = {}
    if a.patches:
        for k, v in json.loads((a.patches / "patches.json").read_text()).items():
            patch[k] = measure_patch(a.patches / (Path(v["name"]).name + ".png"))
    mark("inputs")
    years, T = imagery(a.orthos, features, crs, out, a.workers)
    mark("imagery_and_lean")
    scene = Scene(
        features,
        years,
        T,
        plans,
        patch,
        a.swatches,
        frame,
        terrain=terrain,
        fitted=display,
        contacts=contacts,
        limit=a.max_shift,
    )
    mark("measurement")
    records = tiles(scene, out, a.cell)
    if contacts is not None:
        counts = save_report(out, contacts, a.max_shift)
        print("Foundation fit", counts, flush=True)
    if a.ground:
        from .preview import ground

        ground(scene, dem, out / "ground.glb", crs)
    shutil.copyfile(Path(__file__).with_name("viewer.html"), out / "viewer.html")
    del scene, years, features
    mark("tiles")
    if a.gdb:
        multipatch(d / "parents.shp", out, survey, records)
        if contacts is not None:
            fitted_layer(out, survey, fitted, contacts)
        mark("multipatch")
    if a.slpk:
        from .i3s import convert

        convert(out)
        mark("slpk")
    if a.compression == "draco" or a.validate:
        subprocess.run(
            ["node", Path(__file__).with_name("pack.mjs"), out, a.compression],
            check=True,
        )
        mark("pack_and_validate")
    if a.ground:
        # ground.json + ground/: the ground cut small enough for viewers to drape streamed imagery sharply.
        subprocess.run(["node", Path(__file__).with_name("ground_tiles.mjs"), out], check=True)
        mark("ground_tiles")
    summary = dict(
        buildings=len(records),
        measured=sum("ortho" in r["sources"]["wall"] for r in records.values()),
        geometry=Counter(r["geometry"] for r in records.values()),
        types=Counter(r["type"] for r in records.values()),
        ground=a.ground,
        style=a.style,
        cell=a.cell,
        geoid=a.geoid,
        geodesy=frame.metadata(),
        contact=counts,
        compression=a.compression,
        seconds=times,
        total_seconds=round(time.perf_counter() - start, 3),
        bytes={
            f.name: sum(g.stat().st_size for g in f.rglob("*") if g.is_file())
            if f.is_dir()
            else f.stat().st_size
            for f in sorted(out.iterdir())
        },
    )
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    print({k: v for k, v in summary.items() if k != "bytes"})


if __name__ == "__main__":
    main()
