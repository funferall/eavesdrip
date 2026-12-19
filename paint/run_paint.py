"""Colour a finished eavesdrip tile from MassGIS orthos and export it for Cesium and ArcGIS Pro.

usage:
  python paint/run_paint.py RUN_DIR OUT_DIR xmin ymin xmax ymax [--epsg 6348] [--orthos DIR | --fetch DIR]
         [--grain houses|all|none] [--cell 250] [--workers 4] [--geoid-n N] [--name buildings]

RUN_DIR is the folder hybrid_finish.py wrote (result/buildings/parents.shp) and the matching roofprints
(inputs/roofs.shp); pass --parents / --roofs to point at other files. The box is the tile core in the
projected CRS. Orthos are ortho_<year>.tif files on one grid covering the box plus a halo
(paint/fetch_orthos.py writes them; --fetch DIR downloads them first).

Writes into OUT_DIR:
  3dtiles/tileset.json + tiles/*.b3dm   3D Tiles 1.0 (CesiumJS, ArcGIS Pro 3.x "Add Data")
  3dtiles/index.html                    a CesiumJS viewer for the folder (serve it over http)
  <name>.3tz                            the same tiles as one archive file (ArcGIS Pro, Cesium tools)
  <name>.slpk                           I3S scene layer package (ArcGIS Pro, ArcGIS Online/Enterprise),
                                        made with the open-source loaders.gl tile-converter when Node is found
  multipatch/<name>_painted.shp         MultiPatch, one feature per building, colours as attributes
  arcgis_glb/*.glb + placement.shp      textured models for ArcGIS Pro's Import 3D Files (arcgis_import.py)
  strips/                               the facade strip drawn for each building
  report.json                           counts, lean per year, geoid used, timings
"""

import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measured, lean, georef, export, fetch_orthos  # noqa: E402

HERE = Path(__file__).resolve().parent


def load_parents(path):
    import shapefile
    out = []
    with shapefile.Reader(str(path)) as r:
        for f in r.iterShapeRecords():
            s = f.shape
            tri = np.c_[np.array(s.points), np.array(s.z)].reshape(-1, 3, 3)
            out.append((f.record.as_dict(), tri))
    return out


def make_slpk(painted, frame, out, box, a, meta, log):
    """I3S scene layer package via the open-source loaders.gl tile-converter. The converter takes plain PBR
    materials, one texture and one attribute layout per mesh, so it reads a lit copy of the tiles made for
    it. The package keeps the ellipsoidal heights of the 3D Tiles (I3S heightModel "ellipsoidal").
    Set TILE_CONVERTER to a local tile-converter command to skip npx."""
    dest = out / f"{a.name}.slpk"
    tc = os.environ.get("TILE_CONVERTER", "npx --yes @loaders.gl/tile-converter@5").split()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        export.write_3dtiles(painted, frame, tmp, box, a.cell, a.name, meta, unlit=False)
        src = str(Path(tmp) / "tileset.json")
        budget = ["--max-input-bytes", str(256 * 2**20)]
        r = subprocess.run(tc + ["inspect", src, "--draft-feature-schema"] + budget, capture_output=True, text=True)
        try:
            schema = json.loads(r.stdout)["featureSchema"]
        except (ValueError, KeyError):
            log("SLPK: skipped, could not run tile-converter:", (r.stdout + r.stderr).strip()[-300:])
            return None
        (Path(tmp) / "schema.json").write_text(json.dumps(schema))
        if dest.exists():
            dest.unlink()
        r = subprocess.run(tc + ["convert", src, "--output", str(dest), "--output-format", "slpk", "--all-contents",
                                 "--name", a.name, "--source-crs", "EPSG:4978", "--generate-normals",
                                 "--feature-schema", str(Path(tmp) / "schema.json"), "--max-meshes", "1000",
                                 *budget, "--max-output-bytes", str(4 * 2**30)],
                           capture_output=True, text=True)
    try:
        rep = json.loads(r.stdout)
    except ValueError:
        rep = {}
    if r.returncode or not dest.exists():
        log("SLPK: skipped,", rep.get("code", ""), rep.get("message", (r.stdout + r.stderr).strip()[-300:]))
        return None
    log("SLPK:", dest, f"({rep.get('report', {}).get('outputResources', '?')} resources)")
    return str(dest)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("out_dir")
    ap.add_argument("box", nargs=4, type=float, metavar=("xmin", "ymin", "xmax", "ymax"))
    ap.add_argument("--parents")
    ap.add_argument("--roofs")
    ap.add_argument("--epsg", type=int, default=6348)
    ap.add_argument("--orthos", help="folder with ortho_<year>.tif")
    ap.add_argument("--fetch", help="download the MassGIS orthos into this folder first")
    ap.add_argument("--years", nargs="+", default=["2019", "2021", "2023", "2025"])
    ap.add_argument("--grain", choices=["houses", "all", "none"], default="houses",
                    help="AI material grain on house walls only (default), on every building, or none")
    ap.add_argument("--cell", type=float, default=250.0, help="3D tile size in metres")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--geoid-n", type=float, help="geoid height (m) at the tile, if PROJ cannot fetch the grid")
    ap.add_argument("--name", default="buildings")
    ap.add_argument("--no-gdb", action="store_true", help="skip the File Geodatabase copy of the MultiPatch")
    ap.add_argument("--slpk", choices=["auto", "yes", "no"], default="auto",
                    help="make an SLPK with npx @loaders.gl/tile-converter (auto: when npx is on the PATH)")
    ap.add_argument("--keep", action="store_true", help="also save the painted buildings as painted.pkl")
    ap.add_argument("--from-pkl", help="skip painting: export the buildings saved earlier with --keep")
    a = ap.parse_args(argv)

    t0 = time.time()
    run, out = Path(a.run_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    box = a.box
    log_f = open(out / "paint.log", "a")

    def log(*m):
        s = f"[{time.time() - t0:7.0f}s] " + " ".join(str(x) for x in m)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    if a.from_pkl:
        import pickle
        with open(a.from_pkl, "rb") as f:
            d = pickle.load(f)
        return export_all(d["painted"], d["summary"], d["lean"], a, box, out, log, t0)

    parents_shp = Path(a.parents or run / "result/buildings/parents.shp")
    roofs_shp = Path(a.roofs or run / "inputs/roofs.shp")
    odir = Path(a.fetch or a.orthos or out / "orthos")
    if a.fetch:
        fetch_orthos.main([str(odir), *map(str, box), "--epsg", str(a.epsg), "--years", *a.years])
    paths = {y: odir / f"ortho_{y}.tif" for y in a.years if (odir / f"ortho_{y}.tif").exists()}
    if not paths:
        sys.exit(f"no ortho_<year>.tif in {odir}; run paint/fetch_orthos.py or pass --fetch")
    log("orthos:", ", ".join(paths))

    parents = load_parents(parents_shp)
    FP = measured.load_roofs(str(roofs_shp))
    years = measured.Years({y: str(p) for y, p in paths.items()})
    log(f"{len(parents)} buildings, {len(FP)} roofprints; ortho grid {years.W}x{years.H} at {years.px:.2f} m")

    leans, lean_summary = {}, {}
    blds = [dict(pid=at["PARENT_ID"], tri=t) for at, t in parents]
    for y in years.O:
        leans[y] = lean.estimate(blds, years.O[y], years.T, a.workers)
        ch = [v.get("choice", "low") for v in leans[y].values()]
        lean_summary[y] = {c: ch.count(c) for c in sorted(set(ch))}
        log(f"lean {y}:", lean_summary[y])

    swatches = None if a.grain == "none" else str(HERE / "swatches")
    painted, summary = measured.run(parents, FP, years, leans, box, swatches=swatches,
                                    grain=None if a.grain == "none" else a.grain, workers=a.workers, log=log)
    log(f"painted {len(painted)} buildings")
    del years
    if a.keep:
        import pickle
        with open(out / "painted.pkl", "wb") as f:
            pickle.dump(dict(painted=painted, summary=summary, lean=lean_summary), f)
    export_all(painted, summary, lean_summary, a, box, out, log, t0)


def export_all(painted, summary, lean_summary, a, box, out, log, t0):

    frame = georef.Frame(a.epsg, ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), geoid_n=a.geoid_n)
    log(f"geoid: {frame.geoid_n:.2f} m ({frame.geoid_source})")
    meta = dict(epsg=a.epsg, vertical="NAVD88 (EPSG:5703)", box=box, geoid_n=frame.geoid_n,
                geoid_source=frame.geoid_source, grain=a.grain)

    tdir = out / "3dtiles"
    ts = export.write_3dtiles(painted, frame, tdir, box, a.cell, a.name, meta)
    (tdir / "index.html").write_text((HERE / "viewer.html").read_text())
    log("3D Tiles:", ts)
    tz = export.write_3tz(tdir, out / f"{a.name}.3tz")
    log("3tz:", tz)
    slpk = None
    if a.slpk != "no" and (a.slpk == "yes" or shutil.which("npx")):
        slpk = make_slpk(painted, frame, out, box, a, meta, log)

    from pyproj import CRS
    wkt = CRS.from_epsg(a.epsg).to_wkt("WKT1_ESRI")
    mdir = out / "multipatch"
    mdir.mkdir(exist_ok=True)
    shp = export.write_multipatch(painted, mdir / f"{a.name}_painted.shp", wkt)
    log("MultiPatch:", shp)
    if not a.no_gdb:
        gdb = mdir / f"{a.name}_painted.gdb"
        shutil.rmtree(gdb, ignore_errors=True)
        r = subprocess.run(["ogr2ogr", "-f", "OpenFileGDB", str(gdb), str(shp), "-nln", f"{a.name}_painted",
                            "-nlt", "GEOMETRYCOLLECTIONZ", "-a_srs", f"EPSG:{a.epsg}"], capture_output=True, text=True)
        log("File Geodatabase:", gdb if r.returncode == 0 else f"skipped ({r.stderr.strip()[:200]})")

    names = export.write_arcgis_glb(painted, frame, out / "arcgis_glb", box, a.cell, a.name)
    (out / "arcgis_glb" / "placement.prj").write_text(wkt)
    log(f"ArcGIS GLB: {len(names)} files")

    sdir = out / "strips"
    sdir.mkdir(exist_ok=True)
    for b in painted:
        if b.get("strip") is not None:
            Image.fromarray(b["strip"]).save(sdir / f"{b['pid'][:12]}.jpg", quality=85)

    kinds = [b["meta"]["type"] for b in painted]
    rep = dict(meta, buildings=len(painted), types={k: kinds.count(k) for k in sorted(set(kinds))},
               geometry={g: sum(b["meta"]["geometry"] == g for b in painted) for g in ("mesh", "blocks")},
               triangles=int(sum(len(p["tri"]) for b in painted for p in b["prims"])),
               tiles=len(list((tdir / "tiles").glob("*.b3dm"))), slpk=slpk, lean=lean_summary, summary=summary,
               seconds=round(time.time() - t0))
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=str))
    log("done", json.dumps({k: rep[k] for k in ("buildings", "types", "geometry", "triangles", "tiles")}))


if __name__ == "__main__":
    main()
