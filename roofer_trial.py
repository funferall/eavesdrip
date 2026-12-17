"""Fixed-roofprint comparison of Eavesdrip V7 and native Roofer 1.0."""

import build
import argparse, json, time, subprocess, csv
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import shapefile, laspy
import shapely as sh
from shapely.affinity import translate
from scipy.spatial import cKDTree
from tiles import Mosaic
from volumes import divide
from contacts import examine


def outlines(root):
    with shapefile.Reader(str(root / "roofs.shp")) as r:
        return {
            rec.record.BID: sh.geometry.shape(rec.shape.__geo_interface__)
            for rec in r.iterShapeRecords()
        }


def prepare(a):
    a.root.mkdir(parents=True, exist_ok=False)
    inputs = sorted(a.owners.rglob("outlines.shp"))
    if not inputs:
        raise ValueError("No outline layers")
    seen = set()
    straightened = 0
    crs = inputs[0].with_suffix(".prj").read_bytes()
    (a.root / "roofs.prj").write_bytes(crs)
    with shapefile.Writer(str(a.root / "roofs.shp"), shapeType=shapefile.POLYGON) as w:
        w.field("BID", "C", 35)
        for path in inputs:
            if path.with_suffix(".prj").read_bytes() != crs:
                raise ValueError("Mixed CRS")
            with shapefile.Reader(str(path)) as r:
                for rec in r.iterShapeRecords():
                    uid = rec.record.BID
                    if uid in seen:
                        raise ValueError("Duplicate owner")
                    seen.add(uid)
                    shape = rec.shape
                    if getattr(a, "straighten", True):
                        from straighten import straighten

                        p, changed = straighten(
                            sh.geometry.shape(shape.__geo_interface__)
                        )
                        straightened += changed
                        shape = sh.orient_polygons(p, exterior_cw=True).__geo_interface__
                    w.shape(shape)
                    w.record(uid)
    print(len(seen), "owner roofprints,", straightened, "straightened")
    if not a.mask:
        return
    holes = {}
    for uid, p in outlines(a.root).items():
        disk = sh.maximum_inscribed_circle(p, tolerance=0.05)
        radius = min(3.0, 0.75 * disk.length)
        if radius >= 1.35:
            holes[uid] = [*disk.coords[0], radius]
    (a.root / "holes.json").write_text(json.dumps(holes))
    if holes:
        disks = np.array(list(holes.values()))
        tree = cKDTree(disks[:, :2])
        # Use only roofs that contain the disk. All test returns are removed
        # globally so they cannot leak through a neighboring crop.
        removed = 0
        with laspy.open(a.mask) as src, laspy.open(
            a.root / "masked.las", mode="w", header=src.header
        ) as out:
            for pts in src.chunk_iterator(500000):
                m = np.asarray(pts.classification) == 6
                xy = np.c_[np.asarray(pts.x)[m], np.asarray(pts.y)[m]]
                m[m] = hidden(xy, tree, disks)
                removed += int(m.sum())
                out.write_points(pts[~m])
            if src.header.evlrs:
                out.write_evlrs(src.header.evlrs)
        print(len(holes), "disks,", removed, "removed points")


def hidden(xy, tree, disks):
    # Rounded distances avoid differences between LAS and the staged mm cache.
    h = np.zeros(len(xy), bool)
    near = tree.query_ball_point(xy, 3.001, return_sorted=False)
    for i, idx in enumerate(near):
        if idx:
            d = disks[idx]
            h[i] = np.any(
                np.round(np.linalg.norm(xy[i] - d[:, :2], axis=1), 6) < d[:, 2]
            )
    return h


def native(a):
    a.out.mkdir(parents=True, exist_ok=False)
    cmd = [str(a.exe.resolve()), "--id-attribute", "BID", "--lod22", "-j", str(a.jobs)]
    if getattr(a, "keep_outline", False):
        cmd += ["--no-clip-terrain"]
    if a.retry:
        cmd += ["--no-clear-insufficient"]
    if a.precise:
        if not getattr(a, "simplify", False):
            cmd += ["--no-simplify"]
        cmd += ["--cj-scale", "0.00001", "0.00001", "0.00001"]
    if getattr(a, "complexity", None) is not None:
        cmd += ["--complexity-factor", str(a.complexity)]
    if getattr(a, "plane_epsilon", None) is not None:
        cmd += ["--plane-detect-epsilon", str(a.plane_epsilon)]
    cmd.extend(
        [
            *(str(p.resolve()) for p in a.cloud),
            str((a.root / "roofs.shp").resolve()),
            str(a.out.resolve()),
        ]
    )
    start = time.perf_counter()
    with (a.out / "process.log").open("w") as log:
        ret = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    timing = dict(seconds=time.perf_counter() - start, exit=ret.returncode, command=cmd)
    print(timing)
    (a.out / "run.json").write_text(json.dumps(timing, indent=2))
    ret.check_returncode()


def init(cache, root, masked):
    global mosaic, disks, tree, epsg
    meta = [json.loads(p.read_text()) for p in sorted(cache.glob("*/info.json"))]
    if len({r["epsg"] for r in meta}) != 1:
        raise ValueError("One projected CRS required")
    epsg = meta[0]["epsg"]
    boxes = np.array([r["bounds"] for r in meta])
    mosaic = Mosaic(cache, meta, np.r_[boxes[:, :2].min(0), boxes[:, 2:].max(0)])
    tree = None
    if masked:
        disks = np.array(list(json.loads((root / "holes.json").read_text()).values()))
        tree = cKDTree(disks[:, :2])


def refit(job):
    uid, p = job
    try:
        o = np.floor(p.bounds[:2])
        cloud = mosaic.query(np.array(p.bounds) + [-10, -10, 10, 10])
        if tree is not None:
            mask = cloud[:, 3] == 6
            mask[mask] = hidden(cloud[mask, :2], tree, disks)
            cloud = cloud[~mask]
        local = translate(p, *(-o))
        q = cloud.copy()
        q[:, :2] -= o
        q = q[np.lexsort((q[:, 3], q[:, 2], q[:, 1], q[:, 0]))]
        v, f, n, stats = build.reconstruct(local, q, np)
        v[:, :2] += o
        obj = dict(id=uid, xyz=v.round(5).tolist(), faces=f.tolist(), roof_faces=n)
        x, y, X, Y = p.bounds
        inside = cloud[
            (cloud[:, 0] >= x)
            & (cloud[:, 1] >= y)
            & (cloud[:, 0] <= X)
            & (cloud[:, 1] <= Y)
        ]
        step = None
        if p.area >= 75:
            samples = inside[inside[:, 3] == 6].copy()
            samples[:, :2] -= o
            samples = samples[np.lexsort((samples[:, 2], samples[:, 1], samples[:, 0]))]
            line = examine(
                (uid, local, samples, json.dumps(obj), round(stats["volume_m3"], 5), o)
            )
            if line and line[0]["status"] == "PARTS":
                step = np.asarray(line[0]["line"].coords)[[0, -1]] + o
        parts, _, meta, *_ = divide((obj, inside, step, epsg, stats, True, True, True))
        meta["pieces"] = [
            dict(
                xyz=r["v"].tolist(),
                faces=r["f"].tolist(),
                attributes=dict(
                    ROOF_N=r["nt"], KIND=r["kind"], PIECE_ID=r["id"], HOST_ID=r["host"]
                ),
            )
            for r in parts
        ]
        return meta
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as e:
        return dict(PARENT_ID=uid, failure=str(e))


def baseline(a):
    start = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    with get_context("spawn").Pool(
        a.jobs, initializer=init, initargs=(a.cache, a.root, a.mask)
    ) as pool, (a.out / "volumes.jsonl").open("w") as out:
        for i, row in enumerate(pool.imap(refit, outlines(a.root).items()), 1):
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            if i % 200 == 0:
                print(i, flush=True)
    result = dict(seconds=time.perf_counter() - start, jobs=a.jobs, masked=a.mask)
    print(result)
    (a.out / "run.json").write_text(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for fn in [prepare, native, baseline]:
        c = sub.add_parser(fn.__name__)
        c.add_argument("root", type=Path)
        c.set_defaults(run=fn)
        if fn == prepare:
            c.add_argument("owners", type=Path)
            c.add_argument(
                "--mask", type=Path, help="Full source tile to produce an occluded LAS"
            )
            c.add_argument(
                "--no-straighten",
                dest="straighten",
                action="store_false",
                help="Keep traced outlines exactly (no snapping of near-axis edges)",
            )
        else:
            c.add_argument("out", type=Path)
            c.add_argument("--jobs", type=int, default=4)
            if fn == native:
                c.add_argument("exe", type=Path)
                c.add_argument(
                    "--keep-outline",
                    action="store_true",
                    help="Disable ground clipping of LiDAR roofprints",
                )
                c.add_argument("cloud", type=Path, nargs="+")
                c.add_argument(
                    "--retry",
                    action="store_true",
                    help="Attempt low coverage cases too",
                )
                c.add_argument(
                    "--precise",
                    action="store_true",
                    help="Disable input simplification and export finer XYZ increments",
                )
            else:
                c.add_argument("cache", type=Path)
                c.add_argument("--mask", action="store_true")
    args = p.parse_args()
    args.run(args)
