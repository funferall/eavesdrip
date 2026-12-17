"""Produce georeferenced multipatches and an audit table for each owner tile."""

import os

for v in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[v] = "1"
# LAZ decoding threads per process. "build.py stage" spreads all cores over
# its workers unless the variable was set by the user.
RAYON_DEFAULT = "RAYON_NUM_THREADS" not in os.environ
os.environ.setdefault("RAYON_NUM_THREADS", "3")
import csv, json, time, argparse, multiprocessing as mp, hashlib, traceback, gc, sys
from pathlib import Path
import shapefile
import numpy as np
from fast import Writer, put_mesh
import shapely as sh
from shapely.affinity import translate
from pyproj import CRS
from tiles import stage_one, Mosaic, jsondump
from roofs import reconstruct, predict, inset_volume
from outlines import coarse, outlines
from collections import Counter, deque
import share


def containing(b, x, y):
    return b[0] <= x < b[2] and b[1] <= y < b[3]


def csvfile(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields or ["id"])
        w.writeheader()
        w.writerows(rows)


def candidates(mosaic, b, extent, xp, repair=False):
    roof = mosaic.query(extent, True)
    if not len(roof):
        return
    for box, i, labels, low in coarse(roof, extent, xp):
        if not sh.box(*box).intersects(sh.box(*b)):
            continue
        x, y, X, Y = box
        origin = np.floor([x, y])
        cloud = mosaic.query((x - 10, y - 10, X + 10, Y + 10))
        near = (
            (cloud[:, 3] == 6)
            & (cloud[:, 0] >= x)
            & (cloud[:, 0] < X)
            & (cloud[:, 1] >= y)
            & (cloud[:, 1] < Y)
        )
        ix = np.floor((cloud[near, :2] - low) * 2).astype(int)
        near[near] = labels[ix[:, 1], ix[:, 0]] == i
        cloud[:, :2] -= origin
        order = np.lexsort((cloud[:, 3], cloud[:, 2], cloud[:, 1], cloud[:, 0]))
        cloud = cloud[order]
        near = near[order]
        if not near.any():
            continue
        # A cut through a component might put its true owner elsewhere.
        truncated = (
            x <= extent[0] + 0.51
            or y <= extent[1] + 0.51
            or X >= extent[2] - 0.51
            or Y >= extent[3] - 0.51
        )
        if truncated or not mosaic.cover.buffer(0.02).covers(sh.box(*box)):
            yield None, cloud, origin, {}, [
                "need_halo" if truncated else "missing_tile"
            ], box
            continue
        try:
            for p, stats, flags in outlines(cloud, near, origin, repair):
                anchor = np.array(p.representative_point().coords[0]) + origin
                if not containing(b, *anchor):
                    continue
                pb = translate(p, *origin).bounds
                if not mosaic.cover.buffer(0.02).covers(sh.box(*pb).buffer(8)):
                    flags.append("missing_tile")
                yield p, cloud, origin, stats, flags, pb
        except (ValueError, sh.errors.GEOSException) as e:
            yield None, cloud, origin, {}, ["outline_error_" + str(e)], box


def validate_gap(p, cloud, origin, vol, xp, repair, edge=False, examples=None):
    # Withhold a contiguous disk in a well-covered interior. Recompute outline
    # and roof from reduced observations. Center uses baseline only for test design.
    center = sh.maximum_inscribed_circle(p, tolerance=0.12)
    xy = np.array(center.coords[0])
    radius = min(3.0, 0.72 * center.length)
    if radius < 1.35:
        return None
    if edge:
        ring = np.array(p.exterior.coords)
        idx = np.argmax(np.linalg.norm(np.diff(ring, axis=0), axis=1))
        xy = (ring[idx] + ring[idx + 1]) * 0.5
        radius = min(radius, 2.25)
    mask = (cloud[:, 3] == 6) & (np.linalg.norm(cloud[:, :2] - xy, axis=1) <= radius)
    test = cloud[mask, :3]
    if len(test) < 25:
        return None
    small = cloud[~mask]
    if edge:
        # Simulate high canopy returns with no roof height signal.
        rng = np.random.default_rng(114)
        canopy = np.c_[
            xy + rng.uniform(-radius, radius, (160, 2)),
            small[:, 2].max() + rng.uniform(3.0, 7.0, 160),
            np.full(160, 5),
        ]
        # Use only elevations that remain visible to define the artificial canopy.
        small = np.vstack(
            [small, canopy[np.linalg.norm(canopy[:, :2] - xy, axis=1) < radius]]
        )
    included = (small[:, 3] == 6) & sh.contains_xy(p.buffer(1.0), *small[:, :2].T)
    r = dict(
        radius_m=radius, n_hidden=len(test), cx=xy[0] + origin[0], cy=xy[1] + origin[1]
    )
    try:
        pieces = list(outlines(small, included, origin, repair))
        P = max(
            (P for P, s, f in pieces if "ambiguous_void" not in f),
            key=lambda P: P.intersection(p).area,
        )
        visible = sh.contains_xy(P, *test[:, :2].T)
        r["xy_retained"] = float(visible.mean())
        if not edge and not visible.all():
            raise ValueError("incomplete_fill")
        v, f, n, stats = reconstruct(P, small, xp)
        r.update(refit=stats["method"], coupled=stats["coupled_hip"])
        if edge:
            r.update(
                result="ok",
                edge_add_m2=next(s["edge_add_m2"] for p2, s, f2 in pieces if p2 is P),
                volume_change_pct=100 * (stats["volume_m3"] / vol - 1),
                area_change_pct=100 * (P.area / p.area - 1),
            )
            return r
        errors = abs(predict(v, f, n, test) - test[:, 2])
        if not np.isfinite(errors).all():
            raise ValueError("missing_height")
        if examples is not None:
            examples.append((v + np.r_[origin, 0], f, n, test + np.r_[origin, 0]))
        r.update(
            result="ok",
            mae_m=float(errors.mean()),
            p90_m=float(np.percentile(errors, 90)),
            volume_change_pct=100 * (stats["volume_m3"] / vol - 1),
            area_change_pct=100 * (P.area / p.area - 1),
        )
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as e:
        if "cupy" in type(e).__module__:
            raise
        r.update(result=str(e))
    return r


def write_shapes(folder, epsg, objects):
    if not objects:
        return
    for name, kind in [
        ("solids", shapefile.MULTIPATCH),
        ("outlines", shapefile.POLYGON),
    ]:
        fn = folder / name
        with Writer(str(fn), shapeType=kind) as w:
            for k, n in [("BID", 35), ("STATUS", 12), ("METHOD", 14), ("FLAGS", 190)]:
                w.field(k, "C", n)
            for k in [
                "AREA_M2",
                "VOL_M3",
                "MEAN_H_M",
                "MAX_H_M",
                "SUPPORT",
                "FIT_P90",
                "GAP_M",
            ]:
                w.field(k, "N", 18, 5)
            for r, p, v, f, nt in objects:
                if kind == shapefile.MULTIPATCH:
                    put_mesh(w, v, f)
                else:
                    g = sh.orient_polygons(p, exterior_cw=True)
                    w.poly([list(ring.coords) for ring in [g.exterior, *g.interiors]])
                w.record(
                    *(
                        r[k]
                        for k in (
                            "id",
                            "status",
                            "method",
                            "flags",
                            "area_m2",
                            "volume_m3",
                            "mean_h_m",
                            "max_h_m",
                            "support",
                            "fit_p90_m",
                            "gap_m",
                        )
                    )
                )
        fn.with_suffix(".prj").write_text(CRS.from_epsg(epsg).to_wkt("WKT1_ESRI"))
        fn.with_suffix(".cpg").write_text("UTF-8")


def model(job):
    """Fit one candidate and run its optional tests. Any worker may run this.

    Returns (results, None, None), or (None, reason, traceback or None) for a
    rejected candidate."""
    p, cloud, origin, (backend, inset, mask_test, edge_test, repair) = job
    xp = sys.modules[backend]
    try:
        V, F, nt, metrics = reconstruct(p, cloud, xp)
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as e:
        if "cupy" in type(e).__module__:
            raise
        return None, str(e), None if type(e) == ValueError else traceback.format_exc()
    out = dict(model=(V, F, nt, metrics))
    if inset:
        out["inset"] = inset_volume(p, V, F, nt, inset)
    if mask_test:
        out["examples"] = []
        out["mask"] = validate_gap(
            p,
            cloud,
            origin,
            metrics["volume_m3"],
            xp,
            repair,
            examples=out["examples"],
        )
    if edge_test:
        out["edge"] = validate_gap(
            p, cloud, origin, metrics["volume_m3"], xp, repair, edge=True
        )
    return out, None, None


def process(meta, allmeta, args, xp):
    start = time.time()
    b = meta["bounds"]
    extent = np.array(b) + np.array([-1, -1, 1, 1]) * args.halo
    m = Mosaic(args.cache, allmeta, extent)
    folder = Path(args.out) / meta["tile"]
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise ValueError(f"Output already exists: {folder}. Choose a fresh --out.")
    rows = []
    objects = []
    checks = []
    edge_checks = []
    masked = {}
    errors = []
    seen = set()
    opts = (
        xp.__name__,
        args.inset,
        args.mask_test,
        args.edge_test,
        args.repair_notches,
    )
    local = deque()

    def pending():
        for p, cloud, origin, stats, flags, box in candidates(
            m, b, extent, xp, args.repair_notches
        ):
            uid = hashlib.blake2s(
                np.round(box, 3).astype("<f8").tobytes(), digest_size=10
            ).hexdigest()
            if uid in seen:
                raise ValueError("duplicate candidate ID")
            seen.add(uid)
            r = dict(
                id=uid,
                tile=meta["tile"],
                xmin=box[0],
                ymin=box[1],
                xmax=box[2],
                ymax=box[3],
                status="DEFERRED",
                flags="|".join(flags),
                **stats,
            )
            rows.append(r)
            if p is None or "missing_tile" in flags or "ambiguous_void" in flags:
                continue
            local.append((r, p, origin, flags))
            yield p, cloud, origin, opts

    # Models may be fitted in other workers; results return in candidate order.
    for out, error, trace in share.imap(model, pending()):
        r, p, origin, flags = local.popleft()
        if out is None:
            r.update(status="REJECTED", flags="|".join(flags + [error]))
            if trace:
                errors.append(trace)
            continue
        V, F, nt, metrics = out["model"]
        r.update(metrics)
        if args.inset:
            r["inset_m"] = args.inset
            r["inset_vol_m3"] = out["inset"]
        if flags:
            r.update(
                status="REVIEW",
                flags="|".join(flags + ([r["flags"]] if r["flags"] else [])),
            )
        if args.mask_test:
            masked[r["id"]] = out["examples"]
            if out["mask"]:
                checks.append(dict(id=r["id"], **out["mask"]))
        if args.edge_test and out["edge"]:
            edge_checks.append(dict(id=r["id"], **out["edge"]))
        v = V.copy()
        v[:, :2] += origin
        objects.append((r, translate(p, *origin), v, F, nt))
    write_shapes(folder, meta["epsg"], objects)
    csvfile(folder / "candidates.csv", rows)
    if args.edge_test:
        csvfile(folder / "edge_test.csv", edge_checks)
    if args.mask_test:
        csvfile(folder / "withheld.csv", checks)
        with (folder / "masked.jsonl").open("w") as target:
            for uid, examples in masked.items():
                for v, f, n, test in examples:
                    target.write(
                        json.dumps(
                            dict(
                                id=uid,
                                xyz=v.round(5).tolist(),
                                faces=f.tolist(),
                                roof_faces=n,
                                hidden=test.round(3).tolist(),
                            ),
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
    with (folder / "meshes.jsonl").open("w") as f:
        for r, p, v, faces, n in objects:
            f.write(
                json.dumps(
                    dict(
                        id=r["id"],
                        xyz=np.round(v, 5).tolist(),
                        faces=faces.tolist(),
                        roof_faces=n,
                    ),
                    separators=(",", ":"),
                )
                + "\n"
            )
    if errors:
        (folder / "errors.log").write_text("\n".join(errors))
    result = dict(
        tile=meta["tile"],
        owner=meta,
        neighbors=[s.meta["tile"] for s in m.stores],
        repair_notches=args.repair_notches,
        backend=xp.__name__,
        halo_m=args.halo,
        elapsed_s=round(time.time() - start, 3),
        counts=dict(Counter(r["status"] for r in rows)),
        solids=len(objects),
        models=dict(Counter(a[0]["method"] for a in objects)),
        tests=len(checks),
    )
    jsondump(folder / "summary.json", result)
    if getattr(args, "planes", False) and objects:
        from planes import run as extract_planes

        extract_planes(folder)
    if (
        getattr(args, "contacts", False) or getattr(args, "volumes", False)
    ) and objects:
        from contacts import run as check_contacts

        check_contacts(folder, args.cache)
    if getattr(args, "volumes", False) and objects:
        from volumes import run as split_models

        split_models(
            [folder],
            args.cache,
            folder / "architecture",
            getattr(args, "regularize", False),
            getattr(args, "arrange", False),
            getattr(args, "smooth", False),
        )
    if getattr(args, "walls", False) and objects:
        from walls import run as audit_walls

        del objects, masked
        audit_walls(folder, args.cache)

    return (meta["tile"], result["counts"], result["models"], result["elapsed_s"])


def device_plan(gpus, workers):
    """Keep at least one process per GPU. Extra workers share them round-robin."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if not gpus:
        return []
    if len(set(gpus)) != len(gpus) or min(gpus) < 0:
        raise ValueError("GPU IDs must be distinct and nonnegative")
    return [gpus[i % len(gpus)] for i in range(max(workers, len(gpus)))]


def device_queue(ctx, plan):
    if not plan:
        return None
    import cupy as cp
    from gpu_score import votes

    # Check each device and compile before launching the pool. A broken
    # worker initializer can otherwise leave the other workers waiting.
    for i in dict.fromkeys(plan):
        with cp.cuda.Device(i):
            test = votes(np.ones((1, 3)), np.ones(1), np.array([[0, 0, 1]]), cp)
            if test[0] != 1:
                raise RuntimeError(f"GPU {i} failed plane scoring check")
    devices = ctx.Queue()
    for i in plan:
        devices.put(i)
    return devices


def init_run(args, inventory, devices, shared=None):
    global XP, ARGS, INVENTORY
    ARGS = args
    INVENTORY = inventory
    XP = np
    if devices is not None:
        import cupy as cp

        cp.cuda.Device(devices.get()).use()
        XP = cp
    if shared is not None:
        share.setup(*shared)


def task(meta):
    return process(meta, INVENTORY, ARGS, XP)


def task_near(job):
    """One owner with the cached neighbours it can see. Used by batch.py."""
    meta, nearby = job
    result = process(meta, nearby, ARGS, XP)
    # The pool outlives this owner and batch.py may then delete its tiles.
    # Windows cannot delete a file that is still mapped, so release any
    # memory-mapped points held by reference cycles now.
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    stage = sub.add_parser("stage")
    stage.add_argument("input", help="one LAS/LAZ or a directory, recursive")
    stage.add_argument("--epsg", type=int)
    stage.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        help="actual tile xmin ymin xmax ymax (single file)",
    )
    run = sub.add_parser("run")
    run.add_argument("--out", required=True)
    run.add_argument("--tiles", nargs="+", help="owner tile stems, default all")
    run.add_argument(
        "--grid", type=int, default=1, help="N by N ownership windows per tile"
    )
    run.add_argument(
        "--gpus", type=int, nargs="+",
        help="CUDA devices shared by --workers, at least one worker per device",
    )
    run.add_argument("--repair-notches", action="store_true")
    run.add_argument("--inset", type=float, default=0.0)
    run.add_argument("--edge-test", action="store_true")
    run.add_argument(
        "--volumes",
        action="store_true",
        help="Export reversible architectural volumes, including the contacts audit",
    )
    run.add_argument("--planes", action="store_true")
    run.add_argument("--contacts", action="store_true")
    run.add_argument("--walls", action="store_true")
    run.add_argument("--mask-test", action="store_true")
    run.add_argument("--halo", type=float, default=100)
    for cmd in (stage, run):
        cmd.add_argument("--cache", required=True)
        cmd.add_argument("--workers", type=int, default=1)
    run.add_argument(
        "--regularize",
        action="store_true",
        help="Test planar roofs and raised features. Implies --volumes",
    )
    run.add_argument(
        "--arrange",
        action="store_true",
        help="Try joint roof planes on eligible parents. Includes --regularize.",
    )
    run.add_argument(
        "--smooth",
        action="store_true",
        help="Denoise roof facets with fixed joins and volume. Includes --arrange.",
    )
    args = parser.parse_args()
    if getattr(args, "smooth", False):
        args.arrange = True
    if getattr(args, "arrange", False):
        args.regularize = True
    if getattr(args, "regularize", False):
        args.volumes = True
    ctx = mp.get_context("spawn")
    if args.mode == "stage":
        src = Path(args.input)
        files = (
            sorted(f for f in src.rglob("*") if f.suffix.lower() in (".las", ".laz"))
            if src.is_dir()
            else [src]
        )
        if not files or len({s.stem.lower() for s in files}) != len(files):
            parser.error("empty input or duplicate tile stem")
        if args.bounds and len(files) > 1:
            parser.error("use --bounds per tile")
        jobs = [(s, args.cache, args.epsg, args.bounds) for s in files]
        if RAYON_DEFAULT:
            # Decoded points are the same for any thread count.
            os.environ["RAYON_NUM_THREADS"] = str(
                max(1, (os.cpu_count() or 4) // min(args.workers, len(files)))
            )
        with ctx.Pool(args.workers) as pool:
            for res in pool.imap_unordered(stage_one, jobs):
                print(res, flush=True)
    else:
        if args.inset < 0:
            parser.error("inset must be nonnegative")
        if args.halo < 12:
            parser.error("use --halo >=12 m")
        inventory = [
            json.loads(p.read_text())
            for p in sorted(Path(args.cache).glob("*/info.json"))
        ]
        if len({m["epsg"] for m in inventory}) != 1:
            parser.error("empty cache or mixed horizontal CRS")
        if not any("6" in m["classes"] for m in inventory):
            parser.error("no class 6 buildings in cache")
        jobs = [m for m in inventory if not args.tiles or m["tile"] in args.tiles]
        if args.tiles and len(jobs) != len(set(args.tiles)):
            parser.error("missing owner tile")
        if not 1 <= args.grid <= 16:
            parser.error("grid must be 1 through 16")
        if args.grid > 1:
            windows = []
            for m in jobs:
                x, y, X, Y = m["bounds"]
                xs = np.linspace(x, X, args.grid + 1)
                ys = np.linspace(y, Y, args.grid + 1)
                for i in range(args.grid):
                    for j in range(args.grid):
                        key = f"{m['tile']}__r{j}c{i}"
                        windows.append(
                            dict(
                                m,
                                source_tile=m["tile"],
                                tile=key,
                                bounds=[xs[i], ys[j], xs[i + 1], ys[j + 1]],
                            )
                        )
            jobs = windows
        try:
            plan = device_plan(args.gpus, args.workers)
        except ValueError as exc:
            parser.error(str(exc))
        devices = device_queue(ctx, plan)
        n = len(plan) or args.workers
        shared = None
        if n > 1:
            # Workers share per-building jobs, so a heavy window spreads over
            # all of them and one window can use every worker.
            ids = ctx.Queue()
            for i in range(n):
                ids.put(i)
            shared = (ctx.Queue(), [ctx.Queue() for _ in range(n)], ids, ctx.Event())
        with ctx.Pool(
            n if shared else 1,
            initializer=init_run,
            initargs=(args, inventory, devices, shared),
        ) as pool:
            results = pool.imap_unordered(task, jobs)
            # Queued after every window: workers with no window left help others.
            helpers = [pool.apply_async(share.serve) for _ in range(n if shared else 0)]
            for res in results:
                print(res, flush=True)
            if shared:
                shared[3].set()
                for h in helpers:
                    h.get()


if __name__ == "__main__":
    main()
