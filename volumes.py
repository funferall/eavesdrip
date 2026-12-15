"""Build a complete parent-to-piece partition from the v3 or v4 roof mesh."""

import build
from pathlib import Path
import hashlib, argparse, json, csv
from collections import Counter, deque
import share
from contextlib import ExitStack
import shapefile
import shapely as sh
from shapely.affinity import translate
import numpy as np
from fast import Writer, put_mesh
from partition import partition, graph_plan, validate, volume
from reassemble import join, init_parent, emit, rebuild
from tiles import Mosaic, jsondump
from roofs import design, fit


def prepare(obj, cloud, step, epsg):
    uid = obj["id"]
    group = "E" + str(epsg) + "_" + uid
    v = np.asarray(obj["xyz"])
    f = np.asarray(obj["faces"])
    nt = obj["roof_faces"]
    origin = np.floor(v[:, :2].min(0))
    v[:, :2] -= origin
    parent_plan = graph_plan(v, f[:nt])
    oldvol = volume(v, f)
    q = cloud[cloud[:, 3] == 6, :3].copy()
    q[:, :2] -= origin
    q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
    q = q[sh.contains_xy(parent_plan, *q[:, :2].T)]
    if step is not None:
        step = step - origin
    note = ""
    for mode in ("FULL", "NO_CAPS", "UNCHANGED"):
        try:
            if mode == "UNCHANGED":
                parts = [
                    dict(
                        v=v,
                        f=f,
                        nt=nt,
                        plan=parent_plan,
                        kind="CORE",
                        evidence="BASE",
                        slot=0,
                    )
                ]
                cuts = []
            else:
                parts, cuts = partition(v, f, nt, q, step, mode == "FULL")
                if len(parts) == 1:
                    parts[0].update(v=v, f=f, nt=nt, origin=origin)
            hosts = {}
            for item in parts:
                item["v"] = np.round(item["v"] + np.r_[origin, 0.0], 7)
                item["vol"] = validate(item["v"], item["f"])
                item["plan"] = translate(item["plan"], *origin)
                data = (
                    group.encode()
                    + item["kind"].encode()
                    + sh.normalize(sh.set_precision(item["plan"], 0.001)).wkb
                )
                item["id"] = "V" + hashlib.blake2s(data, digest_size=13).hexdigest()
                if item["kind"] != "RAISED":
                    hosts[item["slot"]] = item["id"]
            if len({a["id"] for a in parts}) != len(parts):
                raise ValueError("key collision")
            for item in parts:
                item["host"] = hosts[item["slot"]] if item["kind"] == "RAISED" else ""
            whole, F, digest, pairs = join([(r["v"], r["f"]) for r in parts])
            newvol = validate(whole, F)
            if pairs < len(parts) - 1 or abs(
                newvol - sum(a["vol"] for a in parts)
            ) > max(1e-6, oldvol * 1e-10):
                raise ValueError("unpaired internal wall")
            if abs(newvol - oldvol) > max(0.0001, 0.00000005 * oldvol):
                raise ValueError("volume changed")
            for c in cuts:
                c["line"] += origin
            return (
                parts,
                cuts,
                dict(
                    PARENT_ID=uid,
                    GROUP_KEY=group,
                    N_PIECES=len(parts),
                    SHELL_HASH=digest,
                    TOTAL_M3=newvol,
                ),
                whole,
                F,
                dict(
                    mode=mode,
                    prior_m3=oldvol,
                    delta_m3=newvol - oldvol,
                    interfaces=pairs,
                    reason=note,
                ),
            )
        except (
            ValueError,
            sh.errors.GEOSException,
            np.linalg.LinAlgError,
            RuntimeError,
        ) as exc:
            if mode == "UNCHANGED":
                raise
            note += mode + " " + str(exc) + " | "
    raise RuntimeError("unreachable")


def schema(w):
    for k, n in [
        ("BID", 30),
        ("PIECE_ID", 30),
        ("PARENT_ID", 25),
        ("GROUP_KEY", 36),
        ("HOST_ID", 30),
        ("KIND", 12),
        ("EVIDENCE", 15),
        ("STATUS", 12),
        ("METHOD", 15),
        ("SHELL_HASH", 24),
    ]:
        w.field(k, "C", n)
    for k in ["N_PIECES", "ROOF_N", "HIGH_PTS", "RING_PTS"]:
        w.field(k, "N", 9)
    for k in ["VOL_M3", "TOTAL_M3", "PLAN_M2", "RISE_M"]:
        w.field(k, "N", 20, 7)
    w.field("LOD_GOAL", "C", 6)
    w.field("OVERHANG", "C", 12)


def divide(job):
    """Partition one parent and optionally regularize it. Any worker may run
    this. Returns the partition with the feature and roof QA rows it adds."""
    obj, q, step, epsg, row, regularize, whole_roof, smooth = job
    edits = []
    logs, planes = [], []
    parts, cuts, meta, v, f, diag = prepare(obj, q, step, epsg)
    meta.update(STATUS=row["status"], METHOD=row["method"])
    trial = None
    if regularize:
        from regularize import improve

        old_hash = meta["SHELL_HASH"]
        v, f = improve(parts, q, meta, v, f, logs, planes)
        if whole_roof:
            from arrangement import arrange

            v, f, trial = arrange(parts, q, meta, v, f, diag["prior_m3"])
            diag["arranged"] = int(trial["decision"] == "accepted")
        if smooth:
            from smooth import refine

            v, f, edits = refine(parts, q, meta, v, f)
            diag["smoothed"] = sum(r["decision"] == "accepted" for r in edits)
        diag["refined"] = int(meta["SHELL_HASH"] != old_hash)
        if diag["refined"]:
            diag["interfaces"] = (sum(len(it["f"]) for it in parts) - len(f)) // 2
        diag.update(delta_m3=meta["TOTAL_M3"] - diag["prior_m3"])
    return parts, cuts, meta, v, f, diag, logs, planes, trial, edits


def check(job):
    """Audit one written layer, or rebuild parents from pieces. Any worker may run this."""
    import verify

    name, dest, count = job
    if name == "roundtrip":
        return rebuild(dest / "pieces.shp")
    return verify.audit(dest, set(), count_override=count, layer=name)


def run(folders, cache, dest, regularize=False, whole_roof=False, smooth=False):
    whole_roof = whole_roof or smooth
    smoothing = []
    regularize = regularize or whole_roof
    trials = []
    logs = []
    planes = []

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    summary = [json.loads((folder / "summary.json").read_text()) for folder in folders]
    if not summary or len({s["owner"]["epsg"] for s in summary}) != 1:
        raise ValueError("supply one projection")
    epsg = summary[0]["owner"]["epsg"]
    seen = set()
    parent_rows = []
    piece_rows = []
    counter = Counter()
    with ExitStack() as stack:

        def writer(name, kind):
            w = stack.enter_context(Writer(str(dest / name), shapeType=kind))
            (dest / (name + ".prj")).write_text(
                build.CRS.from_epsg(epsg).to_wkt("WKT1_ESRI")
            )
            (dest / (name + ".cpg")).write_text("UTF-8")
            return w

        w = writer("pieces", shapefile.MULTIPATCH)
        schema(w)
        a = writer("piece_plans", shapefile.POLYGON)
        schema(a)
        parents = writer("parents", shapefile.MULTIPATCH)
        init_parent(parents)
        lines = writer("joins", shapefile.POLYLINE)
        lines.field("PARENT_ID", "C", 25)
        lines.field("GROUP_KEY", "C", 36)
        lines.field("KIND", "C", 12)
        stream = stack.enter_context((dest / "volumes.jsonl").open("w"))
        for folder, s in zip(folders, summary, strict=True):
            if not s["solids"]:
                continue
            db = [
                json.loads((Path(cache) / t / "info.json").read_text())
                for t in s["neighbors"]
            ]
            m = Mosaic(
                cache,
                db,
                np.array(s["owner"]["bounds"]) + np.array([-1, -1, 1, 1]) * s["halo_m"],
            )
            data = {
                r["id"]: r
                for r in csv.DictReader((folder / "candidates.csv").open())
                if r.get("volume_m3")
            }
            stepfile = folder / "contacts" / "steps.csv"
            if not stepfile.exists():
                raise ValueError("run contacts.py first for " + str(folder))
            steps = {
                r["id"]: np.array(
                    [float(r[k]) for k in ["x1", "y1", "x2", "y2"]]
                ).reshape(2, 2)
                for r in csv.DictReader(stepfile.open())
                if r.get("status") == "PARTS"
            }
            local = deque()

            def pending(source):
                for obj in map(json.loads, source):
                    uid = obj["id"]
                    row = data[uid]
                    if uid in seen:
                        raise ValueError("duplicate parent " + uid)
                    seen.add(uid)
                    xy = np.array(obj["xyz"])[:, :2]
                    q = m.query(np.r_[xy.min(0), xy.max(0)])
                    local.append((uid, row))
                    yield obj, q, steps.get(
                        uid
                    ), epsg, row, regularize, whole_roof, smooth

            with (folder / "meshes.jsonl").open() as source:
                # Buildings may be divided in other workers; results return in order.
                for (
                    parts,
                    cuts,
                    meta,
                    v,
                    f,
                    diag,
                    found,
                    fits,
                    trial,
                    edits,
                ) in share.imap(divide, pending(source)):
                    uid, row = local.popleft()
                    if trial is not None:
                        trials.append(trial)
                    smoothing.extend(edits)
                    logs.extend(found)
                    planes.extend(fits)
                    emit(parents, meta, v, f)
                    parent_rows.append(
                        dict(
                            **meta,
                            **diag,
                            owner=folder.name,
                            flags=row["flags"],
                            caps=sum(it["kind"] == "RAISED" for it in parts),
                            joins=len(cuts)
                        )
                    )
                    for cut in cuts:
                        lines.line([cut["line"].tolist()])
                        lines.record(uid, meta["GROUP_KEY"], cut["kind"])
                    group = []
                    for it in parts:
                        counter[it["kind"]] += 1
                        pid = it["id"]
                        P = it["v"]
                        T = it["f"]
                        attrs = dict(
                            BID=pid,
                            PIECE_ID=pid,
                            PARENT_ID=uid,
                            GROUP_KEY=meta["GROUP_KEY"],
                            HOST_ID=it["host"],
                            KIND=it["kind"],
                            EVIDENCE=it["evidence"],
                            STATUS=meta["STATUS"],
                            METHOD=meta["METHOD"],
                            SHELL_HASH=meta["SHELL_HASH"],
                            N_PIECES=len(parts),
                            ROOF_N=it["nt"],
                            HIGH_PTS=it.get("samples"),
                            RING_PTS=it.get("surround"),
                            VOL_M3=it["vol"],
                            TOTAL_M3=meta["TOTAL_M3"],
                            PLAN_M2=it["plan"].area,
                            RISE_M=it.get("height"),
                            LOD_GOAL="2.2",
                            OVERHANG="UNMODELED",
                        )
                        put_mesh(w, P, T)
                        g = sh.orient_polygons(it["plan"], exterior_cw=True)
                        a.poly([list(t.coords) for t in [g.exterior, *g.interiors]])
                        w.record(*attrs.values())
                        a.record(*attrs.values())
                        piece_rows.append(attrs)
                        group.append(
                            dict(attributes=attrs, xyz=P.tolist(), faces=T.tolist())
                        )
                    stream.write(
                        json.dumps(dict(**meta, pieces=group), separators=(",", ":"))
                        + "\n"
                    )
            print(folder.name, len(parent_rows), counter, flush=True)
    build.csvfile(dest / "parents.csv", parent_rows)
    build.csvfile(dest / "pieces.csv", piece_rows)
    report = dict(
        counts=counter,
        multi=sum(r["N_PIECES"] > 1 for r in parent_rows),
        with_caps=sum(r["caps"] > 0 for r in parent_rows),
        modes=Counter(r["mode"] for r in parent_rows),
        max_delta_m3=max([abs(r["delta_m3"]) for r in parent_rows] or [0]),
    )
    if regularize:
        build.csvfile(dest / "features_qa.csv", logs)
        build.csvfile(dest / "roof_qa.csv", planes)
        report.update(
            features=Counter(r["decision"] for r in logs),
            roofs=Counter(r["decision"] for r in planes),
        )
    if whole_roof:
        build.csvfile(dest / "arrangement_qa.csv", trials)
        report["arrangement"] = Counter(i["decision"] for i in trials)
    if smooth:
        build.csvfile(dest / "smooth_qa.csv", smoothing)
        report["smoothing"] = Counter(r["decision"] for r in smoothing)
    if parent_rows:
        # Three independent read-back checks of the finished layers.
        checks = [
            ("pieces", dest, len(piece_rows)),
            ("parents", dest, len(parent_rows)),
            ("roundtrip", dest, None),
        ]
        for (name, _, _), result in zip(checks, share.imap(check, checks)):
            report[name] = result
    jsondump(dest / "report.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--regularize", action="store_true")
    p.add_argument("--arrange", action="store_true")
    p.add_argument("--smooth", action="store_true")
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Processes sharing per-building jobs. Output is the same for any count.",
    )
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    job = (
        [a.parent for a in sorted(args.folder.rglob("summary.json"))],
        args.cache,
        args.out,
        args.regularize,
        args.arrange,
        args.smooth,
    )
    if args.workers == 1:
        run(*job)
    else:
        import multiprocessing as mp

        # Same arrangement as build.py run: one worker consolidates in order
        # while every worker, that one included, runs queued building jobs.
        ctx = mp.get_context("spawn")
        ids = ctx.Queue()
        for i in range(args.workers):
            ids.put(i)
        shared = (
            ctx.Queue(),
            [ctx.Queue() for _ in range(args.workers)],
            ids,
            ctx.Event(),
        )
        with ctx.Pool(args.workers, initializer=share.setup, initargs=shared) as pool:
            main = pool.apply_async(run, job)
            helpers = [pool.apply_async(share.serve) for _ in range(args.workers)]
            main.get()
            shared[3].set()
            for h in helpers:
                h.get()
