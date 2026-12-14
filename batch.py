"""Bounded, restartable runner for a single non-overlapping flight inventory.

Owners stream through one persistent reconstruction pool in Hilbert order while
a second pool stages neighbours ahead of them. A staged tile stays in scratch
while a pending owner still needs it, up to --cache-tiles. Over that budget the
tile needed furthest in the future is removed first and decoded again later.
Each owner sees the same cached neighbours as a direct build.py run."""

from pathlib import Path
from types import SimpleNamespace
import hashlib, tempfile, shutil, queue, bisect
import build
from build import json, np, argparse, mp, sh, time, stage_one, jsondump
import laspy


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--scratch", type=Path, required=True, help="Parent of a new temporary cache"
    )
    parser.add_argument("--tiles", nargs="+", help="optional owner tile stems")
    parser.add_argument("--stage-workers", type=int, default=2)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="owners admitted ahead of reconstruction, at least workers plus stage workers",
    )
    parser.add_argument(
        "--cache-tiles",
        type=int,
        default=32,
        help="most staged tiles kept in scratch, about 20 bytes per retained point each",
    )
    parser.add_argument("--epsg", type=int)
    parser.add_argument(
        "--workers", type=int, default=2, help="CPU reconstruction processes"
    )
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--halo", type=float, default=100.0)
    parser.add_argument("--inset", type=float, default=0.0)
    parser.add_argument(
        "--volumes",
        action="store_true",
        help="Export reversible architectural volumes, including the contacts audit",
    )
    parser.add_argument("--planes", action="store_true")
    parser.add_argument("--contacts", action="store_true")
    parser.add_argument("--walls", action="store_true")
    parser.add_argument("--mask-test", action="store_true")
    parser.add_argument("--edge-test", action="store_true")
    parser.add_argument("--repair-notches", action="store_true")
    parser.add_argument(
        "--regularize",
        action="store_true",
        help="Test planar roofs and raised features. Implies --volumes",
    )
    parser.add_argument(
        "--arrange",
        action="store_true",
        help="Try joint roof planes on eligible parents. Includes --regularize.",
    )
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Denoise roof facets with fixed joins and volume. Includes --arrange.",
    )
    opt = parser.parse_args()
    if getattr(opt, "smooth", False):
        opt.arrange = True
    if getattr(opt, "arrange", False):
        opt.regularize = True
    if getattr(opt, "regularize", False):
        opt.volumes = True
    if (
        min(opt.batch_size, opt.stage_workers, opt.workers) < 1
        or opt.halo < 12
        or opt.inset < 0
    ):
        parser.error("invalid size or distance")
    files = sorted(
        f for f in opt.input.rglob("*") if f.suffix.lower() in (".laz", ".las")
    )
    if not files or len(files) != len(set(f.stem.lower() for f in files)):
        parser.error("need unique LAS/LAZ stems")
    if opt.tiles and set(opt.tiles) - set(f.stem for f in files):
        parser.error("unknown owner")
    settings = {
        k: v
        for k, v in vars(opt).items()
        if k
        not in (
            "tiles",
            "input",
            "out",
            "scratch",
            "workers",
            "stage_workers",
            "batch_size",
            "cache_tiles",
        )
    }
    settings["source_hash"] = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(n + ".py").read_bytes()
            for n in [
                "build",
                "regularize",
                "arrangement",
                "smooth",
                "share",
                "fast",
                "tiles",
                "outlines",
                "roofs",
                "architecture",
                "contacts",
                "partition",
                "reassemble",
                "volumes",
                "planes",
                "batch",
                "walls",
                "facades",
                "verify",
            ]
        )
    ).hexdigest()
    stamps = [[str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns] for f in files]
    settings["inventory_hash"] = hashlib.sha256(json.dumps(stamps).encode()).hexdigest()
    opt.scratch.mkdir(parents=True, exist_ok=True)
    opt.out.mkdir(parents=True, exist_ok=True)
    manifest = opt.out / "batch.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError("Inventory, code or settings changed. Use fresh --out")
    elif any(opt.out.iterdir()):
        raise ValueError("choose a new output directory")
    else:
        jsondump(manifest, settings)
    cores = []
    for f in files:
        with laspy.open(f, read_evlrs=False) as src:
            h = src.header
            cores.append(sh.box(*h.mins[:2], *h.maxs[:2]))
    index = sh.STRtree(cores)

    # Hilbert order keeps consecutive owners and their neighbours together.
    def key(i):
        x, y = (int(k) for k in cores[i].centroid.coords[0])
        d, s = 0, 1 << 26
        while s:
            rx, ry = int(x & s > 0), int(y & s > 0)
            d += s * s * ((3 * rx) ^ ry)
            if not ry:
                if rx:
                    x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            s >>= 1
        return d

    owners = sorted(
        (
            i
            for i, f in enumerate(files)
            if (not opt.tiles or f.stem in opt.tiles)
            and not (opt.out / f.stem / "summary.json").exists()
        ),
        key=key,
    )
    print(len(owners), "owners remaining", flush=True)
    if not owners:
        return
    # The same neighbourhood test as before: header boxes within the halo.
    needed = [
        sorted(int(i) for i in index.query(cores[j].envelope.buffer(opt.halo + 1)))
        for j in owners
    ]
    if opt.cache_tiles < max(map(len, needed)):
        parser.error(f"--cache-tiles must be at least {max(map(len, needed))}")
    uses = {}
    for k, near in enumerate(needed):
        for t in near:
            uses.setdefault(t, []).append(k)
    remaining = {t: len(k) for t, k in uses.items()}
    ctx = mp.get_context("spawn")
    if opt.gpus:
        import cupy as cp

        if len(opt.gpus) != len(set(opt.gpus)):
            parser.error("duplicate GPU")
        for d in opt.gpus:
            with cp.cuda.Device(d):
                cp.zeros(1).sum().item()
    workers = len(opt.gpus) if opt.gpus else opt.workers
    ahead = max(opt.batch_size, workers + opt.stage_workers)
    with tempfile.TemporaryDirectory(
        dir=opt.scratch, prefix="lidar-cache-"
    ) as tmp, tempfile.TemporaryDirectory(dir=opt.out, prefix="pending-") as tmpout:
        cache = Path(tmp)
        args = SimpleNamespace(**{**vars(opt), "out": tmpout, "cache": cache})
        devices = None
        if opt.gpus:
            devices = ctx.Queue()
            for i in opt.gpus:
                devices.put(i)
        events = queue.Queue()
        staged = {}  # tile index -> info.json contents
        staging = set()
        waiting = []  # owner positions admitted, not yet submitted
        running = set()
        admitted = 0  # next owner position to admit
        done = 0
        start = time.perf_counter()

        def evict(t):
            shutil.rmtree(cache / files[t].stem)
            del staged[t]

        def next_use(t):
            # Positions below `admitted` are finished, waiting or running.
            k = bisect.bisect_left(uses[t], admitted)
            return uses[t][k] if k < len(uses[t]) else len(owners)

        with ctx.Pool(opt.stage_workers) as stagers, ctx.Pool(
            workers, initializer=build.init_run, initargs=(args, None, devices)
        ) as pool:
            while done < len(owners):
                # Admit owners in order while their neighbours fit in the cache.
                while admitted < len(owners) and len(waiting) + len(running) < ahead:
                    busy = set().union(*(needed[k] for k in [*waiting, *running]))
                    want = set(needed[admitted])
                    spare = sorted(
                        (t for t in staged if t not in busy and t not in want),
                        key=next_use,
                    )
                    while spare and len(set(staged) | staging | want) > opt.cache_tiles:
                        evict(spare.pop())
                    if len(set(staged) | staging | want) > opt.cache_tiles:
                        break
                    waiting.append(admitted)
                    for t in needed[admitted]:
                        if t not in staged and t not in staging:
                            staging.add(t)
                            stagers.apply_async(
                                stage_one,
                                ((files[t], cache, opt.epsg, None),),
                                callback=lambda r, t=t: events.put(("staged", t, r)),
                                error_callback=lambda e: events.put(("error", e)),
                            )
                    admitted += 1
                # Submit every waiting owner whose neighbours are all staged.
                for k in [k for k in waiting if set(needed[k]) <= set(staged)]:
                    waiting.remove(k)
                    running.add(k)
                    nearby = [staged[t] for t in needed[k]]
                    if len({a["epsg"] for a in nearby}) != 1:
                        raise ValueError("mixed CRS in local block")
                    if not any("6" in a["classes"] for a in nearby):
                        print(
                            "WARNING: no class 6 near",
                            files[owners[k]].stem,
                            "Inspect classification before interpreting empty results.",
                            flush=True,
                        )
                    pool.apply_async(
                        build.task_near,
                        ((staged[owners[k]], nearby),),
                        callback=lambda r, k=k: events.put(("done", k, r)),
                        error_callback=lambda e: events.put(("error", e)),
                    )
                event = events.get()
                if event[0] == "error":
                    raise event[1]
                if event[0] == "staged":
                    _, t, message = event
                    print(message, flush=True)
                    staging.discard(t)
                    staged[t] = json.loads(
                        (cache / files[t].stem / "info.json").read_text()
                    )
                    continue
                _, k, result = event
                dest = opt.out / result[0]
                if dest.exists():
                    raise FileExistsError(dest)
                (Path(tmpout) / result[0]).rename(dest)
                running.discard(k)
                done += 1
                print(result, flush=True)
                for t in needed[k]:
                    remaining[t] -= 1
                    if not remaining[t] and t in staged:
                        evict(t)
                print(
                    f"{done}/{len(owners)} owners in {time.perf_counter()-start:.1f} s,"
                    f" {len(staged)} cached tiles",
                    flush=True,
                )
            if devices is not None:
                devices.close()


if __name__ == "__main__":
    run()
