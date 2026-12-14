"""Bounded, restartable runner for a single non-overlapping flight inventory."""

from pathlib import Path
from types import SimpleNamespace
import hashlib, tempfile, shutil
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
    parser.add_argument("--batch-size", type=int, default=4)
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
    opt = parser.parse_args()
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
        )
    }
    settings["source_hash"] = hashlib.sha256(
        b"".join(
            Path(__file__).with_name(n + ".py").read_bytes()
            for n in [
                "build",
                "regularize",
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

    # Morton order keeps consecutive jobs near one another.
    def key(i):
        x, y = (int(k) for k in cores[i].centroid.coords[0])
        return sum(
            ((x >> j) & 1) << (2 * j) | ((y >> j) & 1) << (2 * j + 1) for j in range(32)
        )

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
    ctx = mp.get_context("spawn")
    if opt.gpus:
        import cupy as cp

        if len(opt.gpus) != len(set(opt.gpus)):
            parser.error("duplicate GPU")
        for d in opt.gpus:
            with cp.cuda.Device(d):
                cp.zeros(1).sum().item()
    with tempfile.TemporaryDirectory(dir=opt.scratch, prefix="lidar-cache-") as tmp:
        cache = Path(tmp)
        live = set()
        for start in range(0, len(owners), opt.batch_size):
            t = time.perf_counter()
            chunk = owners[start : start + opt.batch_size]
            needed = set(
                int(i)
                for j in chunk
                for i in index.query(cores[j].envelope.buffer(opt.halo + 1))
            )
            # Only remove files we created within this process's private temp directory.
            for i in live - needed:
                shutil.rmtree(cache / files[i].stem)
            jobs = [(files[i], cache, opt.epsg, None) for i in sorted(needed - live)]
            if jobs:
                with ctx.Pool(min(opt.stage_workers, len(jobs))) as pool:
                    for res in pool.imap_unordered(stage_one, jobs):
                        print(res, flush=True)
            live = needed
            meta = {
                i: json.loads((cache / files[i].stem / "info.json").read_text())
                for i in sorted(live)
            }
            if len({a["epsg"] for a in meta.values()}) != 1:
                raise ValueError("mixed CRS in local block")
            if not any("6" in a["classes"] for a in meta.values()):
                print(
                    "WARNING: no class 6 in this batch. Inspect classification before interpreting empty results.",
                    flush=True,
                )
            with tempfile.TemporaryDirectory(dir=opt.out, prefix="pending-") as tmpout:
                args = SimpleNamespace(**{**vars(opt), "out": tmpout, "cache": cache})
                devices = None
                workers = opt.workers
                if opt.gpus:
                    devices = ctx.Queue()
                    workers = len(opt.gpus)
                    for i in opt.gpus:
                        devices.put(i)
                with ctx.Pool(
                    min(workers, len(chunk)),
                    initializer=build.init_run,
                    initargs=(args, list(meta.values()), devices),
                ) as pool:
                    for result in pool.imap_unordered(
                        build.task, [meta[i] for i in chunk]
                    ):
                        dest = opt.out / result[0]
                        if dest.exists():
                            raise FileExistsError(dest)
                        (Path(tmpout) / result[0]).rename(dest)
                        print(result, flush=True)
                if devices is not None:
                    devices.close()
            print(
                f"Batch completed in {time.perf_counter()-t:.1f} s with {len(live)} cached tiles",
                flush=True,
            )


if __name__ == "__main__":
    run()
