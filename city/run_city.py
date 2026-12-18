"""Run the eavesdrip hybrid pipeline (Roofer + V7) on every Cambridge tile.

Same commands as runs/run_cambridge_block.sh, but owner by owner with a rolling
point cache (stage a tile when an owner needs it; keep only what this owner and
the next need) and per-owner cleanup, so the city fits in ~15 GB of disk.
Outputs go to runs/city/. Works with the code before and after the regular
policy (one Roofer run); --policy is recorded per tile and must not change
mid-city. On a 16 GB machine use --workers 1 --jobs 2 and do not run the
spot-fix orchestrator at the same time (memory).
Kept per owner (owners/<tile>/): distribution/{parents.city.json, plans.gpkg,
quality.csv, audit.json, validation.json}, grids/{dem,dsm,roof_agl}.tif + grid.json, logs/.
Restartable: owners with owners/<tile>/DONE are skipped.

usage: python city/run_city.py [--workers 1] [--jobs 2] [--roofer EXE] [--policy roofer-first] [--only TILE ...]
"""

import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

E = Path(__file__).resolve().parents[1]  # repository root
LAZ = E / "lidar" / "cambridge_nowalls"
CITY = E / "runs" / "city"
CACHE = CITY / "cache"
EXE = os.environ.get("ROOFER_EXE") or shutil.which("roofer")
# hybrid_finish.py before the regular policy took two positional runs; after it, one run plus --repeat.
NEW_API = "--repeat" in (E / "hybrid_finish.py").read_text()
SCHEMA = E / "runs" / "northampton" / "cityjson.min.schema.json"
PY = sys.executable
PRE = "USGS_LPC_MA_CentralEastern_2021_B21_"


def xy(stem):
    code = stem.split("_")[-1][5:]  # e.g. 325692
    return int(code[:3]), int(code[3:])


def grid_index(stems):
    xs = sorted({xy(s)[0] for s in stems})
    ys = sorted({xy(s)[1] for s in stems})
    return {s: (xs.index(xy(s)[0]), ys.index(xy(s)[1])) for s in stems}


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(CITY / "city.log", "a") as f:
        f.write(line + "\n")


def step(name, args, cwd, logs):
    t0 = time.time()
    with open(logs / f"{name}.log", "w") as f:
        r = subprocess.run([str(a) for a in args], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if r.returncode:
        raise RuntimeError(f"{name} failed (exit {r.returncode}), see {logs / (name + '.log')}")
    return dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--workers", type=int, default=2, help="GIS workers (4 ran out of memory on 16 GB)")
    ap.add_argument("--jobs", type=int, default=4, help="Roofer jobs")
    ap.add_argument("--roofer", default=EXE, help="roofer executable (or set ROOFER_EXE)")
    ap.add_argument("--policy", default="roofer-first", choices=["roofer-first", "strict", "regular"],
                    help="hybrid policy; keep one policy for the whole city (default matches the first 13 tiles)")
    ap.add_argument("--allow-mixed", action="store_true", help="allow a policy different from finished tiles")
    ap.add_argument("--root", type=Path, help="write owners/, work/ and city.log here instead of runs/city "
                    "(trials; the stage cache stays shared)")
    ap.add_argument("--keep-work", action="store_true", help="keep work/<tile> so later stages can be rerun")
    ap.add_argument("--flat", action="store_true", help="pass --flat to hybrid_finish.py (planar fallback)")
    a = ap.parse_args()
    global CITY
    if a.root:
        CITY = a.root.resolve()
        CITY.mkdir(parents=True, exist_ok=True)
    stems = sorted(p.stem for p in LAZ.glob("*.laz"))
    gi = grid_index(stems)
    inv = {v: k for k, v in gi.items()}

    def neighbours(s):
        i, j = gi[s]
        return [inv[(i + di, j + dj)] for di in (-1, 0, 1) for dj in (-1, 0, 1)
                if (di or dj) and (i + di, j + dj) in inv]

    owners = sorted(stems, key=lambda s: gi[s])  # column by column, south to north
    if a.only:
        owners = [s for s in owners if any(s.endswith(o) for o in a.only)]
    if not a.roofer or not Path(a.roofer).exists():
        ap.error("roofer executable not found: pass --roofer or set ROOFER_EXE")
    if a.policy == "regular" and not NEW_API:
        ap.error("--policy regular needs the regular-policy code (hybrid_finish.py --repeat)")
    used = {(CITY / "owners" / s / "policy.txt").read_text().split()[0] if (CITY / "owners" / s / "policy.txt").exists()
            else "roofer-first" for s in owners if (CITY / "owners" / s / "DONE").exists()}
    if used - {a.policy} and not a.allow_mixed:
        ap.error(f"finished tiles used {sorted(used)}; refusing --policy {a.policy} (use --allow-mixed)")
    log(f"policy {a.policy}, {'regular-policy code' if NEW_API else 'pre-regular code'}")
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = [s for s in owners if not (CITY / "owners" / s / "DONE").exists()]
    log(f"{len(owners)} owners, {len(todo)} to run")
    def one(n, s):
        O = CITY / "owners" / s
        W = CITY / "work" / s
        if W.exists():
            shutil.rmtree(W)
        logs = O / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        W.mkdir(parents=True)
        need = [s] + neighbours(s)
        # Keep only tiles this owner or the next one needs (peak ~9 tiles, ~5 GB).
        keep = set()
        for t in todo[n:n + 2]:
            keep |= {t, *neighbours(t)}
        for c in list(CACHE.iterdir()):
            if c.name not in keep:
                try:
                    shutil.rmtree(c)
                except OSError as e:  # a reader still has points.npy mapped: drop the marker so it is restaged
                    (c / "info.json").unlink(missing_ok=True)
                    log(f"cache {c.name[-6:]} not removed: {e}")
        t0 = time.time()
        times = {}
        for t in need:
            if not (CACHE / t / "info.json").exists():
                times[f"stage_{t[-6:]}"] = step(f"stage_{t[-6:]}", [PY, E / "build.py", "stage", LAZ / f"{t}.laz",
                                                                   "--cache", CACHE, "--workers", 1], W, logs)
        box = json.loads((CACHE / s / "info.json").read_text())["bounds"]
        owner_laz = LAZ / f"{s}.laz"
        times["run"] = step("run", [PY, E / "build.py", "run", "--cache", CACHE, "--tiles", s, "--out", "pilot7",
                                    "--grid", 2, "--workers", a.workers, "--halo", 250, "--smooth"], W, logs)
        times["volumes"] = step("volumes", [PY, E / "volumes.py", "pilot7", "--cache", CACHE, "--out", "smooth7",
                                            "--smooth", "--workers", a.workers], W, logs)
        times["lines"] = step("lines", [PY, E / "roof_lines.py", "smooth7"], W, logs)
        keep_outline = ["--no-straighten"] if NEW_API and a.policy != "regular" else []
        times["prepare"] = step("prepare", [PY, E / "roofer_trial.py", "prepare", "inputs", "pilot7", *keep_outline],
                                W, logs)
        times["infill"] = step("infill", [PY, E / "roofer_infill.py", "inputs", CACHE, "smooth7", owner_laz,
                                          "proxies.las"], W, logs)
        clouds = [owner_laz] + [LAZ / f"{t}.laz" for t in neighbours(s)]
        if (W / "proxies.las").exists():
            clouds.append(W / "proxies.las")
        repeat = a.policy != "regular"
        runs = ["--runs", 2] if NEW_API and repeat else []
        times["roofer"] = step("roofer", [PY, E / "roofer_pair.py", "inputs", a.roofer, "nativePair", *clouds,
                                          "--jobs", a.jobs, "--serial", *runs], W, logs)
        if NEW_API:
            fin = [PY, E / "hybrid_finish.py", CACHE, "inputs", "smooth7", "nativePair/first", "result", *box,
                   "--workers", a.workers, "--policy", a.policy, *(["--repeat", "nativePair/second"] if repeat else []),
                   *(["--flat"] if a.flat else [])]
        else:
            fin = [PY, E / "hybrid_finish.py", CACHE, "inputs", "smooth7", "nativePair/first", "nativePair/second",
                   "result", *box, "--workers", a.workers]
        times["finish"] = step("finish", fin, W, logs)
        times["export"] = step("export", [PY, E / "export_open.py", "result/buildings", "distribution"], W, logs)
        times["validate"] = step("validate", [PY, E / "validate_cityjson.py", "distribution", SCHEMA], W, logs)
        # Keep what the spot-fix and the final city model need.
        D = O / "distribution"
        G = O / "grids"
        D.mkdir(exist_ok=True)
        G.mkdir(exist_ok=True)
        for f in ("parents.city.json", "quality.csv", "audit.json", "validation.json"):
            (shutil.copy if a.keep_work else shutil.move)(str(W / "distribution" / f), D / f)
        subprocess.run(["ogr2ogr", "-f", "GPKG", str(D / "plans.gpkg"), str(W / "distribution" / "buildings.gpkg"),
                        "buildings"], check=True)
        for f in ("dem.tif", "dsm.tif", "roof_agl.tif", "grid.json"):
            (shutil.copy if a.keep_work else shutil.move)(str(W / "result" / "grids" / f), G / f)
        for f in ("performance.json",):
            if (W / "result" / f).exists():
                shutil.copy(W / "result" / f, O / f)
        rep = W / "smooth7" / "report.json"
        if rep.exists():
            shutil.copy(rep, O / "volumes_report.json")
        if not a.keep_work:
            shutil.rmtree(W)
        times["total"] = time.time() - t0
        (O / "timings.json").write_text(json.dumps({k: round(v, 1) for k, v in times.items()}, indent=1))
        (O / "policy.txt").write_text(f"{a.policy} {'regular-policy code' if NEW_API else 'pre-regular code'}\n")
        (O / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        free = shutil.disk_usage(E).free / 2**30
        log(f"{s} done in {times['total'] / 60:.1f} min ({n + 1}/{len(todo)}), cache {len(list(CACHE.iterdir()))} tiles, "
            f"{free:.1f} GB free")

    failed = []
    for n, s in enumerate(todo):
        try:
            one(n, s)
        except Exception as e:  # one bad tile must not stall the rest; a rerun skips DONE tiles
            failed.append(s)
            log(f"{s} FAILED: {e}")
    log(f"ALL OWNERS DONE, {len(failed)} failed: {[f[-6:] for f in failed]}" if failed else "ALL OWNERS DONE")


if __name__ == "__main__":
    main()
