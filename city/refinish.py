"""Rerun the last stages (finish, export, validate) on a kept run_city.py work folder.

usage: python city/refinish.py WORK_DIR OWNER_OUT [--flat] [--workers 1] [--policy regular]

WORK_DIR comes from run_city.py --keep-work (inputs/, smooth7/, nativePair/first).
Writes WORK_DIR/result_<name>/ and WORK_DIR/distribution_<name>/ (name = OWNER_OUT's
last folder) and collects the run_city.py owner layout in OWNER_OUT, so finish-stage
variants (e.g. --flat) can be compared without rerunning eavesdrip or Roofer.
"""

import argparse, json, shutil, subprocess, sys, time
from pathlib import Path

E = Path(__file__).resolve().parents[1]
CACHE = E / "runs" / "city" / "cache"
SCHEMA = E / "runs" / "northampton" / "cityjson.min.schema.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("owner", type=Path)
    ap.add_argument("--flat", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--policy", default="regular", choices=["regular", "roofer-first", "strict"])
    a = ap.parse_args()
    W, O = a.work.resolve(), a.owner.resolve()
    tile = W.name
    name = O.name if O.name != tile else O.parent.name
    res, dist = W / f"result_{name}", W / f"distribution_{name}"
    for d in (res, dist):
        if d.exists():
            shutil.rmtree(d)
    box = json.loads((CACHE / tile / "info.json").read_text())["bounds"]
    logs = O / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    times = {}

    def step(n, args):
        t0 = time.time()
        with open(logs / f"{n}.log", "w") as f:
            r = subprocess.run([str(x) for x in args], cwd=W, stdout=f, stderr=subprocess.STDOUT)
        times[n] = round(time.time() - t0, 1)
        if r.returncode:
            sys.exit(f"{n} failed, see {logs / (n + '.log')}")

    step("finish", [sys.executable, E / "hybrid_finish.py", CACHE, "inputs", "smooth7", "nativePair/first", res.name,
                    *box, "--workers", a.workers, "--policy", a.policy, *(["--flat"] if a.flat else [])])
    step("export", [sys.executable, E / "export_open.py", f"{res.name}/buildings", dist.name])
    step("validate", [sys.executable, E / "validate_cityjson.py", dist.name, SCHEMA])
    D, G = O / "distribution", O / "grids"
    D.mkdir(parents=True, exist_ok=True)
    G.mkdir(exist_ok=True)
    for f in ("parents.city.json", "quality.csv", "audit.json", "validation.json"):
        shutil.copy(dist / f, D / f)
    if (D / "plans.gpkg").exists():
        (D / "plans.gpkg").unlink()
    subprocess.run(["ogr2ogr", "-f", "GPKG", str(D / "plans.gpkg"), str(dist / "buildings.gpkg"), "buildings"], check=True)
    for f in ("dem.tif", "dsm.tif", "roof_agl.tif", "grid.json"):
        shutil.copy(res / "grids" / f, G / f)
    shutil.copy(res / "performance.json", O / "performance.json")
    (O / "timings.json").write_text(json.dumps(times, indent=1))
    (O / "policy.txt").write_text(f"{a.policy}{' flat' if a.flat else ''} regular-policy code\n")
    (O / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"{O.name}: {times}")


if __name__ == "__main__":
    main()
