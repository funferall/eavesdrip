"""Spot-fix every finished owner tile with free rules: no agents, no API.

For each owner whose neighbours are finished:
  prepare.py --mosaic   stitched grids, roofprints, parcels
  triage.py             score every building against the LiDAR, flag candidates
  auto_split.py         clean row-house splits (roofprint per parcel)
  rule_policy.py        rebuild and judge everything else (splits, flat tiers, missed buildings)
Decisions land in runs/city/spotfix/<owner>/ledger.csv; merge_city.py applies them.
The rules need the 4-band MassGIS 2025 orthos for a vegetation check; the tiles are
downloaded into paint/_downloads/2025 (shared with paint_city.py) unless --ortho is given.
Restartable: an owner with rules.ok is skipped.

usage: python spotfix_city.py [--root runs/city] [--only 324693 ...] [--ortho ORTHO.vrt] [--redo]
"""

import argparse, json, subprocess, sys, time
from pathlib import Path

import numpy as np
from osgeo import gdal

E = Path(__file__).resolve().parents[1]  # repository root
sys.path.insert(0, str(E / "city"))
from paint_city import TILE, fetch, usng_tile  # noqa: E402

SKILL = E / ".claude" / "skills" / "building-spotfix" / "scripts"
PY = sys.executable
MB = E / "massgis"
REFS = ["--roofprints", MB / "structures/cambridge/structures_poly_49.shp",
        "--parcels", MB / "parcels/cambridge/L3_SHP_M049_Cambridge/M049TaxPar_CY26_FY27.shp",
        "--assess", MB / "parcels/cambridge/L3_SHP_M049_Cambridge/M049Assess_CY26_FY27.dbf"]
HALO = 200.0  # the mosaic reaches this far past the owner; so must the orthos


def log(root, msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(root / "spotfix.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args):
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError((r.stdout[-600:] + r.stderr[-600:]).strip())
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""


def ready_owners(owners, only):
    """Finished owners whose neighbours (those that exist) are finished too."""
    stems = {p.name for p in owners.iterdir() if p.is_dir()}
    done = {s for s in stems if (owners / s / "DONE").exists()}
    if only:
        return sorted(s for s in done if any(s.endswith(o) for o in only)), []
    allxy = {(int(s[-6:-3]), int(s[-3:])): s for s in stems}
    xs, ys = sorted({x for x, _ in allxy}), sorted({y for _, y in allxy})
    ok, wait = [], []
    for s in sorted(done):
        i, j = xs.index(int(s[-6:-3])), ys.index(int(s[-3:]))
        nb = [allxy.get((xs[i + a], ys[j + b])) for a in (-1, 0, 1) for b in (-1, 0, 1)
              if (a or b) and 0 <= i + a < len(xs) and 0 <= j + b < len(ys)]
        (ok if all(n is None or n in done for n in nb) else wait).append(s)
    return ok, wait


def ortho_vrt(ws, dl):
    """VRT of the 2025 JP2s (all four bands) covering the owner plus the mosaic halo."""
    b = json.loads((ws / "config.json").read_text())["owner_bounds"]
    x0, y0, x1, y1 = b[0] - HALO, b[1] - HALO, b[2] + HALO, b[3] + HALO
    tiles = [usng_tile(e, n) for e in np.arange(np.floor(x0 / TILE) * TILE, x1, TILE)
             for n in np.arange(np.floor(y0 / TILE) * TILE, y1, TILE)]
    jp2 = [str(p) for p in (fetch("2025", t, dl) for t in tiles) if p]
    if not jp2:
        raise RuntimeError(f"no 2025 orthos for {tiles}")
    vrt = ws / "ortho2025.vrt"
    gdal.BuildVRT(str(vrt), jp2)
    return vrt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=E / "runs" / "city")
    ap.add_argument("--owners", type=Path, help="folder of owner folders, also the grid mosaic (default ROOT/owners)")
    ap.add_argument("--only", nargs="+", help="just these owners (suffix match), ignoring neighbour readiness")
    ap.add_argument("--ortho", type=Path, help="one VRT of 4-band 2025 orthos for every owner (skips downloading)")
    ap.add_argument("--redo", action="store_true", help="run the rules again on owners that have rules.ok")
    a = ap.parse_args()
    root = a.root.resolve()
    owners = (a.owners or root / "owners").resolve()
    spot = root / "spotfix"
    spot.mkdir(parents=True, exist_ok=True)
    dl = root / "paint" / "_downloads"
    gdal.UseExceptions()
    ready, waiting = ready_owners(owners, a.only)
    if waiting:
        log(root, f"{len(waiting)} owners wait for their neighbours: {', '.join(s[-6:] for s in waiting)}")
    t0, failed = time.time(), []
    for n, o in enumerate(ready, 1):
        W = spot / o
        if (W / "rules.ok").exists() and not a.redo:
            continue
        try:
            W.mkdir(exist_ok=True)
            if not (W / "prepared.ok").exists():
                run([PY, SKILL / "prepare.py", W, "--owner", owners / o, "--mosaic", owners, *REFS])
                tri = run([PY, SKILL / "triage.py", W, "--limit", 0])
                spl = run([PY, SKILL / "auto_split.py", W])
                (W / "prepared.ok").write_text(f"{tri}\n{spl}\n")
                log(root, f"{o[-6:]} {tri} | {spl}")
            vrt = a.ortho.resolve() if a.ortho else ortho_vrt(W, dl)
            res = run([PY, SKILL / "rule_policy.py", W, "--ortho", vrt])
            (W / "rules.ok").write_text(res)
            log(root, f"{o[-6:]} ({n}/{len(ready)}) {res.split(': ', 1)[-1]}")
        except Exception as e:
            failed.append(o)
            log(root, f"{o[-6:]} FAILED: {e}")
    log(root, f"spot fixes done in {(time.time() - t0) / 60:.1f} min; {len(failed)} failed; "
              f"next: python city/merge_city.py")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
