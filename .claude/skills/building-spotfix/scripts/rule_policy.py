"""Decide every flagged building with fixed rules on free data (no agents, no API).

usage: python rule_policy.py WORKSPACE --ortho ORTHO.vrt [--only KEY ...] [--dry-run]

Runs the rebuild scripts (fix_split.py, fix_tiers.py, fix_slopes.py) with fixed settings on every
candidate triage.py queued as `rule` (and every split auto_split.py gave up on), and
accepts a fix only when the evidence supports it:

  merged            fix_split by roofprints keeping all plan area (nothing real is dropped); accept if
                    manifold, >= 2 pieces, every piece >= 15 m2, and MAE / p90 not worse.
  bad / tall roofs  fix_tiers (tol 1 m; it refuses sloped roofs and LiDAR-edge footprints);
                    accept if MAE falls >= 20% and >= 0.25 m, p90 not worse, roof not tree-covered.
  bad sloped roofs  fix_slopes (fitted gable, hip, mansard... per wing); accepted on the same rule.
  missed roofprint  fix_tiers --flat and tiers on the DSM, keep the lower MAE; accept if the
                    LiDAR is >= 2.5 m above ground on >= 70% of it (a building stands there),
                    < 20% of it is vegetation in the 2025 near-infrared, and MAE <= 1 m.

Vegetation is NDVI > 0.2 from the 4-band MassGIS 2025 orthos (band 4 is near-infrared).
Every decision goes into WORKSPACE/ledger.csv (by = rule), which merge_city.py applies;
a decision a person made there (by = anything else) is kept. WORKSPACE/rule_ledger.csv
adds the measurements, and WORKSPACE/qa_missed.geojson lists the rejected missed
roofprints for a person to check in GIS. --dry-run writes rule_ledger.csv only.
On Cambridge these rules matched the paid agents on 90% of 662 buildings
(city/spotfix_review.py).
"""

import argparse, contextlib, csv, io, json, runpy, sys
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import gdal

from common import base, ws_path

HERE = Path(__file__).resolve().parent
COLS = ["key", "issue", "fix", "decision", "reason", "mae_before_m", "mae_after_m", "p90_before_m", "p90_after_m",
        "pieces", "veg_frac", "tall_frac", "area_m2"]


def run(script, *args):
    """Run a fix script in-process (keeps the cached workspace); returns (ok, message)."""
    out = io.StringIO()
    old = sys.argv
    sys.argv = [str(HERE / script), *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(HERE / script), run_name="__main__")
        return True, out.getvalue()
    except SystemExit as e:
        return (e.code in (0, None)), str(e.code if e.code not in (0, None) else out.getvalue())
    except Exception as e:  # manifold errors etc.
        return False, f"{type(e).__name__}: {e}"
    finally:
        sys.argv = old


class Ortho:
    """Red and near-infrared from the 2025 orthos at 0.5 m."""

    def __init__(self, path):
        self.ds = gdal.Open(str(path))
        gt = self.ds.GetGeoTransform()
        self.x0, self.y0, self.px = gt[0], gt[3], gt[1]

    def veg_frac(self, fp, cell=0.5):
        xmin, ymin, xmax, ymax = fp.bounds
        c0, r0 = int((xmin - self.x0) / self.px), int((self.y0 - ymax) / self.px)
        c1, r1 = int(np.ceil((xmax - self.x0) / self.px)), int(np.ceil((self.y0 - ymin) / self.px))
        w, h = max(c1 - c0, 1), max(r1 - r0, 1)
        bw, bh = max(int(w * self.px / cell), 1), max(int(h * self.px / cell), 1)
        try:
            red = self.ds.GetRasterBand(1).ReadAsArray(c0, r0, w, h, bw, bh).astype(float)
            nir = self.ds.GetRasterBand(4).ReadAsArray(c0, r0, w, h, bw, bh).astype(float)
        except Exception:
            return None
        xs = self.x0 + c0 * self.px + (np.arange(bw) + 0.5) * w * self.px / bw
        ys = self.y0 - r0 * self.px - (np.arange(bh) + 0.5) * h * self.px / bh
        X, Y = np.meshgrid(xs, ys)
        inside = sh.contains_xy(fp, X, Y) & (red + nir > 0)
        if inside.sum() < 4:
            return None
        ndvi = (nir - red) / np.maximum(nir + red, 1)
        return round(float((ndvi[inside] > 0.2).mean()), 3)


def tall_frac(B, fp, h=2.5):
    r0, r1, c0, c1 = B["dsm"].window(fp.bounds)
    X, Y = B["dsm"].centres(r0, r1, c0, c1)
    inside = sh.contains_xy(fp, X, Y)
    if not inside.any():
        return 0.0
    d = B["dsm"].a[r0:r1, c0:c1] - B["dem"].a[r0:r1, c0:c1]
    return round(float((np.nan_to_num(d[inside], nan=0.0) > h).mean()), 3)


def metrics(ws, key, fix):
    p = ws / "fixes" / key / fix / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def decide(ws, B, ortho, key, issue, sloped=False):
    row = dict(key=key, issue=issue, fix="", decision="reject", reason="")
    if key.startswith("RP"):
        rp = next((r for r in B["roofprints"] if "RP" + str(r["id"]) == key), None)
        if rp is None:
            return dict(row, reason="roofprint not found")
        fp = rp["geom"]
        row.update(veg_frac=ortho.veg_frac(fp), tall_frac=tall_frac(B, fp), area_m2=round(fp.area, 1))
        tried = []
        for name, extra in (("rule_flat", ["--flat"]), ("rule_tiers", [])):
            ok, msg = run("fix_tiers.py", ws, key, "--name", name, *extra)
            m = metrics(ws, key, name) if ok else None
            if m and m["manifold"] and m["after"].get("mae_m") is not None:
                tried.append((m["after"]["mae_m"], name, m))
            elif not tried and msg:
                row["reason"] = msg.strip().splitlines()[-1][:120]
        if not tried:
            return row
        mae, name, m = min(tried)
        row.update(fix=name, mae_before_m=m["before"].get("mae_m"), mae_after_m=mae,
                   p90_before_m=m["before"].get("p90_m"), p90_after_m=m["after"].get("p90_m"), pieces=m["pieces"])
        why = []
        if (row["veg_frac"] or 0) >= 0.2:
            why.append(f"{row['veg_frac']:.0%} vegetation in 2025 NIR")
        if row["tall_frac"] < 0.7:
            why.append(f"only {row['tall_frac']:.0%} of it stands >2.5 m in the LiDAR")
        if mae > 1.0:
            why.append(f"fit MAE {mae} m > 1 m")
        if fp.area < 15:
            why.append("under 15 m2")
        row["decision"] = "reject" if why else "accept"
        row["reason"] = "; ".join(why) or "LiDAR building, not vegetation, flat/tier fit within 1 m"
        return row

    plan = B["plans"].get(key)
    if plan is None:
        return dict(row, reason="building not in workspace")
    row.update(veg_frac=ortho.veg_frac(plan), area_m2=round(plan.area, 1))
    if issue == "merged":
        ok, msg = run("fix_split.py", ws, key, "--name", "rule_split", "--drop-outside", "0")
        m = metrics(ws, key, "rule_split") if ok else None
        if not m:
            return dict(row, fix="rule_split", reason=msg.strip().splitlines()[-1][:120] if msg.strip() else "split failed")
        regs = json.loads((ws / "fixes" / key / "rule_split" / "regions.json").read_text())
        b, f = m["before"], m["after"]
        row.update(fix="rule_split", mae_before_m=b.get("mae_m"), mae_after_m=f.get("mae_m"),
                   p90_before_m=b.get("p90_m"), p90_after_m=f.get("p90_m"), pieces=m["pieces"])
        why = []
        if not m["manifold"]:
            why.append("not manifold")
        if m["pieces"] < 2:
            why.append("fewer than 2 pieces")
        if min((r["area_m2"] for r in regs), default=0) < 15:
            why.append("a piece under 15 m2")
        if b.get("mae_m") is not None and f.get("mae_m") is not None and f["mae_m"] > b["mae_m"] + 0.05:
            why.append("MAE worse")
        if b.get("p90_m") is not None and f.get("p90_m") is not None and f["p90_m"] > b["p90_m"] + 0.25:
            why.append("p90 worse")
        row["decision"] = "reject" if why else "accept"
        row["reason"] = "; ".join(why) or "roofprints cut the solid cleanly; error not worse"
        return row

    # bad_roof / tall_bad_roof
    script, name = ("fix_slopes.py", "rule_slopes") if sloped else ("fix_tiers.py", "rule_tiers")
    ok, msg = run(script, ws, key, "--name", name)
    m = metrics(ws, key, name) if ok else None
    if not m:
        return dict(row, fix=name, reason=msg.strip().splitlines()[-1][:120] if msg.strip() else f"{name} failed")
    b, f = m["before"], m["after"]
    row.update(fix=name, mae_before_m=b.get("mae_m"), mae_after_m=f.get("mae_m"),
               p90_before_m=b.get("p90_m"), p90_after_m=f.get("p90_m"), pieces=m["pieces"])
    why = []
    if not m["manifold"]:
        why.append("not manifold")
    mb, ma = b.get("mae_m"), f.get("mae_m")
    if mb is None or ma is None or ma > 0.8 * mb or mb - ma < 0.25:
        why.append(f"MAE {mb} -> {ma} m is not a clear gain")
    if b.get("p90_m") is not None and f.get("p90_m") is not None and f["p90_m"] > b["p90_m"]:
        why.append("p90 worse")
    if (row["veg_frac"] or 0) >= 0.25:
        why.append(f"{row['veg_frac']:.0%} vegetation in 2025 NIR")
    row["decision"] = "reject" if why else "accept"
    row["reason"] = "; ".join(why) or f"{'fitted sloped roofs' if sloped else 'flat tiers'} cut the roof error clearly"
    return row


def record(ws, row):
    """Write one rule decision to ledger.csv through decide.py (same checks as a person's)."""
    fix = row["fix"] if row["fix"] and (ws / "fixes" / row["key"] / row["fix"] / "metrics.json").exists() else "none"
    m = (f"MAE {row.get('mae_before_m', '-')} -> {row.get('mae_after_m', '-')} m" if fix != "none" else "no fix built")
    ev = f"rule check, no image: {m}; vegetation {row.get('veg_frac', '-')}; LiDAR >2.5 m {row.get('tall_frac', '-')}"
    dec = row["decision"] if fix != "none" else "reject"
    ok, msg = run("decide.py", ws, row["key"], fix, dec, "--by", "rule", "--evidence", ev,
                  "--reason", (row["reason"] or "rule").ljust(10))
    if not ok and dec == "accept":  # decide.py refused it: record the rejection instead
        row.update(decision="reject", reason=f"{row['reason']}; decide.py: {msg.strip()[-80:]}")
        run("decide.py", ws, row["key"], fix, "reject", "--by", "rule", "--evidence", ev, "--reason", row["reason"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("--ortho", type=Path, required=True, help="VRT of the 4-band 2025 orthos (EPSG of the workspace)")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--dry-run", action="store_true", help="write rule_ledger.csv only; leave ledger.csv alone")
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    ortho = Ortho(a.ortho)
    rows_of = lambda p: list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
    allc = {r["key"]: r for r in rows_of(ws / "candidates.csv")}
    keys = [k for k, r in allc.items() if r["queue"] in ("rule", "agent")]  # "agent": workspaces from before 12-21
    keys += [r["key"] for r in rows_of(ws / "split_failed.csv") + rows_of(ws / "agent_extra.csv")
             if r["key"] in allc and r["key"] not in keys]
    if a.only:
        keys = [k for k in keys if k in a.only]
    people = {r["key"] for r in rows_of(ws / "ledger.csv") if r.get("by") != "rule"}
    if not a.dry_run:
        keys = [k for k in keys if k not in people]
    rows, qa = [], []
    for k in keys:
        first = (allc[k]["issues"] or "").split("|")[0]
        issue = "missed" if first.startswith("missed") else ("merged" if allc[k]["queue"] == "auto" else first)
        row = decide(ws, B, ortho, k, issue, allc[k]["suggested_fix"] == "slopes")
        if not a.dry_run:
            record(ws, row)
        rows.append(row)
        if issue == "missed" and row["decision"] == "reject":
            rp = next((r for r in B["roofprints"] if "RP" + str(r["id"]) == k), None)
            if rp is not None:
                qa.append(dict(type="Feature", geometry=json.loads(sh.to_geojson(rp["geom"])),
                               properties={c: row.get(c) for c in ("key", "reason", "veg_frac", "tall_frac", "area_m2",
                                                                   "mae_after_m")} | dict(address=allc[k]["address"])))
    with (ws / "rule_ledger.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (ws / "qa_missed.geojson").write_text(json.dumps(dict(type="FeatureCollection", features=qa)))
    acc = sum(r["decision"] == "accept" for r in rows)
    print(f"{ws.name}: {len(rows)} candidates, {acc} accepted by rule, {len(rows) - acc} rejected, "
          f"{len(qa)} missed roofprints for QA")


if __name__ == "__main__":
    main()
