"""Progress dashboard for the Cambridge city run: runs/city/progress.html.

usage: python progress_city.py
Reads city.log, spotfix.log, owners/*, spotfix/* and the codex session logs; writes one
HTML page (tile map, timeline, per-tile table, spot-fix decisions with review sheets,
snags and wins). Safe to rerun at any time.
"""

import csv, html, json, re, time
from collections import Counter
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import ogr
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
E = HERE.parent  # repository root
CITY = E / "runs" / "city"
PARCELS = E / "massgis/parcels/cambridge/L3_SHP_M049_Cambridge/M049TaxPar_CY26_FY27.shp"
PRICES = {"gpt-6-luna": (0.10, 0.01, 0.50), "gpt-6-sol": (2.0, 0.20, 10.0)}
SINCE = "2026-12-16 08:30"
STOPS = [("2026-12-16", "08:58"), ("2026-12-16", "11:04"), ("2026-12-16", "13:41")]


def rows(p):
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def spend():
    t0 = time.mktime(time.strptime(SINCE, "%Y-%m-%d %H:%M"))
    tot = {}
    for f in (Path.home() / ".codex-luna/sessions").rglob("*.jsonl"):
        if f.stat().st_mtime < t0:
            continue
        model = usage = None
        for line in f.open(encoding="utf-8", errors="ignore"):
            if model is None and '"turn_context"' in line:
                m = re.search(r'"model":"([^"]+)"', line)
                model = m and m.group(1)
            if '"total_token_usage"' in line:
                try:
                    usage = json.loads(line)["payload"]["info"]["total_token_usage"]
                except Exception:
                    pass
        if usage and model in PRICES:
            pi, pc, po = PRICES[model]
            c = usage["cached_input_tokens"]
            d = tot.setdefault(model, dict(sessions=0, tokens=0, usd=0.0))
            d["sessions"] += 1
            d["tokens"] += usage["input_tokens"] + usage["output_tokens"]
            d["usd"] += ((usage["input_tokens"] - c) * pi + c * pc + usage["output_tokens"] * po) / 1e6
    return tot


def main():
    stems = sorted(p.stem for p in (E / "lidar/cambridge_nowalls").glob("*.laz"))
    code = {s: s[-6:] for s in stems}
    xs = sorted({int(c[:3]) for c in code.values()})
    ys = sorted({int(c[3:]) for c in code.values()})
    gi = {s: (xs.index(int(code[s][:3])), ys.index(int(code[s][3:]))) for s in stems}
    # Tile bounds: from finished tiles, 1500 m steps for the rest.
    known = {}
    for s in stems:
        g = CITY / "owners" / s / "grids/grid.json"
        if g.exists():
            known[s] = json.loads(g.read_text())["bounds"]
    s0 = next(iter(known))
    bx0 = known[s0][0] - 1500 * gi[s0][0]
    by0 = known[s0][1] - 1500 * gi[s0][1]
    bounds = {s: known.get(s, [bx0 + 1500 * gi[s][0], by0 + 1500 * gi[s][1], bx0 + 1500 * (gi[s][0] + 1),
                               by0 + 1500 * (gi[s][1] + 1)]) for s in stems}
    # Cambridge outline and share of each tile inside it.
    tr = Transformer.from_crs(26986, 6348, always_xy=True)
    ds = ogr.Open(str(PARCELS))
    geoms = [sh.from_wkb(bytes(f.GetGeometryRef().ExportToIsoWkb())) for f in ds.GetLayer(0) if f.GetGeometryRef()]
    town = sh.make_valid(sh.union_all(geoms)).buffer(25).buffer(-25)
    town = sh.transform(town, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))).simplify(15)
    share = {s: town.intersection(sh.box(*bounds[s])).area / 1500 ** 2 for s in stems}

    # City log events
    events = []
    for line in (CITY / "city.log").read_text().splitlines():
        m = re.match(r"(\d\d:\d\d:\d\d) (\S+) done in ([\d.]+) min", line)
        if m:
            events.append((m.group(1), m.group(2), float(m.group(3))))
    tiles = []
    for s in stems:
        O, W = CITY / "owners" / s, CITY / "spotfix" / s
        t = dict(stem=s, code=code[s], col=gi[s][0], row=gi[s][1], share=share[s], done=(O / "DONE").exists())
        if t["done"]:
            tm = json.loads((O / "timings.json").read_text()) if (O / "timings.json").exists() else {}
            t["minutes"] = round(tm["total"] / 60, 1) if "total" in tm else None
            t["roofer_min"] = round(tm.get("roofer", 0) / 60, 1) if tm else None
            t["reused"] = not tm
            pds = ogr.Open(str(O / "distribution/plans.gpkg"))
            t["buildings"] = pds.GetLayerByName("buildings").GetFeatureCount()
            pds = None
        sc = rows(W / "scores.csv")
        if sc:
            town_rows = [r for r in sc if float(r["in_town"] or 0) >= 0.5]
            maes = np.array([float(r["mae_m"]) for r in sc if r.get("mae_m")])
            t["in_town"] = len(town_rows)
            t["median_mae"] = round(float(np.median(maes)), 2) if len(maes) else None
            t["over1"] = int((maes > 1).sum())
            cq = Counter(r["queue"] for r in rows(W / "candidates.csv"))
            t["agent"], t["auto"], t["none"] = cq.get("agent", 0), cq.get("auto", 0), cq.get("none", 0)
        led = rows(W / "ledger.csv")
        t["decided"] = Counter(f"{r['decision']} by {r['by']}" for r in led)
        b = W / "batches"
        lb = sorted(b.glob("luna_*.keys")) if b.exists() else []
        t["luna_batches"] = f"{sum(k.with_suffix('.done').exists() for k in lb)}/{len(lb)}" if lb else ""
        t["audited"] = (b / "sol.planned").read_text() if (b / "sol.planned").exists() else ""
        t["spotfix_done"] = bool(lb) and all(k.with_suffix(".done").exists() for k in lb) and \
            all(k.with_suffix(".done").exists() for k in b.glob("sol_*.keys")) and (b / "sol.planned").exists()
        tiles.append(t)

    # Decisions with review sheets
    cards = []
    for W in sorted((CITY / "spotfix").glob("*/ledger.csv")):
        W = W.parent
        addr = {r["key"]: r["address"] for r in rows(W / "candidates.csv")}
        hist = rows(W / "ledger_history.csv")
        for r in rows(W / "ledger.csv"):
            if r["by"] == "rule":
                continue
            was = [h for h in hist if h["key"] == r["key"] and h["by"] == "luna"]
            look = W / "looks" / (f"{r['key']}__{r['fix']}.png" if r["fix"] != "none" else f"{r['key']}.png")
            if not look.exists():
                look = W / "looks" / f"{r['key']}.png"
            cards.append(dict(tile=W.name[-6:], key=r["key"], fix=r["fix"], decision=r["decision"], by=r["by"],
                              method=r["method"], before=r["mae_before_m"], after=r["mae_after_m"],
                              reason=r["reason"], evidence=r["evidence"], addr=addr.get(r["key"], ""),
                              was=(was[0]["decision"] + " " + was[0]["fix"]) if was and r["by"] == "sol" else "",
                              img=look.relative_to(CITY).as_posix() if look.exists() else ""))
    all_led = [r for W in (CITY / "spotfix").glob("*/ledger.csv") for r in rows(W)]
    money = spend()
    data = dict(tiles=tiles, events=events, cards=cards, money=money, stops=[s[1] for s in STOPS],
                town=[np.asarray(p.exterior.coords)[:, :2].round(0).tolist()
                      for p in (town.geoms if hasattr(town, "geoms") else [town]) if p.area > 20000],
                bounds={s: bounds[s] for s in stems},
                totals=dict(done=sum(t["done"] for t in tiles), total=len(tiles),
                            buildings=sum(t.get("buildings", 0) for t in tiles),
                            in_town=sum(t.get("in_town", 0) for t in tiles),
                            rule=sum(r["by"] == "rule" for r in all_led),
                            luna_accept=sum(r["by"] == "luna" and r["decision"] == "accept" for r in all_led),
                            luna_reject=sum(r["by"] == "luna" and r["decision"] == "reject" for r in all_led),
                            sol=sum(r["by"] == "sol" for r in all_led),
                            audited=sum(int(t["audited"] or 0) for t in tiles),
                            usd=round(sum(v["usd"] for v in money.values()), 2)),
                built=time.strftime("%Y-%m-%d %H:%M"))
    page = (HERE / "progress_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", json.dumps(data))
    (CITY / "progress.html").write_text(page, encoding="utf-8")
    print(json.dumps(data["totals"]), "->", CITY / "progress.html")


if __name__ == "__main__":
    main()
