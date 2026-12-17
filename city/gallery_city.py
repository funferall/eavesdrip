"""City-wide spot-fix results: statistics, an overview map and a 3-D before/after gallery.

usage: python gallery_city.py [--per-method 6] [--no-render]
Writes runs/city/final/{stats.json, overview.png, gallery.html, img/}.
Renders (Blender, ~1 min each) a sample per fix method: the biggest improvements, a
random pick, and every decision the sol audit overturned.
"""

import argparse, csv, html, json, random, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]  # repository root
CITY = E / "runs" / "city"
SKILL = E / ".claude/skills/building-spotfix/scripts"
OUT = CITY / "final"


def rows_of(p):
    return list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-method", type=int, default=6)
    ap.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    led, cands, audited, scores = [], [], set(), []
    for W in sorted((CITY / "spotfix").iterdir()):
        if not (W / "candidates.csv").exists():
            continue
        tile = W.name[-11:]
        addr = {}
        for r in rows_of(W / "candidates.csv"):
            r["tile"] = tile
            cands.append(r)
            addr[r["key"]] = r["address"]
        for r in rows_of(W / "scores.csv"):
            if float(r["in_town"] or 0) >= 0.5:
                scores.append(r)
        for r in rows_of(W / "ledger.csv"):
            r.update(tile=tile, ws=str(W), address=addr.get(r["key"], ""))
            led.append(r)
        for k in (W / "batches").glob("sol_*.keys") if (W / "batches").exists() else []:
            audited |= {(tile, x) for x in k.read_text().split()}
        for r in rows_of(W / "ledger_history.csv"):
            if r.get("by") == "sol":
                for x in led:
                    if x["tile"] == tile and x["key"] == r["key"]:
                        x["overturned"] = r.get("replaced", "")
    # Luna's own first decision per audited key, from history.
    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return np.nan

    acc = [r for r in led if r["decision"] == "accept"]
    by_method = Counter((r["method"], r["by"]) for r in acc)
    mae_b = np.array([f(r["mae_before_m"]) for r in acc if r["method"] != "split"])
    mae_a = np.array([f(r["mae_after_m"]) for r in acc if r["method"] != "split"])
    cost = {}
    log = CITY / "spotfix.log"
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if " spend $" in line or "ALL SPOT FIXES DONE" in line:
                cost["last_log_line"] = line
    stats = dict(
        buildings_scored=len(scores),
        median_roof_mae_m=round(float(np.nanmedian([f(r["mae_m"]) for r in scores])), 3) if scores else None,
        over_1m=int(sum(f(r["mae_m"]) > 1 for r in scores)),
        candidates=Counter(r["queue"] for r in cands),
        candidate_issues=Counter(i for r in cands for i in r["issues"].split("|")),
        decisions=Counter(f"{r['decision']} by {r['by']}" for r in led),
        accepted_by_method=Counter(f"{m} by {b}" for (m, b) in by_method.elements()),
        audited=len(audited),
        overturned_by_sol=sum(1 for r in led if r.get("by") == "sol"),
        mean_mae_before_after_rebuilt=[round(float(np.nanmean(mae_b)), 3), round(float(np.nanmean(mae_a)), 3)] if len(mae_b) else None,
        cost=cost,
    )
    stats = json.loads(json.dumps(stats, default=lambda o: {str(k): v for k, v in o.items()} if isinstance(o, dict) else str(o)))
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))

    # Overview map: every building coloured by status.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from osgeo import ogr
        ds = ogr.Open(str(OUT / "cambridge_buildings.gpkg"))
        if ds is not None:
            col = {"": "#c9ccd1", "auto_split": "#6aa6d8", "split": "#2f6fb0", "tiers": "#d9822b", "flat": "#d9822b",
                   "extrude": "#2e8b57"}
            fig, ax = plt.subplots(figsize=(14, 14), dpi=110)
            groups = {}
            for ft in ds.GetLayer(0):
                fix = ft.GetField("FIX") or ""
                fix = "split" if fix.startswith("split") else ("tiers" if fix.startswith(("tiers", "flat")) else
                                                             ("extrude" if fix.startswith("extrude") else fix))
                g = ft.GetGeometryRef()
                for i in range(g.GetGeometryCount()):
                    ring = g.GetGeometryRef(i).GetGeometryRef(0)
                    pts = np.array(ring.GetPoints())[:, :2]
                    groups.setdefault(fix if fix in col else "", []).append(pts)
            from matplotlib.collections import PolyCollection
            for k in ["", "auto_split", "split", "tiers", "extrude"]:
                if k in groups:
                    ax.add_collection(PolyCollection(groups[k], facecolor=col[k], edgecolor="none",
                                                     label={"": "unchanged", "auto_split": "split by rule",
                                                            "split": "split by luna", "tiers": "rebuilt (tiers/flat)",
                                                            "extrude": "added (missed building)"}[k] + f" ({len(groups[k])})"))
            ax.autoscale()
            ax.set_aspect("equal")
            ax.axis("off")
            ax.legend(loc="lower left", frameon=False, fontsize=12)
            ax.set_title("Cambridge: eavesdrip + spot fixes", fontsize=16, loc="left")
            fig.savefig(OUT / "overview.png", bbox_inches="tight")
            plt.close(fig)
    except Exception as e:  # map is optional
        print("overview map failed:", e)

    # Gallery sample.
    rnd = random.Random(7)
    pick = []
    for meth in ("tiers", "flat", "extrude", "split", "auto_split"):
        rs = [r for r in acc if (r["fix"] if meth == "auto_split" else r["method"]) == meth
              and (meth == "auto_split" or r["fix"] != "auto_split")]
        rs.sort(key=lambda r: -(f(r["mae_before_m"]) - f(r["mae_after_m"]) if meth != "split" else int(r["pieces"] or 0)))
        top = rs[: a.per_method // 2]
        rest = [r for r in rs if r not in top]
        pick += top + rnd.sample(rest, min(len(rest), a.per_method - len(top)))
    pick += [r for r in led if r.get("by") == "sol" and r not in pick]
    rejects = [r for r in led if r["decision"] == "reject" and r["by"] == "luna"]
    cards = []
    for r in pick:
        W = Path(r["ws"])
        name = f"{r['tile']}_{r['key']}__{r['fix']}.png"
        src = W / "renders" / f"{r['key']}__{r['fix']}.png"
        if r["fix"] != "none" and not src.exists() and not a.no_render:
            subprocess.run([sys.executable, SKILL / "render.py", W, r["key"], r["fix"]], capture_output=True)
        if src.exists():
            shutil.copy(src, OUT / "img" / name)
        look = W / "looks" / (f"{r['key']}__{r['fix']}.png" if r["fix"] != "none" else f"{r['key']}.png")
        lname = "look_" + name
        if look.exists():
            shutil.copy(look, OUT / "img" / lname)
        verdict = ("<b>Overturned by sol</b> (was: " + html.escape(r.get("overturned", "")) + ")") if r.get("by") == "sol" else \
                  ("Audited by sol: upheld" if (r["tile"], r["key"]) in audited else
                   ("Rule-based, no image check" if r["by"] == "rule" else "Not audited"))
        pic = f'<a href="img/{name}"><img src="img/{name}"></a>' if (OUT / "img" / name).exists() else '<p class="wait">no render</p>'
        lk = f' &middot; <a href="img/{lname}">review sheet</a>' if (OUT / "img" / lname).exists() else ""
        cls = "bad" if r.get("by") == "sol" else ("ok" if (r["tile"], r["key"]) in audited else "")
        cards.append(f'''<section class="{cls}"><h2>{html.escape(r['address'][:80] or r['key'])} <small>{r['tile']} &middot; {r['key']} &middot; {r['fix']} &middot; {r['decision']} by {r['by']} &middot; roof MAE {r['mae_before_m'] or '–'} → {r['mae_after_m'] or '–'} m</small></h2>
{pic}<p><b>Evidence:</b> {html.escape(r['evidence'])}<br><b>Reason:</b> {html.escape(r['reason'])}</p><p class="note">{verdict}{lk}</p></section>''')
    rj = "".join(f"<tr><td>{r['tile']}</td><td>{html.escape(r['address'][:50])}</td><td>{r['key']}</td><td>{html.escape(r['reason'][:140])}</td></tr>"
                 for r in rejects[:400])
    s = stats
    (OUT / "gallery.html").write_text(f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>Cambridge spot fixes</title>
<style>body{{font:15px/1.45 system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#222;background:#f6f7f9}}
section{{background:#fff;border-radius:8px;padding:14px 18px;margin:18px 0;border-left:6px solid #aab}}
section.ok{{border-color:#2e8b57}}section.bad{{border-color:#c0392b}}img{{width:100%;border-radius:4px}}
h2{{font-size:18px;margin:4px 0 10px}}small{{font-weight:normal;color:#555;font-size:13px}}.note{{background:#f1f3f6;padding:8px 10px;border-radius:4px}}
table{{border-collapse:collapse;font-size:13px;background:#fff}}td{{border-bottom:1px solid #e3e5e8;padding:3px 8px;vertical-align:top}}pre{{background:#fff;padding:10px}}</style></head><body>
<h1>Cambridge, MA: eavesdrip + spot fixes</h1>
<p>Orange = eavesdrip before; blue or pastel = after (each split piece gets its own colour); white = neighbours.
Green edge = sol audited and upheld; red edge = sol overturned luna; grey = not audited.</p>
<p><a href="overview.png"><img src="overview.png" style="max-width:900px"></a></p>
<pre>{html.escape(json.dumps(s, indent=1))}</pre>
<h2>Sample of fixes</h2>{''.join(cards)}
<h2>Luna's rejections (first 400)</h2><table>{rj}</table></body></html>''', encoding="utf-8")
    print(OUT / "gallery.html")


if __name__ == "__main__":
    main()
