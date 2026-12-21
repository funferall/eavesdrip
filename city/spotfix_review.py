"""Review page: original building vs agent spot fix vs no-API rule fix, for a finished city run.

usage: python city/spotfix_review.py [--per 3] [--ortho runs/city/spotfix/ortho2025.vrt]

The record of why the paid agents were dropped (21 Dec 2026). Needs the 18 Dec agent
ledgers (ledger.csv) and rule_ledger.csv from `rule_policy.py --dry-run` in every
runs/city/spotfix/<owner>. Writes runs/city/spotfix_review/index.html and img/*.jpg:
for sampled buildings in each issue x agreement cell, the 2025 photo, the LiDAR roof,
and a 3-D view plus a model-minus-LiDAR error map of the original, the agent's fix and
the rule's fix. Numbers are roof MAE against the LiDAR on 0.5 m cells.
"""

import argparse, csv, html, json, random, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import shapely as sh

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E / ".claude" / "skills" / "building-spotfix" / "scripts"))
from common import base, mesh_top, read_obj  # noqa: E402

SF = E / "runs" / "city" / "spotfix"
OUT = E / "runs" / "city" / "spotfix_review"
GROUPS = {"merged": "Merged buildings (split)", "roof": "Bad roofs (flat tiers)", "missed": "Missed buildings (new)"}
CELLS = [("accept", "accept", "Both accept"), ("accept", "reject", "Agent accepts, rule rejects"),
         ("reject", "accept", "Rule accepts, agent rejects"), ("reject", "reject", "Both reject")]
COST_USD = 10.16  # luna + sol spend on the Cambridge spot fixes


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def group(issue):
    return "roof" if issue in ("bad_roof", "tall_bad_roof") else issue


def load():
    rows = []
    for ws in sorted(SF.glob("USGS*")):
        if not (ws / "rule_ledger.csv").exists() or not (ws / "ledger.csv").exists():
            continue
        led = {r["key"]: r for r in csv.DictReader((ws / "ledger.csv").open(encoding="utf-8"))}
        for r in csv.DictReader((ws / "rule_ledger.csv").open(encoding="utf-8")):
            a = led.get(r["key"])
            if a:
                rows.append(dict(ws=ws, key=r["key"], group=group(r["issue"]), rule=r, agent=a))
    return rows


def meshes(ws, key, fix):
    d = ws / "fixes" / key / fix
    return [read_obj(p) for p in sorted(d.glob("after_*.obj"))] if fix and fix != "none" and d.exists() else None


class Ortho:
    def __init__(self, path):
        from osgeo import gdal

        self.ds = gdal.Open(str(path))
        gt = self.ds.GetGeoTransform()
        self.x0, self.y0, self.px = gt[0], gt[3], gt[1]

    def rgb(self, b, cell=0.15):
        c0, r0 = int((b[0] - self.x0) / self.px), int((self.y0 - b[3]) / self.px)
        w, h = int((b[2] - b[0]) / self.px), int((b[3] - b[1]) / self.px)
        bw, bh = int(w * self.px / cell), int(h * self.px / cell)
        return np.dstack([self.ds.GetRasterBand(i).ReadAsArray(c0, r0, w, h, bw, bh) for i in (1, 2, 3)])


def draw2d(ax, geom, x0, y0, **kw):
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type == "Polygon":
            c = np.asarray(g.exterior.coords)
            ax.plot(c[:, 0] - x0, c[:, 1] - y0, **kw)


def draw3d(ax, ctx, pieces, x0, y0, z0, lims):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib.cm as cm

    for V, F in ctx:
        ax.add_collection3d(Poly3DCollection((V - [x0, y0, z0])[F], facecolor=(0.82, 0.82, 0.82, 0.35),
                                             edgecolor="none"))
    for i, (V, F) in enumerate(pieces or []):
        T = (V - [x0, y0, z0])[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        shade = 0.55 + 0.45 * np.clip(n @ np.array([-0.4, -0.5, 0.77]), 0, 1)
        base_c = np.array(cm.tab10(i % 10)[:3])
        ax.add_collection3d(Poly3DCollection(T, facecolors=np.c_[np.outer(shade, base_c), np.ones(len(T))],
                                             edgecolor=(0, 0, 0, 0.15), linewidths=0.2))
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
    ax.set_box_aspect([lims[0][1] - lims[0][0], lims[1][1] - lims[1][0], max(lims[2][1] - lims[2][0], 1)])
    ax.view_init(elev=32, azim=-62)
    ax.set_axis_off()


def figure(row, ortho, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ws, key = row["ws"], row["key"]
    B = base(ws)
    rp = key.startswith("RP")
    fp = next(r["geom"] for r in B["roofprints"] if "RP" + str(r["id"]) == key) if rp else B["plans"][key]
    xmin, ymin, xmax, ymax = fp.bounds
    pad = max(6.0, 0.15 * max(xmax - xmin, ymax - ymin))
    bd = [np.floor(xmin - pad), np.floor(ymin - pad), np.ceil(xmax + pad), np.ceil(ymax + pad)]
    box = sh.box(*bd)
    near = [b for b, p in B["plans"].items() if p.intersects(box) and b != key]
    ctx = [B["meshes"][b] for b in near]
    orig = None if rp else [B["meshes"][key]]
    agent = meshes(ws, key, row["agent"]["fix"])
    rule = meshes(ws, key, row["rule"]["fix"])
    ref = B["dsm"] if rp else B["top"]
    r0, r1, c0, c1 = ref.window(bd)
    X, Y = ref.centres(r0, r1, c0, c1)
    lid = ref.a[r0:r1, c0:c1].astype(float)
    ctx_top = np.full(X.shape, np.nan)
    for V, F in ctx:
        ctx_top = np.fmax(ctx_top, mesh_top(V, F, X, Y))

    def err(pieces):
        t = ctx_top.copy()
        for V, F in pieces or []:
            t = np.fmax(t, mesh_top(V, F, X, Y))
        return t - lid

    allz = [V[:, 2] for V, _ in ctx + (orig or []) + (agent or []) + (rule or [])]
    z0 = float(np.nanmedian(B["dem"].a[B["dem"].window(fp.bounds)[0]:B["dem"].window(fp.bounds)[1],
                                       B["dem"].window(fp.bounds)[2]:B["dem"].window(fp.bounds)[3]]))
    ztop = max([float(np.max(z)) for z in allz] + [z0 + 5]) - z0
    lims = [(0, bd[2] - bd[0]), (0, bd[3] - bd[1]), (0, ztop * 1.05)]
    ext = [0, bd[2] - bd[0], 0, bd[3] - bd[1]]
    gext = [X[0, 0] - 0.25 - bd[0], X[0, -1] + 0.25 - bd[0], Y[-1, 0] - 0.25 - bd[1], Y[0, 0] + 0.25 - bd[1]]

    fig = plt.figure(figsize=(17, 8.2))
    ra, aa = row["rule"], row["agent"]
    inside = sh.contains_xy(fp, X, Y)

    def mae(pieces):
        if pieces is None:
            return None
        e = np.abs(err(pieces))[inside]
        e = e[np.isfinite(e)]
        return float(e.mean()) if e.size else None

    cols = [("Original (eavesdrip)", orig, None, ""),
            (f"Agent spot fix: {aa['decision'].upper()}", agent, aa["decision"], ""),
            (f"Rule fix (no API): {ra['decision'].upper()}", rule, ra["decision"], "")]
    # No fix built (a false-alarm reject): the delivered model keeps the original.
    cols = [(t, p, d, "") if p is not None or i == 0 else (t, orig, d, "no fix built; keeps original")
            for i, (t, p, d, _) in enumerate(cols)]
    ax = fig.add_subplot(2, 4, 1)
    ax.imshow(ortho.rgb(bd), extent=ext, origin="upper")
    draw2d(ax, fp, bd[0], bd[1], color="magenta" if rp else "red", lw=1.4)
    ax.set_title("MassGIS 2025 photo (15 cm)\n" + ("magenta = missed roofprint" if rp else "red = building plan"), fontsize=9)
    ax.set_axis_off()
    ax = fig.add_subplot(2, 4, 5)
    v = lid[np.isfinite(lid)]
    ax.imshow(lid, extent=gext, origin="upper", cmap="viridis",
              vmin=np.quantile(v, 0.02) if v.size else 0, vmax=np.quantile(v, 0.995) if v.size else 1)
    draw2d(ax, fp, bd[0], bd[1], color="white", lw=1.0)
    ax.set_title("LiDAR 2022 surface " + ("(DSM)" if rp else "(roof returns)"), fontsize=9)
    ax.set_axis_off()
    for i, (title, pieces, dec, note) in enumerate(cols):
        ax = fig.add_subplot(2, 4, 2 + i, projection="3d")
        draw3d(ax, ctx, pieces, bd[0], bd[1], z0, lims)
        sub = note or ("no building" if pieces is None else "")
        color = {"accept": "#1a7f37", "reject": "#b42318"}.get(dec, "#222")
        ax.set_title(title + (f"\n{sub}" if sub else ""), fontsize=10, color=color)
        ax = fig.add_subplot(2, 4, 6 + i)
        e = err(pieces)
        m = mae(pieces)
        ax.imshow(e, extent=gext, origin="upper", cmap="RdBu_r", vmin=-3, vmax=3)
        draw2d(ax, fp, bd[0], bd[1], color="black", lw=0.8)
        ax.set_title("model minus LiDAR (blue low, red high)\n" + (f"roof MAE {m:.2f} m in outline" if m is not None
                     else "no roof here"), fontsize=9)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=80, pil_kwargs=dict(quality=82))
    plt.close(fig)


def summary(rows):
    T = defaultdict(Counter)
    for r in rows:
        T[r["group"]][(r["agent"]["decision"], r["rule"]["decision"])] += 1
    out = []
    for g, title in GROUPS.items():
        c = T[g]
        n = sum(c.values())
        if not n:
            continue
        acc_a = sum(v for (a, _), v in c.items() if a == "accept")
        acc_r = sum(v for (_, b), v in c.items() if b == "accept")
        both = [r for r in rows if r["group"] == g and r["agent"]["decision"] == r["rule"]["decision"] == "accept"]
        med = lambda xs: statistics.median(xs) if xs else None
        mb = med([num(r["agent"]["mae_before_m"]) for r in both if num(r["agent"]["mae_before_m"]) is not None])
        ma = med([num(r["agent"]["mae_after_m"]) for r in both if num(r["agent"]["mae_after_m"]) is not None])
        mr = med([num(r["rule"]["mae_after_m"]) for r in both if num(r["rule"]["mae_after_m"]) is not None])
        out.append(dict(group=g, title=title, n=n, agree=(c[("accept", "accept")] + c[("reject", "reject")]) / n,
                        cells={k[2]: c[(k[0], k[1])] for k in CELLS}, acc_agent=acc_a, acc_rule=acc_r,
                        mae_before=mb, mae_agent=ma, mae_rule=mr))
    return out


def page(rows, stats, examples, auto_splits):
    f = lambda x, d=2: "–" if x is None else f"{x:.{d}f}"
    total = len(rows)
    agree = sum(r["agent"]["decision"] == r["rule"]["decision"] for r in rows) / total
    css = """body{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f6f7f8;color:#1d2a30}
main{max-width:1240px;margin:auto;padding:28px 22px 80px}h1{font-size:28px;margin:0 0 6px}
h2{font-size:21px;margin:42px 0 8px;border-bottom:2px solid #d7dde0;padding-bottom:4px}h3{font-size:17px;margin:26px 0 6px}
.lead{font-size:17px;color:#33454d;max-width:900px}table{border-collapse:collapse;background:white;margin:10px 0;font-size:14px}
td,th{border:1px solid #d7dde0;padding:6px 10px;text-align:right}th{background:#eef2f4}td:first-child,th:first-child{text-align:left}
.card{background:white;border:1px solid #d7dde0;border-radius:8px;margin:16px 0;padding:12px 14px}
.card img{width:100%;border-radius:4px}.why{display:grid;grid-template-columns:1fr 1fr;gap:14px;font-size:13.5px;margin-top:8px}
.why b{display:block;font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:#5b6b72}
.acc{color:#1a7f37;font-weight:600}.rej{color:#b42318;font-weight:600}.box{background:#fff8e6;border:1px solid #f1d58a;border-radius:8px;padding:12px 16px;max-width:950px}
nav a{margin-right:14px}.k{font-family:ui-monospace,monospace;font-size:12px;color:#5b6b72}"""
    h = [f"<!doctype html><html lang=en><meta charset=utf-8><title>Spot fixes: agent vs no-API rules</title><style>{css}</style><main>"]
    h.append("<h1>Are the paid spot-fix agents worth it?</h1>")
    h.append(f"<p class=lead>Cambridge run: {total} flagged buildings were reviewed by the Luna agent (with a Sol audit) at a cost of "
             f"${COST_USD:.2f}. The same {total} were then decided again by fixed rules that use only free data "
             f"(LiDAR, MassGIS roofprints and parcels, and the near-infrared band of the 2025 orthos), running the same rebuild "
             f"scripts. The rules took under 2 minutes for the whole city. They agree with the agent on <b>{agree:.0%}</b> of buildings. "
             f"A further {auto_splits} merged rows were already split by rule before any agent, in both setups.</p>")
    h.append("<table><tr><th>Issue</th><th>Buildings</th><th>Agreement</th><th>Both accept</th><th>Agent only</th><th>Rule only</th>"
             "<th>Both reject</th><th>Median roof MAE before</th><th>after agent</th><th>after rule</th></tr>")
    for s in stats:
        c = s["cells"]
        h.append(f"<tr><td>{s['title']}</td><td>{s['n']}</td><td>{s['agree']:.0%}</td><td>{c['Both accept']}</td>"
                 f"<td>{c['Agent accepts, rule rejects']}</td><td>{c['Rule accepts, agent rejects']}</td><td>{c['Both reject']}</td>"
                 f"<td>{f(s['mae_before'])}</td><td>{f(s['mae_agent'])}</td><td>{f(s['mae_rule'])}</td></tr>")
    h.append("</table><p class=k>MAE medians are over buildings both accepted (missed buildings have no 'before'). "
             "Agent decisions are final after the Sol audit; they are a second opinion, not ground truth.</p>")
    city = E / "runs" / "city" / "paint" / "index.json"
    nb = sum(o["buildings"] for o in json.loads(city.read_text())) if city.exists() else None
    dis = sum(r["agent"]["decision"] != r["rule"]["decision"] for r in rows)
    by = {s["group"]: s for s in stats}
    pct = lambda n: f"{n / nb:.1%}" if nb else "–"
    h.append("<h2>Verdict</h2><div class=box>")
    if nb:
        h.append(f"<p>The whole run has <b>{nb:,}</b> buildings. The agent reviewed {total} of them ({pct(total)}); "
                 f"rules and agent end up different on <b>{dis}</b> ({pct(dis)} of the city). Everything else "
                 f"in the model is identical either way.</p>")
    h.append("<ul>")
    if "merged" in by:
        m = by["merged"]
        h.append(f"<li><b>Merged buildings: use the rule.</b> {m['agree']:.0%} agreement. The agent never accepted a split the rule "
                 f"refused; where it refused one the rule kept, its reasons are mostly a few-centimetre MAE rise or a "
                 f"'one building' call that the photo has to settle. Check a few cards below.</li>")
    if "roof" in by:
        r = by["roof"]
        h.append(f"<li><b>Bad roofs: use the rule.</b> {r['agree']:.0%} agreement, and when both rebuild a roof the result is the "
                 f"same (median MAE {f(r['mae_agent'])} m agent vs {f(r['mae_rule'])} m rule, from {f(r['mae_before'])} m). "
                 f"The rule is stricter (it also needs the 90th-percentile error not to get worse).</li>")
    if "missed" in by:
        x = by["missed"]
        h.append(f"<li><b>Missed buildings: this is where the agent's eyes help, and where it is least reliable.</b> "
                 f"{x['agree']:.0%} agreement. The rule's extra accepts are mostly parking lots and paved areas the agent "
                 f"recognised in the photo; the agent's extra accepts are mostly real buildings with patchy LiDAR. On this "
                 f"category the Sol audit also overturned many of Luna's own accepts. Without an agent: add only what the "
                 f"rule accepts, and export the rest as a short QA layer for a person to check in GIS.</li>")
    h.append("</ul><p>Bottom line: for a statewide run the agent is not needed. Run triage, the existing automatic splits and "
             "<code>rule_policy.py</code> (free, about 0.15 s a building); send only the rule's rejected missed-building "
             "candidates to human QA if they matter.</p></div>")
    h.append("<div class=box><b>How to read the examples.</b> Each card shows the 2025 photo and LiDAR, then three columns: the original "
             "eavesdrip building, the agent's spot fix and the rule's fix. Top row: 3-D view (grey = neighbours, colours = pieces). "
             "Bottom row: model minus LiDAR roof height; white is right, blue too low, red too high. A REJECTED fix is shown so you can "
             "judge it, but the delivered model keeps the original. Disagreement cards are where the agent's judgement either earned "
             "its cost or did not.</div>")
    h.append("<nav><p>" + " ".join(f"<a href='#{g}'>{t}</a>" for g, t in GROUPS.items()) + "</p></nav>")
    for g, title in GROUPS.items():
        h.append(f"<h2 id={g}>{title}</h2>")
        for a_dec, r_dec, label in CELLS:
            ex = examples.get((g, a_dec, r_dec), [])
            n = sum(1 for r in rows if r["group"] == g and r["agent"]["decision"] == a_dec and r["rule"]["decision"] == r_dec)
            if not n:
                continue
            h.append(f"<h3>{label} <span class=k>({n} buildings; {len(ex)} shown)</span></h3>")
            for r, img in ex:
                a, ru = r["agent"], r["rule"]
                cls = lambda d: "acc" if d == "accept" else "rej"
                h.append(f"<div class=card><img loading=lazy src='img/{img}' alt='{html.escape(r['key'])}'>"
                         f"<div class=why><div><b>Agent ({html.escape(a.get('by', ''))}, fix '{html.escape(a['fix'])}')</b>"
                         f"<span class={cls(a['decision'])}>{a['decision']}</span>: {html.escape(a['reason'])}"
                         f"<br><i>Saw:</i> {html.escape(a['evidence'][:400])}</div>"
                         f"<div><b>Rule (fix '{html.escape(ru['fix'] or '-')}')</b><span class={cls(ru['decision'])}>{ru['decision']}</span>: "
                         f"{html.escape(ru['reason'])}<br><span class=k>vegetation {ru.get('veg_frac') or '–'} · LiDAR >2.5 m "
                         f"{ru.get('tall_frac') or '–'} · MAE {ru.get('mae_before_m') or '–'} → {ru.get('mae_after_m') or '–'} m · "
                         f"{html.escape(r['ws'].name[-11:])} {html.escape(r['key'])}</span></div></div></div>")
    h.append("</main></html>")
    return "\n".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=3, help="examples per issue x agreement cell")
    ap.add_argument("--ortho", type=Path, default=SF / "ortho2025.vrt")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rows = load()
    auto = 0
    for ws in SF.glob("USGS*"):
        if (ws / "ledger.csv").exists():
            auto += sum(r["by"] == "rule" for r in csv.DictReader((ws / "ledger.csv").open(encoding="utf-8")))
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    ortho = Ortho(a.ortho)
    rnd = random.Random(a.seed)
    examples = {}
    for g in GROUPS:
        for a_dec, r_dec, _ in CELLS:
            pool = [r for r in rows if r["group"] == g and r["agent"]["decision"] == a_dec and r["rule"]["decision"] == r_dec]
            rnd.shuffle(pool)
            got = []
            for r in pool:
                if len(got) >= a.per:
                    break
                name = f"{g}_{a_dec[0]}{r_dec[0]}_{r['ws'].name[-11:]}_{r['key'][:20]}.jpg"
                try:
                    figure(r, ortho, OUT / "img" / name)
                    got.append((r, name))
                except Exception as e:
                    print("skip", r["key"], type(e).__name__, e)
            examples[(g, a_dec, r_dec)] = got
            print(g, a_dec, r_dec, len(got))
    stats = summary(rows)
    (OUT / "index.html").write_text(page(rows, stats, examples, auto), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(stats, indent=1, default=str))
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
