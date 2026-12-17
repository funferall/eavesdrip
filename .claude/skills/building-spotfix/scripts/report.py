"""Collect accepted fixes into WORKSPACE/out/: fixed meshes, outlines and a report.

usage: python report.py WORKSPACE [--title "..."]

Writes out/fixed/KEY/*.obj (absolute EPSG coordinates), out/fixed_outlines.geojson,
out/summary.json and REPORT.md (decisions, metrics, links to looks and renders).
"""

import argparse, csv, json, shutil
from pathlib import Path

import shapely as sh

from common import base, cfg, ws_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("--title", default="Building spot fixes")
    a = ap.parse_args()
    ws = ws_path(a.ws)
    C, B = cfg(ws), base(ws)
    led = ws / "ledger.csv"
    rows = list(csv.DictReader(led.open())) if led.exists() else []
    out = ws / "out"
    if out.exists():
        shutil.rmtree(out)
    (out / "fixed").mkdir(parents=True)
    feats, acc = [], []
    for r in rows:
        if r["decision"] != "accept":
            continue
        src = ws / "fixes" / r["key"] / r["fix"]
        dst = out / "fixed" / r["key"]
        dst.mkdir()
        for p in src.glob("after_*.obj"):
            shutil.copy(p, dst / p.name)
        for g in json.loads((src / "regions.json").read_text()):
            if "tier " in g.get("label", ""):
                continue
            feats.append(dict(type="Feature", geometry=sh.geometry.mapping(sh.from_wkt(g["wkt"])),
                              properties=dict(key=r["key"], fix=r["fix"], label=g.get("label", ""))))
        acc.append(r)
    (out / "fixed_outlines.geojson").write_text(json.dumps(
        dict(type="FeatureCollection", crs=dict(type="name", properties=dict(name=f"urn:ogc:def:crs:EPSG::{C['epsg']}")),
             features=feats)))
    (out / "summary.json").write_text(json.dumps(dict(accepted=len(acc), rejected=len(rows) - len(acc), decisions=rows), indent=2))
    L = [f"# {a.title}", "", f"Source run: `{C['run']}`. Error = model top vs LiDAR class 6 top on 0.5 m cells inside the footprint.", "",
         f"{len(acc)} accepted, {len(rows) - len(acc)} rejected.", "",
         "| Key | Fix | Decision | MAE before → after (m) | p90 before → after (m) | Solids | Reason |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['key']} | {r['fix']} | {r['decision']} | {r['mae_before_m']} → {r['mae_after_m']} | "
                 f"{r['p90_before_m']} → {r['p90_after_m']} | {r['pieces']} | {r['reason']} |")
    L.append("")
    for r in rows:
        L += [f"## {r['key']} ({r['fix']}, {r['decision']})", "", f"Evidence: {r['evidence']}", "", f"Reason: {r['reason']}", ""]
        if r["override"]:
            L += [f"Override: {r['override']}", ""]
        for p in [ws / "renders" / f"{r['key']}__{r['fix']}.png", ws / "looks" / f"{r['key']}__{r['fix']}.png"]:
            if p.exists():
                L += [f"![{p.stem}]({p.relative_to(ws).as_posix()})", ""]
    (ws / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{len(acc)} accepted -> {out}; report {ws / 'REPORT.md'}")


if __name__ == "__main__":
    main()
