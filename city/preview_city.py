"""Standalone 3-D HTML preview of the finished Cambridge owner tiles.

usage: python preview_city.py [--eps 0.25] [--out runs/city/preview.html]
Reads owners/*/distribution/parents.city.json (or final.city.json when present),
simplifies each solid with manifold3d (coplanar merge within --eps metres), and
embeds gzip+base64 geometry in one HTML file (three.js from a CDN).
"""

import argparse, base64, gzip, json, time
from pathlib import Path

import manifold3d as m3
import numpy as np

HERE = Path(__file__).resolve().parent
CITY = HERE.parent / "runs" / "city"


def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 6)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=CITY / "preview.html")
    ap.add_argument("--final", action="store_true", help="use final.city.json (with spot fixes) where present")
    ap.add_argument("--owners", type=Path, default=CITY / "owners", help="folder of owner folders")
    ap.add_argument("--only", nargs="+", help="just these owners (suffix match)")
    ap.add_argument("--title", help="subtitle note, e.g. which policy built it")
    a = ap.parse_args()
    t0 = time.time()
    owners = sorted(o for o in a.owners.iterdir() if (o / "DONE").exists()
                    and (not a.only or any(o.name.endswith(x) for x in a.only)))
    bounds = [json.loads((o / "grids/grid.json").read_text())["bounds"] for o in owners]
    b = np.array(bounds)
    origin = np.array([(b[:, 0].min() + b[:, 2].max()) / 2, (b[:, 1].min() + b[:, 3].max()) / 2, 0.0])
    tiles, attrs = [], []
    for ti, O in enumerate(owners):
        src = O / "final.city.json" if a.final and (O / "final.city.json").exists() else O / "distribution/parents.city.json"
        d = json.loads(src.read_text())
        s, t = np.array(d["transform"]["scale"]), np.array(d["transform"]["translate"])
        V = np.asarray(d["vertices"], float) * s + t
        P, T, starts = [], [], []
        nv = 0
        for k, o in d["CityObjects"].items():
            F = np.array([sf[0] for g in o.get("geometry", []) for sh in g["boundaries"] for sf in sh])
            if F.size == 0:
                continue
            u, inv = np.unique(F, return_inverse=True)
            X = V[u]
            lo = X.min(0)
            m = m3.Manifold(m3.Mesh(vert_properties=(X - lo).astype(np.float32), tri_verts=inv.reshape(F.shape).astype(np.uint32)))
            if m.status() == m3.Error.NoError and not m.is_empty():
                mm = m.simplify(a.eps).to_mesh()
                X, tri = np.asarray(mm.vert_properties)[:, :3] + lo, np.asarray(mm.tri_verts)
            else:
                tri = inv.reshape(F.shape)
            at = o.get("attributes", {})
            base = at.get("BASE_Z_M") or float(X[:, 2].min())
            attrs.append([ti, k, round(float(X[:, 2].max() - base), 1), at.get("ROOF_MAE"), at.get("VOL_M3"),
                          at.get("PLAN_M2"), at.get("SOURCE"), at.get("METHOD"), at.get("GRADE"), at.get("SPOTFIX")])
            starts.append(nv)
            P.append(X - origin)
            T.append(tri + nv)
            nv += len(X)
        P = np.vstack(P).astype(np.float32)
        T = np.vstack(T).astype(np.uint32)
        tiles.append(dict(name=O.name[-11:], pos=pack(P), idx=pack(T), starts=pack(np.array(starts, np.uint32)),
                          first=len(attrs) - len(starts), n=len(starts), tris=int(len(T)),
                          box=[bounds[ti][0] - origin[0], bounds[ti][1] - origin[1], bounds[ti][2] - origin[0], bounds[ti][3] - origin[1]]))
        print(f"{O.name[-11:]}: {len(starts)} buildings, {len(T)} triangles")
    for r in attrs:
        r[3] = None if r[3] is None else round(r[3], 2)
        r[4] = None if r[4] is None else round(r[4])
        r[5] = None if r[5] is None else round(r[5])
    maes = np.array([r[3] for r in attrs if r[3] is not None])
    meta = dict(tiles=len(tiles), buildings=len(attrs), triangles=sum(t["tris"] for t in tiles),
                median_mae=round(float(np.median(maes)), 2) if len(maes) else None,
                over1=int((maes > 1).sum()), roofer=sum(r[6] == "ROOFER" for r in attrs),
                total_tiles=24, built=time.strftime("%Y-%m-%d %H:%M"), final=a.final, note=a.title)
    data = json.dumps(dict(meta=meta, tiles=tiles, attrs=attrs), separators=(",", ":"))
    html = (HERE / "preview_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    a.out.write_text(html, encoding="utf-8")
    print(f"{meta} -> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
