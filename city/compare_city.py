"""Side-by-side 3-D comparison of the same owner tile built by different runs.

usage: python city/compare_city.py LABEL=OWNER_DIR LABEL=OWNER_DIR [...] --out runs/flat_trial/compare.html
       [--eps 0.05] [--note "LABEL=what changed" ...]

Each OWNER_DIR holds distribution/{parents.city.json, quality.csv} (run_city.py layout).
Buildings are matched by PARENT_ID, which every run of the same tile shares, so
clicking one in either pane shows it in all runs. Two panes share one camera;
each pane can show any run. Meshes are simplified only by coplanar merging
within --eps metres (default 0.05) so the smoothed V7 meshes keep their look.
"""

import argparse, base64, csv, gzip, json, time
from pathlib import Path

import manifold3d as m3
import numpy as np

HERE = Path(__file__).resolve().parent


def pack(a):
    return base64.b64encode(gzip.compress(np.ascontiguousarray(a).tobytes(), 6)).decode()


def r(v, d):
    return None if v in (None, "") else round(float(v), d)


def load(owner, eps, origin, index, final=False):
    src = owner / ("final.city.json" if final else "distribution/parents.city.json")
    d = json.loads(src.read_text())
    with open(owner / "distribution/quality.csv", encoding="utf-8") as f:
        qa = {row["PARENT_ID"]: row for row in csv.DictReader(f)}
    s, t = np.array(d["transform"]["scale"]), np.array(d["transform"]["translate"])
    V = np.asarray(d["vertices"], float) * s + t
    P, T, starts, attrs = [], [], [], []
    nv = 0
    for k, o in d["CityObjects"].items():
        F = np.array([sf[0] for g in o.get("geometry", []) for shell in g["boundaries"] for sf in shell])
        if F.size == 0:
            continue
        u, inv = np.unique(F, return_inverse=True)
        X = V[u]
        lo = X.min(0)
        tri = inv.reshape(F.shape)
        if eps > 0:
            m = m3.Manifold(m3.Mesh(vert_properties=(X - lo).astype(np.float32), tri_verts=tri.astype(np.uint32)))
            if m.status() == m3.Error.NoError and not m.is_empty():
                mm = m.simplify(eps).to_mesh()
                X, tri = np.asarray(mm.vert_properties)[:, :3] + lo, np.asarray(mm.tri_verts)
        a = o.get("attributes", {})
        # Spot-fix split pieces are keyed PARENT-pN: match them to their parent.
        pid = k if k in qa or "-p" not in k else k.rsplit("-p", 1)[0]
        q = qa.get(pid, {})
        base = a.get("BASE_Z_M") or float(X[:, 2].min())
        v7 = r(q.get("v7_m3"), 1)
        vol = a.get("VOL_M3")
        attrs.append([
            index.setdefault(pid, len(index)),
            round(float(X[:, 2].max() - base), 1),  # height
            r(a.get("ROOF_MAE"), 2),  # roof error
            r(q.get("roof_p90_m"), 2),
            None if vol is None else round(vol),
            r(a.get("PLAN_M2"), 0),
            a.get("SOURCE"),
            a.get("DECISION") or q.get("decision"),
            q.get("fit_rule") or "",
            q.get("tier_state") or "",
            None if not (v7 and vol) else round(100 * (float(q.get("prior_m3") or vol) / v7 - 1), 2),  # volume vs V7, %
            int(len(tri)),
            " · ".join(x for x in (a.get("SPOTFIX"), a.get("SPOTFIX_BY") and "by " + a["SPOTFIX_BY"],
                                   a.get("SPOTFIX_PIECE")) if x),
        ])
        starts.append(nv)
        P.append(X - origin)
        T.append(tri + nv)
        nv += len(X)
    P = np.vstack(P).astype(np.float32)
    T = np.vstack(T).astype(np.uint32)
    return dict(pos=pack(P), idx=pack(T), starts=pack(np.array(starts, np.uint32)), tris=int(len(T))), attrs


def stats(attrs):
    n = len(attrs)
    src = {}
    for a in attrs:
        src[a[6]] = src.get(a[6], 0) + 1
    mae = np.array([a[2] for a in attrs if a[2] is not None])
    dv = np.array([abs(a[10]) for a in attrs if a[10] is not None])
    return dict(buildings=n, sources=src, blobby_pct=round(100 * src.get("V7", 0) / n, 1),
                median_mae=round(float(np.median(mae)), 2), over1=int((mae > 1).sum()),
                vol_median_pct=round(float(np.median(dv)), 2) if len(dv) else None,
                triangles=sum(a[11] for a in attrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="LABEL=OWNER_DIR, oldest first; OWNER_DIR#final reads final.city.json "
                    "(with spot fixes)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--note", action="append", default=[], help="LABEL=one-line description")
    ap.add_argument("--title", default="Cambridge eavesdrip: run comparison")
    a = ap.parse_args()
    t0 = time.time()
    runs = [(lab, Path(p.split("#")[0]), p.endswith("#final")) for lab, p in (x.split("=", 1) for x in a.runs)]
    notes = dict(x.split("=", 1) for x in a.note)
    b = json.loads((runs[0][1] / "grids/grid.json").read_text())["bounds"]
    origin = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.0])
    index = {}
    out = []
    for lab, owner, final in runs:
        mesh, attrs = load(owner, a.eps, origin, index, final)
        st = stats(attrs)
        out.append(dict(label=lab, note=notes.get(lab, ""), tile=owner.name[-11:], mesh=mesh, attrs=attrs, stats=st))
        print(f"{lab}: {st}")
    meta = dict(title=a.title, built=time.strftime("%Y-%m-%d %H:%M"), box=[b[0] - origin[0], b[1] - origin[1],
                b[2] - origin[0], b[3] - origin[1]], tile=runs[0][1].name[-11:], parents=len(index))
    data = json.dumps(dict(meta=meta, runs=out, ids=list(index)), separators=(",", ":"))
    html = (HERE / "compare_template.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(html, encoding="utf-8")
    print(f"-> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
