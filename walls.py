"""Optional independent wall audit and partial-wall solid scenarios. No outside polygons."""

from pathlib import Path
import argparse, json, csv, time
import build
import numpy as np
import shapefile, shapely as sh
from shapely.affinity import translate
from tiles import Mosaic, jsondump
from facades import near_edges, inspect_edge, shift_lines, cut_solid


def screen(r):
    if r["vegetation"] > 0.35:
        return "vegetation"
    if r["vegetation"] >= 0.18 or r["split_m"] >= 0.12:
        return "evidence_only"
    if r["span_m"] <= 0.70 * r["length"] or r["n_in"] < 0.5 * r["n_test"]:
        return "partial"
    delta = 0.5 * r["length"] * abs(r["slope"])
    if r["inset_m"] - delta <= 0.07 or r["inset_m"] + delta >= 1.10:
        return "offset"
    return "eligible"


def derive(uid, p, v, f, n, cloud, origin):
    candidates = []
    profiles = []
    ring = np.array(sh.orient_polygons(p).exterior.coords)
    lengths = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    details = dict(
        id=uid,
        perim_m=float(lengths.sum()),
        tested=int((lengths >= 3.5).sum()),
        fitted=0,
        eligible=0,
        used=0,
        edge_frac=0.0,
        status="NO_LINE",
    )
    for i, L, o, u, normal, a in near_edges(p, v, f, n, cloud):
        r = inspect_edge(a, L)
        if r is None:
            continue
        r.update(id=uid, edge=i, length=L, used=0)
        r["reason"] = screen(r)
        if r["reason"] == "vegetation":
            continue
        t, d, z, c, src = a.T
        keep = abs(d - r["inset_m"] - r["slope"] * t) < 0.115
        left, right = t[keep].min(), t[keep].max()
        line = (
            o
            + np.array([left, right])[:, None] * (u + normal * r["slope"])
            + normal * r["inset_m"]
            + origin
        )
        r.update(x1=line[0, 0], y1=line[0, 1], x2=line[1, 0], y2=line[1, 1])
        candidates.append(r)
        profiles.append(
            dict(
                id=uid,
                edge=int(i),
                center=(o + origin).tolist(),
                axis=u.tolist(),
                normal=normal.tolist(),
                samples=np.round(a, 4).tolist(),
            )
        )
    details["fitted"] = len(candidates)
    if not candidates:
        return details, candidates, profiles, None
    selected = {r["edge"]: r for r in candidates if r["reason"] == "eligible"}
    details["eligible"] = len(selected)
    if not selected:
        details["status"] = "LINES_ONLY"
        return details, candidates, profiles, None
    # Only create an alternative when the full proposed edit is valid.
    # A rejected corner or roof cut leaves the original completely unchanged.
    try:
        moved = shift_lines(p, selected)
        altV, altF, altN, volume = cut_solid(moved, v, f, n)
    except (
        ValueError,
        RuntimeError,
        sh.errors.GEOSException,
        np.linalg.LinAlgError,
    ) as e:
        details["status"] = "VETO"
        details["veto"] = str(e)
        return details, candidates, profiles, None
    for r in selected.values():
        r["used"] = 1
    details.update(
        status="SCENARIO",
        used=len(selected),
        edge_frac=sum(r["length"] for r in selected.values()) / lengths.sum(),
        src_edges=sum(r["split"] == "sources" for r in selected.values()),
        alt_m2=moved.area,
        alt_m3=volume,
    )
    return details, candidates, profiles, (moved, altV, altF, altN)


def line_layer(dest, rows, epsg):
    if not rows:
        return
    with shapefile.Writer(
        str(dest / "wall_lines"), shapeType=shapefile.POLYLINE
    ) as out:
        out.field("BID", "C", 35)
        out.field("EDGE", "N", 8)
        out.field("SPLIT", "C", 10)
        out.field("USED", "N", 1)
        out.field("REASON", "C", 18)
        for name in ["INSET_M", "SPAN_M", "ZSPAN_M", "SPLIT_M", "MEDIAN_M", "VEG_FRAC"]:
            out.field(name, "N", 14, 5)
        out.field("INLIERS", "N", 9)
        for r in rows:
            out.line([[[r["x1"], r["y1"]], [r["x2"], r["y2"]]]])
            out.record(
                *(
                    r[k]
                    for k in [
                        "id",
                        "edge",
                        "split",
                        "used",
                        "reason",
                        "inset_m",
                        "span_m",
                        "zspan_m",
                        "split_m",
                        "median_m",
                        "vegetation",
                        "n_in",
                    ]
                )
            )
    (dest / "wall_lines.prj").write_text(build.CRS.from_epsg(epsg).to_wkt("WKT1_ESRI"))
    (dest / "wall_lines.cpg").write_text("UTF-8")


def run(folder, cache, dest=None):
    start = time.time()
    folder = Path(folder)
    dest = Path(dest or folder / "facades")
    dest.mkdir(exist_ok=False, parents=True)
    summary = json.loads((folder / "summary.json").read_text())
    if not summary["solids"]:
        jsondump(dest / "audit.json", dict(models=0, scenarios=0))
        return
    db = [
        json.loads((Path(cache) / t / "info.json").read_text())
        for t in summary["neighbors"]
    ]
    if any(m.get("schema") != 2 for m in db):
        raise ValueError("Re-stage LAS/LAZ with the v2 cache format")
    m = Mosaic(
        cache,
        db,
        np.array(summary["owner"]["bounds"])
        + np.array([-1, -1, 1, 1]) * summary["halo_m"],
    )
    epsg = summary["owner"]["epsg"]
    rows = []
    lines = []
    solids = []
    with shapefile.Reader(str(folder / "outlines.shp")) as src, (
        folder / "meshes.jsonl"
    ).open() as stream, (dest / "profiles.jsonl").open("w") as prof, (
        dest / "scenario_meshes.jsonl"
    ).open(
        "w"
    ) as sc:
        for rec, line in zip(src.iterShapeRecords(), stream, strict=True):
            meta = rec.record
            uid = meta.BID
            obj = json.loads(line)
            if obj["id"] != uid:
                raise ValueError("mesh and outline ID mismatch")
            p = sh.geometry.shape(rec.shape.__geo_interface__)
            x, y, X, Y = p.bounds
            o = np.floor([x, y])
            q = m.query((x - 2, y - 2, X + 2, Y + 2), facade=True)
            q[:, :2] -= o
            q = q[np.lexsort((q[:, 4], q[:, 3], q[:, 2], q[:, 1], q[:, 0]))]
            v = np.array(obj["xyz"])
            v[:, :2] -= o
            p = translate(p, *(-o))
            r, w, profiles, alt = derive(
                uid, p, v, np.array(obj["faces"]), obj["roof_faces"], q, o
            )
            r.update(base_m2=meta.AREA_M2, base_m3=meta.VOL_M3)
            lines.extend(w)
            for z in profiles:
                prof.write(json.dumps(z, separators=(",", ":")) + "\n")
            if alt:
                poly, V, F, N = alt
                V[:, :2] += o
                h = len(V) // 2
                r["delta_pct"] = 100 * (r["alt_m3"] / meta.VOL_M3 - 1)
                if r["delta_pct"] > 1e-3:
                    raise ValueError("Unexpected increase in volume")
                data = dict(
                    id=uid,
                    status="REVIEW",
                    method=meta.METHOD,
                    flags="wall_scenario|" + meta.FLAGS,
                    area_m2=poly.area,
                    volume_m3=r["alt_m3"],
                    mean_h_m=r["alt_m3"] / poly.area,
                    max_h_m=max(V[:h, 2] - V[h:, 2]),
                    support=meta.SUPPORT,
                    fit_p90_m=meta.FIT_P90,
                    gap_m=meta.GAP_M,
                )
                solids.append((data, translate(poly, *o), V, F, N))
                sc.write(
                    json.dumps(
                        dict(
                            id=uid,
                            xyz=V.round(5).tolist(),
                            faces=F.tolist(),
                            roof_faces=N,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            rows.append(r)
    line_layer(dest, lines, epsg)
    build.csvfile(dest / "edges.csv", lines)
    build.csvfile(dest / "buildings.csv", rows)
    build.write_shapes(dest, epsg, solids)
    for f in list(dest.glob("solids.*")) + list(dest.glob("outlines.*")):
        f.rename(f.with_name("scenario_" + f.name))
    audit = dict(
        models=len(rows),
        tested_edges=sum(r["tested"] for r in rows),
        lines=len(lines),
        source_pairs=sum(r["split"] == "sources" for r in lines),
        statuses=dict(build.Counter(r["status"] for r in rows)),
        scenarios=len(solids),
        seconds=round(time.time() - start, 2),
    )
    if solids:
        import verify

        audit["verification"] = verify.audit(dest, set(), scenario=True)
    jsondump(dest / "audit.json", audit)
    print(summary["tile"], audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folder", type=Path, help="one model folder, or parent of model folders"
    )
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", type=Path, help="optional separate output root")
    args = parser.parse_args()
    dirs = sorted(f.parent for f in args.folder.rglob("summary.json"))
    if not dirs:
        parser.error("no model folders")
    for f in dirs:
        run(f, args.cache, args.out / f.name if args.out else None)
