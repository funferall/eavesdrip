"""Hide a middle band across a known roof step. Estimate the line again.
Selection and footprint are conditional on the full-data detection."""

import build
from contacts import *
from shapely.ops import unary_union
import csv


def assess(folder, cache):
    root = folder / "contacts"
    if not (root / "steps.csv").exists():
        return []
    steps = {
        r["id"]: r
        for r in csv.DictReader((root / "steps.csv").open())
        if r["status"] == "PARTS"
    }
    meta = json.loads((folder / "summary.json").read_text())
    db = [
        json.loads((Path(cache) / t / "info.json").read_text())
        for t in meta["neighbors"]
    ]
    m = Mosaic(
        cache,
        db,
        np.array(meta["owner"]["bounds"]) + np.array([-1, -1, 1, 1]) * meta["halo_m"],
    )
    result = []
    with shapefile.Reader(str(folder / "outlines.shp")) as src, (
        folder / "meshes.jsonl"
    ).open() as stream:
        for rec, line in zip(src.iterShapeRecords(), stream, strict=True):
            uid = rec.record.BID
            if uid not in steps:
                continue
            r = steps[uid]
            obj = json.loads(line)
            p = sh.geometry.shape(rec.shape.__geo_interface__)
            o = np.floor(p.bounds[:2])
            q = m.query(p.bounds)
            q = q[q[:, 3] == 6]
            q[:, :2] -= o
            q = q[np.lexsort((q[:, 2], q[:, 1], q[:, 0]))]
            p = translate(p, *(-o))
            xy = (
                np.array([float(r[k]) for k in ["x1", "y1", "x2", "y2"]]).reshape(2, 2)
                - o
            )
            axis = (xy[1] - xy[0]) / float(r["length_m"])
            normal = np.array([-axis[1], axis[0]])
            d = q[:, :2] - xy.mean(0)
            mask = (abs(d @ axis) < 0.68) & (abs(d @ normal) < 1.65)
            hidden = q[
                mask
                & (abs(d @ normal) < 1.15)
                & sh.contains_xy(p.buffer(-0.25), *q[:, :2].T)
            ]
            q = q[~mask]
            row = dict(id=uid, n_hidden=len(hidden), status="NO_LINE")
            result.append(row)
            if len(hidden) < 15:
                row["status"] = "TOO_FEW"
                continue
            try:
                # Both competitors see the same missing data and the same fixed grade.
                v0 = np.array(obj["xyz"])
                v0[:, :2] -= o
                base = fit(v0[len(v0) // 2 :])
                v, f, n, stats = reconstruct(p, q, shared_grade=(base, 0, 0))
                prev = abs(predict(v, f, n, hidden) - hidden[:, 2])
                if not np.isfinite(prev).all():
                    raise ValueError("domain")
                row.update(single_mae=prev.mean())
                found = detect(p, q[:, :3])
                if not found:
                    continue
                shift = found["line"].hausdorff_distance(sh.LineString(xy))
                row.update(hausdorff_m=shift)
                if shift > 0.85:
                    row["status"] = "DIFFERENT_LINE"
                    continue
                split_parts = partition(uid, p, q, found, v, f, n, stats["volume_m3"])
                pred = np.full(len(hidden), np.nan)
                for data, poly, V, F, N in split_parts:
                    keep = sh.contains_xy(poly, *hidden[:, :2].T)
                    if keep.any():
                        pred[keep] = predict(V, F, N, hidden[keep])
                if not np.isfinite(pred).all():
                    raise ValueError("domain")
                loss = abs(pred - hidden[:, 2])
                row.update(
                    status="OK",
                    split_mae=loss.mean(),
                    change_m=loss.mean() - prev.mean(),
                )
            except (
                ValueError,
                RuntimeError,
                sh.errors.GEOSException,
                np.linalg.LinAlgError,
            ) as exc:
                row.update(status="REJECTED", reason=str(exc))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", type=Path, default=Path("step_holdout.csv"))
    args = parser.parse_args()
    data = [
        r
        for d in sorted(args.folder.rglob("summary.json"))
        for r in assess(d.parent, args.cache)
    ]
    build.csvfile(args.out, data)
    print(build.Counter(r["status"] for r in data))
