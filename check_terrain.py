"""Remove virtual building pads from visible ground before predicting grade."""

from pathlib import Path
import argparse, json
import build
import shapely as sh
import numpy as np
from terrain import aggregate, interpolate, survey, CELL, HALO, pad, grid
from roofs import ground_plane, design


def evaluate(m, bounds, out):
    grid(bounds)
    extent = pad(bounds, HALO)
    g, _, roof = aggregate(m, extent)
    l, b, r, t = bounds
    masked = g.copy()
    cases = []
    tried = 0
    for i, x in enumerate(np.arange(l + 32, r - 31, 64)):
        for j, y in enumerate(np.arange(b + 32, t - 31, 64)):
            tried += 1
            w, h = [(8, 10), (12, 16), (16, 24)][(i + 2 * j) % 3]
            box = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
            p = sh.box(*box)
            row, col = int((extent[3] - box[3]) / CELL), int(
                (box[0] - extent[0]) / CELL
            )
            # Remove the entire footprint plus one cell. No hidden ground in either predictor.
            s = np.s_[row : row + 2 * h, col : col + 2 * w]
            target = g[s]
            if np.isfinite(target).mean() < 0.60 or np.isfinite(roof[s]).mean() > 0.01:
                continue
            q = m.query(pad(box, 8))
            origin = np.array([x, y])
            q = q[q[:, 3] == 2, :3] - np.r_[origin, 0]
            keep = (np.abs(q[:, 0]) >= w / 2 + 0.5) | (np.abs(q[:, 1]) >= h / 2 + 0.5)
            try:
                fit, *_ = ground_plane(sh.box(-w / 2, -h / 2, w / 2, h / 2), q[keep])
            except (ValueError, np.linalg.LinAlgError):
                continue
            masked[row - 1 : row + 2 * h + 1, col - 1 : col + 2 * w + 1] = np.nan
            a, d = np.nonzero(np.isfinite(target))
            xy = np.c_[(d + 0.5) * CELL - w / 2, h / 2 - (a + 0.5) * CELL]
            Y, X = np.indices(target.shape)
            plane = (
                fit[0] * ((X + 0.5) * CELL - w / 2)
                + fit[1] * (h / 2 - (Y + 0.5) * CELL)
                + fit[2]
            )
            cases.append(
                (
                    s,
                    a,
                    d,
                    plane,
                    design(xy) @ fit,
                    target[a, d].astype(float),
                    dict(
                        x=float(x),
                        y=float(y),
                        area_m2=w * h,
                        cells=len(a),
                        slope=float(np.linalg.norm(fit[:2])),
                    ),
                )
            )
    pred, gap = interpolate(masked)
    rows = []
    for s, a, d, plane, z, truth, rec in cases:
        u = pred[s][a, d]
        if not np.isfinite(u).all():
            continue
        # A hypothetical 8 m mean height gives a 0.24 m change limit.
        residual = pred[s] - plane
        dz = residual.mean()
        use = (
            np.isfinite(dz)
            and abs(dz) <= 0.24
            and residual.std() <= 0.30
            and gap[s].max() <= 12
        )
        rec["adjusted"] = int(use)
        for k, v in [
            ("screened", z + (dz if use else 0)),
            ("plane", z),
            ("dem", u),
            ("blend", (u + z) * 0.5),
        ]:
            err = v - truth
            rec[k + "_m"] = float(err.mean())
            rec[k + "_mae"] = float(abs(err).mean())
            rec[k + "_m3"] = -rec[k + "_m"] * rec["area_m2"]
        rows.append(rec)
    if not rows:
        raise ValueError("no supported pads")
    result = dict(attempted=tried, eligible=len(cases), paired=len(rows))
    result["adjusted"] = sum(r["adjusted"] for r in rows)
    for k in ["plane", "dem", "blend", "screened"]:
        e = np.array([r[k + "_m"] for r in rows])
        vol = np.abs([r[k + "_m3"] for r in rows])
        result[k] = dict(
            bias_m=e.mean(),
            median_abs_m=np.median(abs(e)),
            mean_abs_m=abs(e).mean(),
            p90_abs_m=np.quantile(abs(e), 0.9),
            mean_cell_mae_m=np.mean([r[k + "_mae"] for r in rows]),
            median_abs_m3=np.median(vol),
            mean_abs_m3=vol.mean(),
            p90_abs_m3=np.quantile(vol, 0.9),
        )
    out.mkdir(exist_ok=False, parents=True)
    build.csvfile(out / "pads.csv", rows)
    (out / "pads.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    a = p.parse_args()
    m, c = survey(a.cache, a.bounds)
    evaluate(m, a.bounds, a.out)
