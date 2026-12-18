"""Compare quality.csv files of the same owner tile run under different policies.

usage: python city/flat_compare.py LABEL=quality.csv [LABEL=quality.csv ...] [--json out.json]

"Blobby" = a parent that still keeps the smoothed V7 mesh (source V7). Roof error
is each parent's mean absolute error against its class 6 returns (roof_mae_m).
Volume change is against the V7 volume of the same parent, which every run shares.
"""

import argparse, csv, json
import numpy as np


def load(path):
    with open(path, encoding="utf-8") as f:
        return {r["PARENT_ID"]: r for r in csv.DictReader(f)}


def num(rows, k):
    a = np.array([float(r[k]) if r.get(k) not in (None, "") else np.nan for r in rows])
    return a


def summary(rows):
    rows = list(rows)
    n = len(rows)
    src = {}
    for r in rows:
        src[r["source"]] = src.get(r["source"], 0) + 1
    mae, p90 = num(rows, "roof_mae_m"), num(rows, "roof_p90_m")
    v7, tot = num(rows, "v7_m3"), num(rows, "total_m3")
    prior = num(rows, "prior_m3")
    # Volume change from re-modelling alone (before the shared grade adjustment).
    dv = prior / v7 - 1
    return dict(
        parents=n,
        sources=dict(sorted(src.items(), key=lambda kv: -kv[1])),
        blobby_pct=round(100 * src.get("V7", 0) / n, 1),
        mae_median=round(float(np.nanmedian(mae)), 3),
        mae_mean=round(float(np.nanmean(mae)), 3),
        p90_median=round(float(np.nanmedian(p90)), 3),
        over_1m_pct=round(100 * float(np.nanmean(mae > 1)), 1),
        vol_change_median_pct=round(100 * float(np.nanmedian(abs(dv))), 2),
        vol_change_p95_pct=round(100 * float(np.nanquantile(abs(dv), 0.95)), 2),
        vol_total_change_pct=round(100 * float(np.nansum(prior) / np.nansum(v7) - 1), 2),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    runs = {}
    for item in a.runs:
        label, path = item.split("=", 1)
        runs[label] = load(path)
    common = set.intersection(*(set(r) for r in runs.values()))
    out = {"common_parents": len(common)}
    for label, rows in runs.items():
        out[label] = summary(rows[k] for k in sorted(common))
        if len(rows) != len(common):
            out[label]["all_parents"] = len(rows)
    # Per-source error in each run.
    for label, rows in runs.items():
        by = {}
        for k in common:
            r = rows[k]
            by.setdefault(r["source"], []).append(float(r["roof_mae_m"] or "nan"))
        out[label]["mae_median_by_source"] = {s: round(float(np.nanmedian(v)), 3) for s, v in by.items()}
    print(json.dumps(out, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
