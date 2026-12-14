"""Aggregate a batch and quantify interior vs boundary behavior. One row per test."""

from pathlib import Path
import sys, csv, json
from collections import Counter
import numpy as np


def numbers(a):
    if not a:
        return {}
    return {
        k: round(float(v), 5)
        for k, v in zip(("median", "p90", "p95"), np.quantile(a, [0.5, 0.90, 0.95]))
    }


def summary(root):
    statuses = Counter()
    flags = Counter()
    methods = Counter()
    defer = Counter()
    gaps = Counter()
    edges = Counter()
    imae = []
    change = []
    edge_shift = []
    edge_area = []
    support = []
    inset = []
    error = []
    grade = []
    roof = []
    flags_by_model = {}
    tiles = 0
    seconds = 0
    for name in sorted(root.rglob("summary.json")):
        if any(x.startswith("pending-") for x in name.parts):
            continue
        tiles += 1
        m = json.loads(name.read_text())
        seconds += m["elapsed_s"]
        folder = name.parent
        lookup = {}
        with (folder / "candidates.csv").open() as f:
            for r in csv.DictReader(f):
                statuses[r["status"]] += 1
                if not r.get("volume_m3"):
                    defer.update(r["flags"].split("|"))
                    continue
                lookup[r["id"]] = r["method"]
                methods[r["method"]] += 1
                flags.update([v for v in r["flags"].split("|") if v])
                support.append(float(r["support"]))
                error.append(float(r["fit_p90_m"]))
                grade.append(float(r["grade_p90_m"]))
                roof.append(float(r["area_m2"]))
                if r.get("inset_vol_m3"):
                    inset.append(
                        100 * (1 - float(r["inset_vol_m3"]) / float(r["volume_m3"]))
                    )
        for key, counts in [("withheld", gaps), ("edge_test", edges)]:
            path = folder / (key + ".csv")
            if not path.exists():
                continue
            with path.open() as f:
                for r in csv.DictReader(f):
                    counts[r["result"]] += 1
                    if r["result"] != "ok":
                        continue
                    if key == "withheld":
                        imae.append(float(r["mae_m"]))
                        change.append(abs(float(r["volume_change_pct"])))
                        flags_by_model.setdefault(lookup[r["id"]], []).append(imae[-1])
                    else:
                        edge_shift.append(float(r["volume_change_pct"]))
                        edge_area.append(float(r["area_change_pct"]))
    if not tiles:
        raise ValueError("No completed tile results")
    return dict(
        owners=tiles,
        summed_worker_seconds=round(seconds, 2),
        solids=sum(methods.values()),
        status_rows=statuses,
        reasons_without_solid=defer,
        models=methods,
        review_flags=flags,
        area_m2=numbers(roof),
        support=numbers(support),
        fit_p90_m=numbers(error),
        grade_p90_m=numbers(grade),
        inset_loss_pct=numbers(inset),
        interior_results=gaps,
        interior_mae_m=numbers(imae),
        interior_absolute_volume_change_pct=numbers(change),
        interior_mae_by_model_m={
            k: dict(n=len(v), **numbers(v)) for k, v in flags_by_model.items()
        },
        edge_results=edges,
        edge_signed_median_volume_change_pct=(
            round(float(np.median(edge_shift)), 4) if edge_shift else None
        ),
        edge_signed_median_area_change_pct=(
            round(float(np.median(edge_area)), 4) if edge_area else None
        ),
        edge_absolute_volume_change_pct=numbers(list(map(abs, edge_shift))),
    )


if __name__ == "__main__":
    print(json.dumps(summary(Path(sys.argv[1])), indent=2))
