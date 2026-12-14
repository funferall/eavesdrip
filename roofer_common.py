"""Compare gap runs on identical buildings with every test point covered."""

import argparse, csv, json
from pathlib import Path
import numpy as np


def read(p):
    with (p / "scores.csv").open() as f:
        return {
            r["PARENT_ID"]: r
            for r in csv.DictReader(f)
            if r["state"] == "ok"
            and int(r["joint"]) >= 25
            and int(r["joint"]) == int(r["n"])
        }


def compare(native, precise, fill, out):
    a, b, c = map(read, [native, precise, fill])
    ids = sorted(set(a) & set(b) & set(c))
    if not ids:
        raise ValueError("no common coverage")
    rows = []
    for key in ids:
        if len({(x[key]["n"], x[key]["e_mae"]) for x in [a, b, c]}) != 1:
            raise ValueError("different test returns or baselines")
        rows.append(
            dict(
                PARENT_ID=key,
                n=int(a[key]["n"]),
                eaves=float(a[key]["e_mae"]),
                native=float(a[key]["r_mae"]),
                precise=float(b[key]["r_mae"]),
                infill=float(c[key]["r_mae"]),
            )
        )
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = dict(buildings=len(ids), returns=sum(r["n"] for r in rows))
    for k in ("eaves", "native", "precise", "infill"):
        result[k] = dict(
            median_m=float(np.median([r[k] for r in rows])),
            mean_m=float(np.mean([r[k] for r in rows])),
            weighted_m=sum(r[k] * r["n"] for r in rows) / result["returns"],
            wins_over_v7=sum(r[k] < r["eaves"] for r in rows),
        )
    out.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["native", "precise", "fill", "out"]:
        p.add_argument(name, type=Path)
    compare(**vars(p.parse_args()))
