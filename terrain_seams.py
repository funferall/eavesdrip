"""Compare a continuous survey with identical data split into staged tiles."""

from terrain import layers, survey
import argparse, json
import numpy as np
from pathlib import Path


def fixed_parents(a, b, trial):
    import shapefile
    from fast import unique_rows
    from hybrid_gis import terrain_delta, grade, edge_check, floor, pad
    import shapely as sh

    cuts = sh.union_all([sh.box(*s.meta["bounds"]).boundary for s in b.stores])
    tested = changed = crossing = selected = 0
    with shapefile.Reader(str(trial)) as reader:
        for feature in reader.iterShapeRecords():
            s = feature.shape
            if not b.cover.covers(sh.box(*s.bbox)):
                continue
            v, _, i, _ = unique_rows(np.c_[s.points, s.z])
            f = i.reshape(-1, 3)
            p, _ = floor(v, f)
            co, o = grade(v, f)
            z = []
            for m in [a, b]:
                q = m.query(pad(p.bounds, 2), facade=True)
                z.append(
                    dict(
                        terrain_delta(m, p, co, o, feature.record.VOL_M3),
                        **edge_check(q[q[:, 3] == 6], p)
                    )
                )
            tested += 1
            changed += int(z[0] != z[1])
            selected += int(z[0]["reason"] == "dem")
            crossing += int(cuts.crosses(p))
    if not tested:
        raise ValueError("no fixed parents in test strip")
    return dict(
        fixed_trial_parents=tested,
        changed=changed,
        selected=selected,
        crossing=crossing,
    )


def check(original, split, bounds, trial=None, workers=1):
    a, c = survey(original, bounds)
    b, d = survey(split, bounds)
    if c != d:
        raise ValueError("different CRS")
    reference = layers(a, bounds)
    result = {}
    for store in b.stores:
        core = store.meta["bounds"]
        l, y, r, t = core
        if l < bounds[0] or y < bounds[1] or r > bounds[2] or t > bounds[3]:
            raise ValueError("supply the exact union of split cores")
        i, j = int((bounds[3] - t) * 2), int((l - bounds[0]) * 2)
        for name, arr in layers(b, core, workers).items():
            h, w = arr.shape
            ref = reference[name][i : i + h, j : j + w]
            result[name] = result.get(name, 0) + int(
                np.count_nonzero(~np.isclose(arr, ref, atol=0, rtol=0, equal_nan=True))
            )
    extra = fixed_parents(a, b, trial) if trial else {}
    return dict(tiles=len(b.stores), bounds=bounds, changed_cells=result, **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("bounds", type=float, nargs=4)
    p.add_argument(
        "--trial",
        type=Path,
        help="Also compare fixed trial.shp ground and edge metrics",
    )
    p.add_argument("--workers", type=int, default=1)
    res = check(**vars(p.parse_args()))
    print(json.dumps(res, indent=2))
    if any(res["changed_cells"].values()) or res.get("changed"):
        raise SystemExit(1)
