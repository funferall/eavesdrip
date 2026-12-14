"""Read back MultiPatch triangle fans and audit mesh topology and volumes on disk."""

from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from fast import unique_rows
import shapefile, json, sys


def audit(folder, seen, scenario=False, parts=False, count_override=None, layer=None):
    if count_override is not None:
        meta = {"solids": count_override}
    elif parts:
        import csv

        with (folder / "parts.csv").open() as fh:
            expected = {r["id"]: float(r["volume_m3"]) for r in csv.DictReader(fh)}
        meta = {"solids": len(expected)}
    elif scenario:
        import csv

        with (folder / "buildings.csv").open() as fh:
            expected = {
                r["id"]: float(r["alt_m3"])
                for r in csv.DictReader(fh)
                if r["status"] == "SCENARIO"
            }
        meta = {"solids": len(expected)}
    else:
        meta = json.loads((folder / "summary.json").read_text())
    if not meta["solids"]:
        return dict(solids=0)
    count = 0
    max_error = 0
    triangles = 0
    with shapefile.Reader(
        str(
            folder
            / (
                layer + ".shp"
                if layer
                else (
                    "part_solids.shp"
                    if parts
                    else "scenario_solids.shp" if scenario else "solids.shp"
                )
            )
        )
    ) as reader:
        for feature in reader.iterShapeRecords():
            s = feature.shape
            name = feature.record.BID
            if (scenario or parts) and (
                name not in expected
                or abs(expected[name] - feature.record.VOL_M3) > 1e-4
            ):
                raise ValueError("scenario ID or volume mismatch " + name)
            if name in seen:
                raise ValueError("duplicate solid " + name)
            seen.add(name)
            if s.shapeType != shapefile.MULTIPATCH or set(s.partTypes) != {
                shapefile.TRIANGLE_FAN
            }:
                raise ValueError("unexpected patch type " + name)
            if np.any(np.diff(list(s.parts) + [len(s.points)]) != 3):
                raise ValueError("non-triangle " + name)
            xyz = np.c_[np.array(s.points)[:, :2], s.z]
            if not np.isfinite(xyz).all():
                raise ValueError("non-finite coordinates " + name)
            verts, _, inv, _ = unique_rows(xyz)
            f = inv.reshape(-1, 3)
            a, b, c = (verts - verts.mean(0))[f].transpose(1, 0, 2)
            if (np.linalg.norm(np.cross(b - a, c - a), axis=1) < 1e-10).any():
                raise ValueError("degenerate " + name)
            volume = np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6
            delta = abs(volume - feature.record.VOL_M3)
            if delta > max(0.0001, 1e-8 * volume) or volume <= 0:
                raise ValueError("volume error " + name)
            max_error = max(max_error, delta)
            # Each vertex link must be one cycle. No two shells pinched at a point.
            links = defaultdict(dict)
            for i, j, k in f.tolist():
                for u, v, w in ((i, j, k), (j, k, i), (k, i, j)):
                    if v in links[u]:
                        raise ValueError("repeated directed edge " + name)
                    links[u][v] = w
            for ring in links.values():
                start = next(iter(ring))
                v = start
                while v in ring:
                    v = ring.pop(v)
                if ring or v != start:
                    raise ValueError("invalid vertex link " + name)
            parent = list(range(len(verts)))

            def root(i):
                while i != parent[i]:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            for i, j, k in f.tolist():
                parent[root(i)] = parent[root(j)] = root(k)
            if len({root(i) for i in range(len(verts))}) != 1:
                raise ValueError("disconnected " + name)
            count += 1
            triangles += len(f)
    if count != meta["solids"]:
        raise ValueError("missing features")
    return dict(solids=count, triangles=triangles, max_dbf_delta_m3=float(max_error))


if __name__ == "__main__":
    seen = set()
    paths = sorted(Path(sys.argv[1]).rglob("summary.json"))
    alternatives = sorted(Path(sys.argv[1]).rglob("scenario_solids.shp"))
    seen_parts = set()
    for csvfile in sorted(Path(sys.argv[1]).rglob("parts.csv")):
        print(csvfile.parent, "parts", audit(csvfile.parent, seen_parts, parts=True))
    seen_alt = set()
    for alt in alternatives:
        print(alt.parent, "alternative", audit(alt.parent, seen_alt, True))
    if not paths and not alternatives:
        raise SystemExit("No tile summaries found")
    for path in paths:
        print(path.parent.name, audit(path.parent, seen), flush=True)
