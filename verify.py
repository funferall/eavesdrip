"""Read back MultiPatch triangle fans and audit mesh topology and volumes on disk."""

from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fast import unique_rows
import shapefile, json, sys


def topology(f, n):
    """Closed 2-manifold test for triangles f over vertices 0..n-1, every vertex used.

    Each directed edge occurs once. Around every vertex u, the corners (u, v, w)
    map v to w, and that map must be one cycle over the link of u. All vertices
    must connect. Returns the first failure in that order, or None."""
    if not len(f):
        return "disconnected"
    u = f.ravel().astype(np.int64)
    v = np.roll(f, -1, axis=1).ravel().astype(np.int64)
    w = np.roll(f, -2, axis=1).ravel().astype(np.int64)
    key = u * n + v
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    if (np.diff(sorted_key) == 0).any():
        return "repeated directed edge"
    # Corner (u, v, w) continues at corner (u, w, .). A valid link is a permutation
    # of the corners around u with exactly one cycle.
    want = u * n + w
    at = np.minimum(np.searchsorted(sorted_key, want), len(key) - 1)
    if not np.array_equal(sorted_key[at], want):
        return "invalid vertex link"
    nxt = order[at]
    if np.bincount(nxt, minlength=len(nxt)).max() > 1:
        return "invalid vertex link"
    # nxt is now a permutation. Pointer doubling gives each corner the smallest
    # index on its cycle, so the number of cycles is the number of fixed labels.
    label = np.arange(len(nxt))
    step = nxt
    while True:
        lower = np.minimum(label, label[step])
        if np.array_equal(lower, label):
            break
        label = lower
        step = step[step]
    if np.count_nonzero(label == np.arange(len(nxt))) != n:
        return "invalid vertex link"
    links = connected_components(
        coo_matrix((np.ones(len(u)), (u, v)), shape=(n, n)), directed=False
    )[0]
    if links != 1:
        return "disconnected"
    return None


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
            problem = topology(f, len(verts))
            if problem:
                raise ValueError(problem + " " + name)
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
