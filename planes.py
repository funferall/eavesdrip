"""Export contiguous, near-coplanar faces and the sharp creases between them."""

from pathlib import Path
import json, argparse, shapefile
import numpy as np
import shapely as sh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from roofs import fit, design


def groups(v, t, min_area=2.0):
    """Merge triangles only across a full shared edge and check the resulting face."""
    a, b, c = v[t].transpose(1, 0, 2)
    norms = np.cross(b - a, c - a)
    areas = norms[:, 2] / 2
    normals = norms / np.linalg.norm(norms, axis=1)[:, None]
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    keys = e[:, 0] * len(v) + e[:, 1]
    order = keys.argsort()
    same = np.diff(keys[order]) == 0
    i = order[:-1][same] % len(t)
    j = order[1:][same] % len(t)
    angles = np.degrees(
        np.arccos(np.clip(np.sum(normals[i] * normals[j], axis=1), -1, 1))
    )
    ok = angles < 0.15
    M = coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(t), len(t)))
    n, labs = connected_components(M, directed=False)
    sums = np.bincount(labs, weights=areas)
    inds = labs.argsort()
    idx = np.r_[0, np.bincount(labs).cumsum()]
    faces = {}
    for k in np.flatnonzero(sums >= min_area):
        sub = t[inds[idx[k] : idx[k + 1]]]
        if len(sub) < 2:
            continue
        sample = v[np.unique(sub)]
        co = fit(sample)
        error = np.max(abs(design(sample) @ co - sample[:, 2]))
        if error > 0.015:
            continue
        g = sh.coverage_union_all(sh.polygons(v[sub, :2]))
        if not g.is_valid or g.geom_type != "Polygon" or abs(g.area - sums[k]) > 0.0001:
            continue
        faces[k] = (g, co, error, len(sub))
    creases = []
    adjacent = e[order[:-1][same]]
    for h in np.where(angles > 7)[0]:
        left, right = labs[i[h]], labs[j[h]]
        if left == right or left not in faces or right not in faces:
            continue
        seg = v[adjacent[h]]
        if np.linalg.norm(seg[1, :2] - seg[0, :2]) < 0.35:
            continue
        # Greater than zero when the two incident facets fold down at the join.
        ctr = v[t[i[h]]].mean(0)
        kind = (
            "RIDGE" if (ctr @ normals[j[h]] - seg[0] @ normals[j[h]]) < 0 else "VALLEY"
        )
        creases.append((seg, kind, angles[h], left, right))
    return faces, creases


def run(folder):
    folder = Path(folder)
    if not (folder / "meshes.jsonl").exists():
        return
    dest = folder / "planes"
    dest.mkdir(exist_ok=False)
    count = lines = 0
    area = total = 0.0
    with shapefile.Writer(
        str(dest / "roof_planes"), shapeType=shapefile.POLYGONZ
    ) as w, shapefile.Writer(str(dest / "creases"), shapeType=shapefile.POLYLINEZ) as l:
        w.field("BID", "C", 35)
        w.field("PLANE_ID", "N", 10)
        w.field("TRIANGLES", "N", 10)
        for k in ("PLAN_M2", "SURFACE_M2", "PITCH_DEG", "ASPECT_DEG", "MAX_DEV_M"):
            w.field(k, "N", 16, 6)
        l.field("BID", "C", 35)
        l.field("KIND", "C", 8)
        l.field("ANGLE_DEG", "N", 10, 3)
        l.field("PLANE_A", "N", 10)
        l.field("PLANE_B", "N", 10)
        for obj in map(json.loads, (folder / "meshes.jsonl").open()):
            v = np.array(obj["xyz"])
            t = np.array(obj["faces"][: obj["roof_faces"]])
            origin = np.floor(v[:, :2].min(0))
            v[:, :2] -= origin
            faces, edges = groups(v, t)
            a, b, c = v[t].transpose(1, 0, 2)
            total += np.cross(b - a, c - a)[:, 2].sum() / 2
            for k, (g, co, err, n) in faces.items():
                g = sh.orient_polygons(g, exterior_cw=True)
                rings = []
                for ring in [g.exterior, *g.interiors]:
                    xy = np.array(ring.coords)
                    rings.append(np.c_[xy + origin, design(xy) @ co].tolist())
                w.polyz(rings)
                slope = np.linalg.norm(co[:2])
                aspect = (
                    (np.degrees(np.arctan2(-co[0], -co[1])) % 360)
                    if slope > 0.01
                    else -1.0
                )
                w.record(
                    obj["id"],
                    k,
                    n,
                    g.area,
                    g.area * np.hypot(1, slope),
                    np.degrees(np.arctan(slope)),
                    aspect,
                    err,
                )
                count += 1
                area += g.area
            for seg, kind, angle, i, j in edges:
                l.linez([(seg + np.r_[origin, 0]).tolist()])
                l.record(obj["id"], kind, angle, i, j)
                lines += 1
    for key in ["creases", "roof_planes"]:
        (dest / (key + ".prj")).write_text((folder / "solids.prj").read_text())
        (dest / (key + ".cpg")).write_text("UTF-8")
    stats = dict(faces=count, creases=lines, area_m2=area, total_m2=total)
    (dest / "coverage.json").write_text(json.dumps(stats, indent=2))
    print(folder.name, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    for f in sorted(args.folder.rglob("summary.json")):
        run(f.parent)
