"""Rebuild a partitioned solid from the exported pieces, removing every shared face."""

import argparse, shutil, hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from fast import unique_rows, Writer, put_mesh
import shapefile
from partition import validate


def quantize(v):
    return np.rint(v * 1.0e7).astype("int64")


def join(meshes):
    """Weld coincident XYZ and cancel only pairs with exactly opposite orientation."""
    xyz = []
    tri = []
    offset = 0
    for v, f in meshes:
        xyz.append(v)
        tri.append(f + offset)
        offset += len(v)
    X, _, inv, _ = unique_rows(quantize(np.vstack(xyz)))
    f = inv.reshape(-1)[np.vstack(tri)]
    # normalized cyclic order makes orientation and geometry independent of triangle order
    r = np.arange(len(f))
    f = f[r[:, None], (np.argmin(f, axis=1)[:, None] + np.arange(3)) % 3]
    keys = np.sort(f, axis=1)
    _, first, idx, count = unique_rows(keys)
    if np.max(count) > 2:
        raise ValueError("multiple incident interfaces")
    if np.max(count) == 2:
        sign = np.where(f[:, 1] < f[:, 2], 1, -1)
        sums = np.bincount(idx.reshape(-1), weights=sign)
        if np.any(sums[count == 2]):
            raise ValueError("duplicated face with identical winding")
    exterior = f[first[count == 1]]
    used, rev = np.unique(exterior.ravel(), return_inverse=True)
    face = rev.reshape(-1, 3)
    points = X[used]
    digest = hashlib.blake2s(
        points.astype("<i8").tobytes() + face.astype("<i8").tobytes(), digest_size=12
    ).hexdigest()
    return points / 1e7, face, digest, int((count == 2).sum())


def decode(s):
    if (
        s.shapeType != shapefile.MULTIPATCH
        or set(s.partTypes) != {shapefile.TRIANGLE_FAN}
        or not (np.diff(list(s.parts) + [len(s.points)]) == 3).all()
    ):
        raise ValueError("need original MultiPatch triangle fans")
    a = np.c_[np.array(s.points), s.z]
    return a, np.arange(len(a)).reshape(-1, 3)


def init_parent(w):
    w.field("BID", "C", 25)
    w.field("PARENT_ID", "C", 25)
    w.field("GROUP_KEY", "C", 36)
    w.field("N_PIECES", "N", 6)
    w.field("VOL_M3", "N", 20, 7)
    w.field("SHELL_HASH", "C", 24)
    w.field("STATUS", "C", 12)
    w.field("METHOD", "C", 15)


def emit(w, r, v, f):
    put_mesh(w, v, f)
    w.record(
        r["PARENT_ID"],
        r["PARENT_ID"],
        r["GROUP_KEY"],
        r["N_PIECES"],
        r["TOTAL_M3"],
        r["SHELL_HASH"],
        r["STATUS"],
        r["METHOD"],
    )


def rebuild(src, dest=None, only=None):
    src = Path(src).with_suffix(".shp")
    if dest and Path(dest).with_suffix(".shp").exists():
        raise FileExistsError(dest)
    groups = defaultdict(list)
    seen = set()
    out = None
    largest = 0
    interfaces = 0
    with shapefile.Reader(str(src)) as reader:
        for j, r in enumerate(reader.iterRecords()):
            if only and only not in (r.PARENT_ID, r.GROUP_KEY):
                continue
            if r.PIECE_ID in seen:
                raise ValueError("duplicate PIECE_ID")
            seen.add(r.PIECE_ID)
            groups[r.GROUP_KEY].append(j)
        if not groups:
            raise ValueError("No matching pieces")
        if dest:
            out = Writer(str(dest), shapeType=shapefile.MULTIPATCH)
            init_parent(out)
        try:
            for key, indices in groups.items():
                rows = [reader.record(j) for j in indices]
                r = rows[0]
                if len(rows) != r.N_PIECES or any(
                    u.N_PIECES != len(rows)
                    or u.SHELL_HASH != r.SHELL_HASH
                    or u.PARENT_ID != r.PARENT_ID
                    for u in rows
                ):
                    raise ValueError("incomplete or mixed group " + key)
                if any(
                    u.HOST_ID and u.HOST_ID not in [v.PIECE_ID for v in rows]
                    for u in rows
                ):
                    raise ValueError("orphaned cap " + key)
                v, f, digest, pairs = join([decode(reader.shape(j)) for j in indices])
                if digest != r.SHELL_HASH:
                    raise ValueError("exterior hash mismatch " + key)
                vol = validate(v, f)
                error = max(
                    abs(vol - sum(u.VOL_M3 for u in rows)), abs(vol - r.TOTAL_M3)
                )
                if error > max(0.00001, abs(vol) * 1e-9):
                    raise ValueError("volume mismatch " + key)
                largest = max(largest, error)
                interfaces += pairs
                if out:
                    emit(out, r, v, f)
        finally:
            if out:
                out.close()
    if dest:
        for ext in (".prj", ".cpg"):
            shutil.copyfile(src.with_suffix(ext), Path(dest).with_suffix(ext))
    return dict(
        groups=len(groups),
        pieces=len(seen),
        pairs=interfaces,
        max_reassembly_error_m3=largest,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pieces", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--parent", help="one GROUP_KEY or PARENT_ID")
    a = parser.parse_args()
    print(rebuild(a.pieces, a.out, a.parent))
