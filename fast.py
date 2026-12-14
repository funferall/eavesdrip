"""Bulk triangle-fan encoding for pyshp 2.3.1 and stable row ordering."""

import numpy as np
import shapefile
from struct import pack


def unique_rows(x):
    """Like np.unique(x,axis=0) with index, inverse, count, finite rows only."""
    order = np.lexsort(x.T[::-1])
    s = x[order]
    mark = np.r_[True, np.any(s[1:] != s[:-1], axis=1)]
    inv = np.empty(len(order), np.int64)
    inv[order] = mark.cumsum() - 1
    count = np.diff(np.r_[np.flatnonzero(mark), len(s)])
    return s[mark], order[mark], inv, count


def median(a):
    """np.median of a finite 1-D array, without its per-call overhead.

    np.median partitions, then averages the one or two central order statistics.
    Sorting finds the same values. The mean starts its sum at +0.0, which turns
    a -0.0 result into +0.0, so add 0.0 to stay bitwise identical."""
    n = len(a)
    if not n:
        return np.median(a)
    s = np.sort(a)
    h = n // 2
    return (s[h] if n % 2 else (s[h - 1] + s[h]) / 2) + 0.0


def put_mesh(w, v, f):
    # Use the pinned writer only for headers, DBF, .shx offsets and finalization.
    # Numeric buffers encode the documented MultiPatch layout (shape type 31).
    if shapefile.__version__ != "2.3.1" or not w.shp or not w.shx:
        w.multipatch(v[f].tolist(), [shapefile.TRIANGLE_FAN] * len(f))
        return
    xyz = np.ascontiguousarray(v[f].reshape(-1, 3), dtype="<f8")
    n = len(f)
    m = 3 * n
    if not n or not np.isfinite(xyz).all():
        raise ValueError("invalid multipatch")
    low = xyz.min(0)
    hi = xyz.max(0)
    b = [low[0], low[1], hi[0], hi[1]]
    if w._bbox is None:
        w._bbox = b.copy()
    else:
        w._bbox = [
            min(w._bbox[0], b[0]),
            min(w._bbox[1], b[1]),
            max(w._bbox[2], b[2]),
            max(w._bbox[3], b[3]),
        ]
    if w._zbox is None:
        w._zbox = [low[2], hi[2]]
    else:
        w._zbox = [min(w._zbox[0], low[2]), max(w._zbox[1], hi[2])]
    offset = w.shp.tell()
    length = 38 + 52 * n
    if offset + length * 2 + 8 >= 2**32:
        raise ValueError("split the output into smaller ownership windows")
    w.shpNum += 1
    w.shx.write(pack(">ii", offset // 2, length))
    w.shp.writelines(
        (
            pack(">ii", w.shpNum, length),
            pack("<i4dii", 31, *b, n, m),
            np.arange(0, m, 3, dtype="<i4").tobytes(),
            np.full(n, shapefile.TRIANGLE_FAN, dtype="<i4").tobytes(),
            xyz[:, :2].tobytes(),
            pack("<dd", low[2], hi[2]),
            xyz[:, 2].tobytes(),
            np.full(m + 2, shapefile.NODATA, dtype="<f8").tobytes(),
        )
    )


class Writer(shapefile.Writer):
    """pyshp 2.3.1 omits type 31 from the file-wide Z header condition."""

    def _Writer__shapefileHeader(self, fileObj, headerType="shp"):
        super()._Writer__shapefileHeader(fileObj, headerType)
        if self.shapeType == 31 and self._zbox is not None:
            end = fileObj.tell()
            fileObj.seek(68)
            fileObj.write(pack("<4d", *self._zbox, shapefile.NODATA, shapefile.NODATA))
            fileObj.seek(end)
