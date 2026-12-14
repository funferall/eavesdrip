"""Two-pass tile cache. One inventory of non-overlapping LAS/LAZ files per CRS."""

from pathlib import Path
import json, os, tempfile, queue, threading
import numpy as np
import laspy
import shapely as sh

BLOCK = 16


def jsondump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def ahead(chunks):
    """Iterate chunks while a thread decodes the next one. LAZ decoding
    releases the GIL for much of its work, so it overlaps the caller's
    conversion. The order is unchanged."""
    out = queue.Queue(maxsize=1)
    stop = threading.Event()

    def send(item):
        while not stop.is_set():
            try:
                out.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def produce():
        try:
            for part in chunks:
                if not send((True, part)):
                    return
            send((True, None))
        except BaseException as e:
            send((False, e))

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    try:
        while True:
            ok, part = out.get()
            if not ok:
                raise part
            if part is None:
                return
            yield part
    finally:
        # Let the decoder finish before the caller closes the file.
        stop.set()
        worker.join()


def stage_one(args):
    src, cache, epsg, bounds = args
    src = Path(src)
    cache = Path(cache)
    dest = cache / src.stem
    stamp = [
        str(src.resolve()),
        src.stat().st_size,
        src.stat().st_mtime_ns,
        epsg,
        bounds,
    ]
    if (dest / "info.json").exists():
        if json.loads((dest / "info.json").read_text()).get("schema") != 2:
            raise ValueError("Use a fresh v2 cache")
        if json.loads((dest / "info.json").read_text())["source"] == stamp:
            return "cached " + src.stem
        raise ValueError(
            "Different file or settings with same stem, use a new cache: " + str(src)
        )
    dest.mkdir(parents=True, exist_ok=True)
    from pyproj import CRS

    # Layered LAZ (point formats 6-10) can skip GPS time, intensity, scan angle,
    # user data, colour and extra bytes. Other files ignore the selection.
    DS = laspy.DecompressionSelection
    wanted = (
        DS.XY_RETURNS_CHANNEL | DS.Z | DS.CLASSIFICATION | DS.FLAGS | DS.POINT_SOURCE_ID
    )
    with laspy.open(src, decompression_selection=wanted) as reader:
        hdr = reader.header
        crs = hdr.parse_crs()
        if crs and any(
            abs(ax.unit_conversion_factor - 1) > 1e-8 for ax in crs.axis_info
        ):
            raise ValueError("Only metric XYZ supported")
        horizontal = crs.sub_crs_list[0] if crs and crs.is_compound else crs
        code = horizontal.to_epsg() if horizontal else None
        if epsg and code and code != epsg:
            raise ValueError("EPSG disagrees with source")
        code = code or epsg
        if (
            not code
            or not CRS.from_epsg(code).is_projected
            or CRS.from_epsg(code).axis_info[0].unit_conversion_factor != 1
        ):
            raise ValueError(
                "Require projected metric CRS. Supply --epsg if metadata absent"
            )
        extent = np.r_[hdr.mins[:2], hdr.maxs[:2]]
        # For complete regular tiles, snap tiny quantization gaps in header bounds.
        b = (
            np.array(bounds, float)
            if bounds
            else np.where(abs(extent - np.rint(extent)) < 0.15, np.rint(extent), extent)
        )
        if np.any((extent - b) * [-1, -1, 1, 1] > 0.16):
            raise ValueError("points outside declared core")
        lo = np.floor(b[:2]) - 1
        size = np.ceil((b[2:] - lo + 1) / BLOCK).astype(int)
        counts = np.zeros(256, dtype="int64")
        pieces = []
        for part in ahead(reader.chunk_iterator(1_000_000)):
            c = np.asarray(part.classification)
            counts += np.bincount(c, minlength=256)
            use = ((c >= 1) & (c <= 6)) & (np.asarray(part.withheld) == 0)
            if use.any():
                arr = np.empty((use.sum(), 5), dtype=np.int32)
                for j, k in enumerate(("X", "Y", "Z")):
                    offset = hdr.offsets[j] - (lo[j] if j < 2 else 0)
                    arr[:, j] = np.rint((part[k][use] * hdr.scales[j] + offset) * 1000)
                arr[:, 3] = c[use]
                arr[:, 4] = part.point_source_id[use]
                pieces.append(arr)
        if counts.sum() != hdr.point_count:
            raise ValueError("short read")
        P = np.vstack(pieces) if pieces else np.empty((0, 5), np.int32)
        del pieces
        keys = (P[:, 1] // (1000 * BLOCK)) * int(size[0]) + (P[:, 0] // (1000 * BLOCK))
        offsets = np.r_[0, np.bincount(keys, minlength=int(size.prod())).cumsum()]
        # A stable sort is a unique permutation. NumPy radix-sorts 16-bit keys,
        # which covers tiles up to about 4 km square.
        if size.prod() <= 2**16:
            keys = keys.astype(np.uint16)
        sort = np.argsort(keys, kind="stable")
        # Chunk permutation to keep peak memory bounded.
        path = dest / "points.npy"
        target = np.lib.format.open_memmap(
            path, mode="w+", shape=P.shape, dtype=P.dtype
        )
        for i in range(0, len(P), 1000000):
            target[i : i + 1000000] = P[sort[i : i + 1000000]]
        del target
        np.save(dest / "offsets.npy", offsets)
        info = dict(
            schema=2,
            tile=src.stem,
            source=stamp,
            epsg=code,
            bounds=b.tolist(),
            origin=lo.tolist(),
            size=size.tolist(),
            crs=crs.to_wkt() if crs else "",
            classes={str(k): int(v) for k, v in enumerate(counts) if v},
            count=int(counts.sum()),
            created=str(hdr.creation_date),
        )
        jsondump(dest / "info.tmp", info)
        os.replace(dest / "info.tmp", dest / "info.json")
    return f"{src.stem} {info['classes']}"


class Store:
    def __init__(self, cache, meta):
        if meta.get("schema") != 2:
            raise ValueError("Re-stage LAS/LAZ into a new v2 cache")
        self.meta = meta
        self.lo = np.array(meta["origin"])
        self.nx, self.ny = meta["size"]
        path = Path(cache) / meta["tile"]
        self.P = np.load(path / "points.npy", mmap_mode="r")
        self.index = np.load(path / "offsets.npy")

    def blocks(self, extent):
        """Raw schema 2 row spans overlapping extent. Caller applies exact bounds."""
        ij = np.floor((np.reshape(extent, (2, 2)) - self.lo) / BLOCK).astype(int)
        i, j = ij[0].clip(0, [self.nx, self.ny])
        I, J = (ij[1] + 1).clip(0, [self.nx, self.ny])
        if i >= I or j >= J:
            return
        for r in range(j, J):
            a = self.P[self.index[r * self.nx + i] : self.index[r * self.nx + I]]
            if not len(a):
                continue
            yield a

    def query(self, extent, roof=False, facade=False):
        x, y, X, Y = extent
        rows = []
        for a in self.blocks(extent):
            # Filter on a contiguous copy of the class column, then convert
            # only the retained rows. Values are identical to a full conversion.
            c = np.ascontiguousarray(a[:, 3])
            if roof:
                a = a[c == 6, :2]
            elif not facade:
                a = a[(c == 2) | (c == 5) | (c == 6), :4]
            if not len(a):
                continue
            xy = a[:, :2] * 0.001 + self.lo
            good = (xy[:, 0] >= x) & (xy[:, 1] >= y) & (xy[:, 0] <= X) & (xy[:, 1] <= Y)
            if not good.any():
                continue
            if roof:
                rows.append(xy[good])
                continue
            q = a[good].astype(float)
            q[:, :2] = xy[good]
            q[:, 2] *= 0.001
            rows.append(q)
        return rows


class Mosaic:
    def __init__(self, cache, meta, extent):
        def nearby(b):
            return (
                b[0] <= extent[2]
                and b[2] >= extent[0]
                and b[1] <= extent[3]
                and b[3] >= extent[1]
            )

        self.stores = [Store(cache, m) for m in meta if nearby(m["bounds"])]
        boxes = [sh.box(*s.meta["bounds"]) for s in self.stores]
        self.cover = sh.union_all(boxes)
        if sum(b.area for b in boxes) - self.cover.area > 1.0:
            raise ValueError(
                "Overlapping core extents. Use non-overlapping tiles of one acquisition"
            )

    def query(self, extent, roof=False, facade=False):
        rows = [a for s in self.stores for a in s.query(extent, roof, facade)]
        return (
            np.vstack(rows)
            if rows
            else np.empty((0, 2 if roof else (5 if facade else 4)))
        )
