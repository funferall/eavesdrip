"""Write painted buildings as 3D Tiles (Cesium, ArcGIS Pro), a 3D Tiles archive (.3tz), a MultiPatch
shapefile with colour attributes, and per-cell GLB files for ArcGIS Pro's Import 3D Files tool.
"""

import hashlib, io, json, struct, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
import shapefile
import glb as G
from georef import yup

BATCH_FIELDS = ["parent_id", "type", "geometry", "source", "floors", "eave_m", "height_m", "wall_rgb", "roof_rgb", "material"]


def hexrgb(c):
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def cells(painted, box, size):
    """Group buildings by the grid cell of their centre. Returns {(i, j): [buildings]}."""
    out = defaultdict(list)
    for b in painted:
        i = int((b["cx"] - box[0]) // size)
        j = int((b["cy"] - box[1]) // size)
        out[(i, j)].append(b)
    return dict(sorted(out.items()))


def swatch(rgb):
    """A small one-colour JPEG (sRGB 0..1 input)."""
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), tuple(int(round(float(c) * 255)) for c in rgb[:3])).save(buf, "JPEG", quality=95)
    return buf.getvalue()


def cell_glb(blds, to_local, batch=True, vertex_shade=True, unlit=True):
    """One GLB holding the buildings of a cell, one node per building. to_local maps (n,3) projected -> z-up local."""
    g = G.GLB()
    for i, b in enumerate(blds):
        prims = []
        for p in b["prims"]:
            pos = yup(to_local(p["tri"].reshape(-1, 3)))
            uv = p["uv"].reshape(-1, 2) if p.get("image") else None
            col = None
            if vertex_shade and p.get("shade") is not None:
                s = p["shade"].reshape(-1)
                col = np.c_[s, s, s]
            image = p.get("image")
            if not unlit:  # the SLPK converter wants one attribute layout and one texture for every mesh
                if image is None:
                    image, uv = swatch(p["color"]), np.full((len(pos), 2), 0.5)
                if col is None:
                    col = np.ones((len(pos), 3))
            bid = np.full(len(pos), i, np.float32) if batch else None
            parts = G.weld(pos, uv, col, None if bid is None else bid[:, None])
            pos_, uv_, col_, bid_, idx = parts
            t = idx.reshape(-1, 3)  # drop slivers: a zero-area triangle has no normal and stops the SLPK converter
            area = 0.5 * np.linalg.norm(np.cross(pos_[t[:, 1]] - pos_[t[:, 0]], pos_[t[:, 2]] - pos_[t[:, 0]]), axis=1)
            idx = t[area > 1e-4].ravel()
            if not len(idx):
                continue
            if image is not None:
                tex = g.image(image, "image/jpeg", repeat=p.get("repeat", False))
                if p.get("repeat"):
                    g.samplers[-1]["wrapT"] = 33071  # repeat across, clamp up and down
                mat = g.material(tex, name=f"{p['kind']}_{b['pid'][:8]}", unlit=unlit)
            else:
                mat = g.material(None, color=(*p["color"], 1), name=f"{p['kind']}_flat", unlit=unlit)
            prims.append(dict(pos=pos_, uv=uv_, col=col_, idx=idx, mat=mat,
                              batch=None if bid_ is None else bid_.ravel()))
        g.mesh(prims, name=b["pid"], extras=dict(parent_id=b["pid"], **{k: b["meta"][k] for k in ("type", "floors", "eave_m", "height_m")}))
    if not unlit:  # plain PBR copy for the SLPK converter, which also takes no explicit texture filtering
        for s in g.samplers:
            s.pop("magFilter", None)
            s.pop("minFilter", None)
    return g.to_bytes()


def _split_repeats(pos, uv, col):
    """Cut a texture-repeating triangle soup at whole numbers of u, so each piece maps into one copy of the
    image (u in 0..1). v is clamped to 0..1, as the wall sampler clamps up and down."""
    P, U, C = [], [], []
    for t in range(len(pos) // 3):
        p, u, c = pos[3 * t:3 * t + 3], uv[3 * t:3 * t + 3], col[3 * t:3 * t + 3]
        lo, hi = np.floor(u[:, 0].min()), np.ceil(u[:, 0].max())
        if hi - lo <= 1:
            P.append(p); U.append(u - [lo, 0]); C.append(c)
            continue
        poly = [np.r_[p[k], u[k], c[k]] for k in range(3)]
        for k in np.arange(lo, hi):
            piece = poly
            for edge, keep in ((k, lambda x, e: x >= e), (k + 1, lambda x, e: x <= e)):
                out = []
                for a, b in zip(piece, piece[1:] + piece[:1]):
                    ia, ib = keep(a[3], edge), keep(b[3], edge)
                    if ia:
                        out.append(a)
                    if ia != ib:
                        f = (edge - a[3]) / (b[3] - a[3])
                        out.append(a + f * (b - a))
                piece = out
                if len(piece) < 3:
                    break
            for m in range(1, len(piece) - 1):
                tri = np.array([piece[0], piece[m], piece[m + 1]])
                P.append(tri[:, :3]); U.append(tri[:, 3:5] - [k, 0]); C.append(tri[:, 5:])
    if not P:
        return pos[:0], uv[:0], col[:0]
    return np.concatenate(P), np.concatenate(U), np.concatenate(C)


def slpk_cell_glb(blds, to_local, atlas_px=4096):
    """The cell as ONE mesh with ONE texture atlas, for the SLPK converter (it caps a package at 1,000 mesh
    primitives, and a tile has several thousand). Plain PBR, vertex shading, _BATCHID per building."""
    from PIL import Image
    items, keyof = [], {}
    for i, b in enumerate(blds):
        for p in b["prims"]:
            pos = yup(to_local(p["tri"].reshape(-1, 3)))
            s = p.get("shade")
            col = np.repeat(s.reshape(-1, 1), 3, 1) if s is not None else np.ones((len(pos), 3))
            image = p.get("image")
            if image is None:
                image, uv = swatch(p["color"]), np.full((len(pos), 2), 0.5)
            else:
                uv = p["uv"].reshape(-1, 2).astype(float)
            if p.get("repeat"):
                pos, uv, col = _split_repeats(pos, uv, col)
            uv = np.clip(uv, 0, 1)
            k = keyof.setdefault(hashlib.md5(image).hexdigest(), len(keyof))
            items.append((i, k, image, pos, uv, col))
    imgs = {}
    for _, k, data, *_ in items:
        if k not in imgs:
            imgs[k] = Image.open(io.BytesIO(data)).convert("RGB")
    area = sum(im.size[0] * im.size[1] for im in imgs.values())
    scale = min(1.0, (0.7 * atlas_px ** 2 / max(area, 1)) ** 0.5)
    while True:  # shelf packing, shrinking until everything fits
        pad, x, y, row, place, ok = 2, 0, 0, 0, {}, True
        order = sorted(imgs, key=lambda k: -imgs[k].size[1])
        for k in order:
            w = max(2, int(imgs[k].size[0] * scale)); h = max(2, int(imgs[k].size[1] * scale))
            if x + w + 2 * pad > atlas_px:
                x, y, row = 0, y + row, 0
            if y + h + 2 * pad > atlas_px:
                ok = False
                break
            place[k] = (x + pad, y + pad, w, h)
            x += w + 2 * pad; row = max(row, h + 2 * pad)
        if ok:
            break
        scale *= 0.9
    H = int(2 ** np.ceil(np.log2(max(y + row, 4))))
    atlas = Image.new("RGB", (atlas_px, H))
    for k, (x0, y0, w, h) in place.items():
        im = imgs[k].resize((w, h), Image.BILINEAR)
        big = Image.new("RGB", (w + 2 * pad, h + 2 * pad))  # edge pixels repeated into the padding
        a = np.asarray(im)
        big.paste(Image.fromarray(np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge")), (0, 0))
        atlas.paste(big, (x0 - pad, y0 - pad))
    P, U, C, B = [], [], [], []
    for i, k, _, pos, uv, col in items:
        x0, y0, w, h = place[k]
        U.append(np.c_[(x0 + 0.5 + uv[:, 0] * (w - 1)) / atlas_px, (y0 + 0.5 + uv[:, 1] * (h - 1)) / H])
        P.append(pos); C.append(col); B.append(np.full(len(pos), i, np.float32))
    pos, uv, col, bid = map(np.concatenate, (P, U, C, B))
    pos_, uv_, col_, bid_, idx = G.weld(pos, uv, col, bid[:, None])
    t = idx.reshape(-1, 3)
    q = pos_.astype(np.float32)[t]  # judged as stored (float32): slivers stop the converter's Draco check
    area_t = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
    edge = np.min([np.linalg.norm(q[:, a] - q[:, b], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 0)
    idx = t[(area_t > 1e-3) & (edge > 0.005)].ravel()
    g = G.GLB()
    buf = io.BytesIO(); atlas.save(buf, "JPEG", quality=88)
    tex = g.image(buf.getvalue(), "image/jpeg")
    for sm in g.samplers:
        sm.pop("magFilter", None); sm.pop("minFilter", None)
    mat = g.material(tex, name="atlas", unlit=False)
    g.mesh([dict(pos=pos_, uv=uv_, col=col_, idx=idx, mat=mat, batch=bid_.ravel())], name="cell")
    return g.to_bytes()


def batch_table(blds):
    m = [b["meta"] for b in blds]
    return dict(parent_id=[b["pid"] for b in blds], type=[x["type"] for x in m], geometry=[x["geometry"] for x in m],
                source=[x["source"] for x in m], floors=[x["floors"] for x in m], eave_m=[x["eave_m"] for x in m],
                height_m=[x["height_m"] for x in m], wall_rgb=[hexrgb(x["wall_rgb"]) for x in m],
                roof_rgb=[hexrgb(x["roof_rgb"]) for x in m], material=[x["material"] for x in m])


def enu_box(pts, pad=1.0):
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    c, h = (lo + hi) / 2, (hi - lo) / 2
    return [*c.tolist(), h[0], 0, 0, 0, h[1], 0, 0, 0, h[2]], lo, hi


def write_3dtiles(painted, frame, out, box, cell_size=250.0, name="buildings", meta=None, unlit=True):
    """3D Tiles 1.0: root (no content, ADD refinement) -> one b3dm per cell. Returns the tileset path.
    unlit=False writes the single-mesh, texture-atlas copy that the SLPK converter reads."""
    out = Path(out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    children, allpts = [], []
    for (i, j), blds in cells(painted, box, cell_size).items():
        glb = cell_glb(blds, frame.enu) if unlit else slpk_cell_glb(blds, frame.enu)
        data = G.b3dm(glb, len(blds), batch_table(blds))
        uri = f"tiles/{name}_{i}_{j}.b3dm"
        (out / uri).write_bytes(data)
        pts = np.concatenate([frame.enu(p["tri"].reshape(-1, 3)) for b in blds for p in b["prims"]])
        bv, lo, hi = enu_box(pts)
        allpts += [lo, hi]
        children.append(dict(boundingVolume=dict(box=bv), geometricError=0.0, content=dict(uri=uri),
                             extras=dict(buildings=len(blds))))
    bv, _, _ = enu_box(np.array(allpts), 0)
    ts = dict(asset=dict(version="1.0", generator="eavesdrip paint", extras=meta or {}),
              properties={"height_m": dict(minimum=0, maximum=float(max(b["meta"]["height_m"] for b in painted)))},
              geometricError=500.0,
              root=dict(transform=frame.transform(), boundingVolume=dict(box=bv), geometricError=150.0, refine="ADD",
                        children=children))
    path = out / "tileset.json"
    path.write_text(json.dumps(ts, indent=1))
    return path


def write_3tz(folder, dest):
    """Pack a tileset folder as a 3D Tiles archive (.3tz): a ZIP with tileset.json at the root and the
    '@3dtilesIndex1@' entry last (MD5 of each path + offset of its local header, sorted by hash)."""
    folder, dest = Path(folder), Path(dest)
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix != ".3tz" and p.name != "index.html")
    offsets = {}
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in files:
            arc = p.relative_to(folder).as_posix()
            offsets[arc] = z.fp.tell()
            z.write(p, arc, compress_type=zipfile.ZIP_STORED if p.suffix in (".b3dm", ".glb", ".jpg") else zipfile.ZIP_DEFLATED)
        entries = []
        for arc, off in offsets.items():
            h = hashlib.md5(arc.encode()).digest()
            entries.append((struct.unpack("<QQ", h), h, off))
        # sorted as 3d-tiles-tools does: first 64-bit word of the hash, then the second (little-endian)
        entries.sort(key=lambda e: e[0])
        index = b"".join(h + struct.pack("<Q", off) for _, h, off in entries)
        z.writestr(zipfile.ZipInfo("@3dtilesIndex1@"), index, compress_type=zipfile.ZIP_STORED)
    return dest


def write_multipatch(painted, path, epsg_wkt=None):
    """MultiPatch shapefile, one feature per building (triangle fans of 3, the eavesdrip layout), with the
    measured colours as attributes. Geometry only: shapefiles cannot carry textures."""
    path = Path(path)
    with shapefile.Writer(str(path), shapeType=shapefile.MULTIPATCH) as w:
        w.field("PARENT_ID", "C", 40)
        w.field("TYPE", "C", 8)
        w.field("GEOMETRY", "C", 8)
        w.field("SOURCE", "C", 12)
        w.field("FLOORS", "N", 3, 0)
        w.field("EAVE_M", "F", 8, 2)
        w.field("HEIGHT_M", "F", 8, 2)
        for k in ("WALL", "ROOF", "GLASS"):
            w.field(f"{k}_HEX", "C", 7)
            for c in "RGB":
                w.field(f"{k}_{c}", "N", 3, 0)
        w.field("MATERIAL", "C", 10)
        for b in painted:
            tri = np.concatenate([p["tri"] for p in b["prims"]])
            w.multipatch([t.tolist() for t in tri], partTypes=[shapefile.TRIANGLE_FAN] * len(tri))
            m = b["meta"]
            vals = []
            for k in ("wall_rgb", "roof_rgb", "glass_rgb"):
                vals += [hexrgb(m[k]), *m[k]]
            w.record(b["pid"], m["type"], m["geometry"], m["source"], m["floors"], m["eave_m"], m["height_m"], *vals, m["material"])
    if epsg_wkt:
        path.with_suffix(".prj").write_text(epsg_wkt)
    return path


def write_arcgis_glb(painted, frame, out, box, cell_size=250.0, name="buildings"):
    """Per-cell GLB in projected-grid coordinates around the tile centre (y up), plus a PointZ layer that
    places each file, for ArcGIS Pro's Import 3D Files (one root node per building = one feature)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for (i, j), blds in cells(painted, box, cell_size).items():
        fn = f"{name}_{i}_{j}.glb"
        (out / fn).write_bytes(cell_glb(blds, frame.grid, batch=False, vertex_shade=False))
        names.append(fn)
    with shapefile.Writer(str(out / "placement"), shapeType=shapefile.POINTZ) as w:
        w.field("FILE", "C", 80)
        for fn in names:
            w.pointz(frame.x0, frame.y0, 0.0)
            w.record(fn)
    return names
