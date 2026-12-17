"""Prepare a one-primitive-per-cell GLB hierarchy for loaders.gl 5 SLPK conversion."""

import io
import json
import shutil
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .gltfw import GLB, weld


def clip(poly, boundary, sign):
    """Clip XYZUV polygon against a vertical texture seam, interpolating XYZ and V."""
    result = []
    for i, b in enumerate(poly):
        a = poly[i - 1]
        da, db = (a[3] - boundary) * sign, (b[3] - boundary) * sign
        if da * db < 0:
            result.append(a + (b - a) * (da / (da - db)))
            result[-1][3] = boundary
        if db >= 0:
            result.append(b)
    return result


def unwrap(tri):
    """A strip repeats in Cesium. Cut at whole bays before putting it in a clamped atlas."""
    u = tri[:, :, 3]
    lo = np.floor(u.min(axis=1)).astype(int)
    hi = np.maximum(lo, np.ceil(u.max(axis=1)).astype(int) - 1)
    simple = tri[lo == hi].copy()
    simple[:, :, 3] -= lo[lo == hi, None]
    pieces = []
    for i in np.where(hi > lo)[0]:
        for j in range(lo[i], hi[i] + 1):
            poly = clip(clip(tri[i], j, 1), j + 1, -1)
            for k in range(2, len(poly)):
                points = np.array([poly[0], poly[k - 1], poly[k]])
                points[:, 3] -= j
                pieces.append(points)
    if pieces:
        return np.concatenate((simple, pieces))
    return simple


def atlas(items):
    """Pack padded images in shelves. Shrink for very dense cells."""
    items.sort(key=lambda pair: -pair[0].height)
    scale = 1.0
    while True:
        x = y = row = 0
        places = []
        for image, tri in items:
            w, h = [max(2, round(d * scale)) for d in image.size]
            if x + w + 4 > 4096:
                y += row
                row = x = 0
            places.append((x, y, w, h))
            row = max(row, h + 4)
            x += w + 4
        if y + row <= 4096:
            break
        scale *= 0.8
    width = max(x + w + 4 for x, y, w, h in places)
    dims = np.array([width, y + row])
    out = Image.new("RGB", tuple(dims))
    chunks = []
    for (image, tri), (x, y, w, h) in zip(items, places):
        pad = np.pad(
            np.asarray(image.resize((w, h), Image.Resampling.LANCZOS)),
            ((2, 2), (2, 2), (0, 0)),
            mode="edge",
        )
        out.paste(Image.fromarray(pad), (x, y))
        tri[:, :, 3:] = (
            np.clip(tri[:, :, 3:], 0, 1) * [w - 1, h - 1] + [x + 2.5, y + 2.5]
        ) / dims
        chunks.append(tri)
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=89)
    return buf.getvalue(), np.concatenate(chunks)


def stage(src, dst):
    """Read only the uncompressed internal GLB layout emitted by gltfw."""
    data = src.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + n])
    blob = memoryview(data)[28 + n :]

    def view(i):
        spec = doc["bufferViews"][i]
        start = spec.get("byteOffset", 0)
        return blob[start : start + spec["byteLength"]]

    def array(i):
        spec = doc["accessors"][i]
        return np.frombuffer(
            view(spec["bufferView"]),
            {5126: "<f4", 5125: "<u4", 5123: "<u2"}[spec["componentType"]],
        ).reshape(spec["count"], -1)

    items = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            attr = prim["attributes"]
            idx = array(prim["indices"]).reshape(-1, 3)
            pos = array(attr["POSITION"]).astype(float)
            if "TEXCOORD_0" in attr:
                pbr = doc["materials"][prim["material"]]["pbrMetallicRoughness"]
                tex = doc["textures"][pbr["baseColorTexture"]["index"]]
                image = Image.open(
                    io.BytesIO(view(doc["images"][tex["source"]]["bufferView"]))
                ).convert("RGB")
                tri = np.c_[pos, array(attr["TEXCOORD_0"])][idx]
                if doc["samplers"][tex["sampler"]]["wrapS"] == 10497:
                    tri = unwrap(tri)
                items.append((image, tri))
            elif "COLOR_0" in attr:
                # Coarse buildings use constant per-triangle colours. A palette texture
                # lets all LODs share a single material profile.
                colors = array(attr["COLOR_0"])[:, :3] / 65535
                palette, inv = np.unique(colors, axis=0, return_inverse=True)
                rgb = to_rgb(palette)
                width = int(np.ceil(np.sqrt(len(rgb))))
                grid = np.zeros((width * width, 3), np.uint8)
                grid[: len(rgb)] = rgb
                image = Image.fromarray(grid.reshape(width, width, 3)).resize(
                    (width * 4, width * 4), Image.Resampling.NEAREST
                )
                uv = (np.c_[inv % width, inv // width] * 4 + 1.5) / (width * 4 - 1)
                items.append((image, np.c_[pos, uv][idx]))
            else:
                factor = doc["materials"][prim["material"]]["pbrMetallicRoughness"][
                    "baseColorFactor"
                ]
                image = Image.new("RGB", (4, 4), tuple(to_rgb(np.array(factor[:3]))))
                items.append((image, np.c_[pos, np.full((len(pos), 2), 0.5)][idx]))
    jpeg, tri = atlas(items)
    xyz = tri[:, :, :3].astype(np.float32)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    vertices = tri[np.linalg.norm(cross, axis=1) > 1e-8].reshape(-1, 5)
    pos, uv, idx = weld(vertices[:, :3], vertices[:, 3:])
    glb = GLB()
    glb.mesh(
        [dict(pos=pos, uv=uv, idx=idx, mat=glb.material(glb.image(jpeg), unlit=False))]
    )
    for sampler in glb.samplers:
        sampler.pop("minFilter")
        sampler.pop("magFilter")
    glb.write(dst)


def to_rgb(linear):
    return np.round(
        np.where(
            linear < 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055
        )
        * 255
    ).astype(np.uint8)


def convert(out):
    dest = out / "buildings.slpk"
    # Invoke Node directly for a local install. This works with Windows npm
    # shims too and avoids routing user-supplied paths through cmd.exe.
    cli = next(
        (
            d
            / "node_modules"
            / "@loaders.gl"
            / "tile-converter"
            / "bin"
            / "converter.js"
            for d in Path(__file__).resolve().parents
            if (
                d
                / "node_modules"
                / "@loaders.gl"
                / "tile-converter"
                / "bin"
                / "converter.js"
            ).is_file()
        ),
        None,
    )
    if cli is None:
        raise FileNotFoundError(
            "Install Node dependencies with npm install --prefix texture"
        )
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        directory = Path(tmp)
        for src in sorted(out.glob("*.glb")):
            if src.name != "ground.glb":
                stage(src, directory / src.name)
        source = directory / "tileset.json"
        shutil.copyfile(out / source.name, source)
        command = [
            "node",
            cli,
            "convert",
            source,
            "--source-crs",
            "EPSG:4978",
            "--all-contents",
            "--preserve-hierarchy",
            "--slpk-lod-threshold",
            "65536",
            "--generate-normals",
            # Lossless I3S Draco rejects some real wall strips in loaders.gl 5.0.10.
            "--no-draco",
            "--max-input-bytes",
            "268435456",
            "--max-output-bytes",
            "536870912",
            "--max-meshes",
            "1000",
            "--output-format",
            "slpk",
            "--output",
            dest,
            "--name",
            "Buildings",
        ]
        raw = subprocess.check_output(command, text=True)
        report = json.loads(raw)
        if report["report"]["inputResources"] != report["report"]["outputResources"]:
            raise ValueError("Partial scene layer conversion")
        (out / "conversion.json").write_text(
            json.dumps({key: report[key] for key in ("converter", "report")}, indent=2)
        )
    with zipfile.ZipFile(dest) as z:
        if z.testzip() or not any("3dSceneLayer.json" in n for n in z.namelist()):
            raise ValueError("Invalid SLPK")
