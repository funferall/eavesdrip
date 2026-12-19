"""Minimal glTF 2.0 / GLB and 3D Tiles 1.0 b3dm writer (unlit materials, textures, vertex colours, batch ids).

No dependencies beyond numpy. Colours are given as seen on screen (sRGB); glTF stores factors and vertex
colours as linear, so they are converted here.
"""
import json, struct, numpy as np

def srgb_to_linear(c):
    c = np.clip(c, 0, 1); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

class GLB:
    def __init__(self):
        self.bin = bytearray(); self.views = []; self.acc = []; self.meshes = []; self.nodes = []
        self.materials = []; self.textures = []; self.images = []; self.samplers = []
    def _view(self, data, target=None):
        while len(self.bin) % 4: self.bin += b"\0"
        v = dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data))
        if target: v["target"] = target
        self.bin += data; self.views.append(v); return len(self.views) - 1
    def _accessor(self, arr, comp, typ, target, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        a = dict(bufferView=self._view(arr.tobytes(), target), componentType=comp, count=len(arr), type=typ)
        if normalized: a["normalized"] = True
        if minmax: a["min"] = arr.min(0).tolist(); a["max"] = arr.max(0).tolist()
        self.acc.append(a); return len(self.acc) - 1
    def image(self, data, mime="image/jpeg", repeat=False):
        self.images.append(dict(bufferView=self._view(data), mimeType=mime))
        s = dict(magFilter=9729, minFilter=9987, wrapS=10497 if repeat else 33071, wrapT=10497 if repeat else 33071)
        self.samplers.append(s)
        self.textures.append(dict(source=len(self.images) - 1, sampler=len(self.samplers) - 1)); return len(self.textures) - 1
    def material(self, tex=None, color=(1, 1, 1, 1), name=None, unlit=True, double=False):
        # colours are given as seen on screen (sRGB); glTF stores factors and vertex colours as linear
        pbr = dict(baseColorFactor=[float(c) for c in srgb_to_linear(np.asarray(color[:3]))] + [float(color[3])], metallicFactor=0.0, roughnessFactor=1.0)
        if tex is not None: pbr["baseColorTexture"] = dict(index=tex)
        m = dict(pbrMetallicRoughness=pbr, doubleSided=double)
        if unlit: m["extensions"] = {"KHR_materials_unlit": {}}
        if name: m["name"] = name
        self.materials.append(m); return len(self.materials) - 1
    def mesh(self, prims, name=None, extras=None):
        P = []
        for p in prims:
            at = {"POSITION": self._accessor(p["pos"].astype(np.float32), 5126, "VEC3", 34962, True)}
            if p.get("uv") is not None: at["TEXCOORD_0"] = self._accessor(p["uv"].astype(np.float32), 5126, "VEC2", 34962)
            if p.get("batch") is not None:  # 3D Tiles 1.0 feature id per vertex
                at["_BATCHID"] = self._accessor(np.asarray(p["batch"], np.float32).reshape(-1, 1), 5126, "SCALAR", 34962)
            if p.get("col") is not None:
                c = np.clip(srgb_to_linear(np.asarray(p["col"], float)[:, :3]) * 65535 + 0.5, 0, 65535).astype(np.uint16)
                c = np.c_[c, np.full(len(c), 65535, np.uint16)]
                at["COLOR_0"] = self._accessor(c, 5123, "VEC4", 34962, normalized=True)
            q = dict(attributes=at, material=p["mat"], mode=p.get("mode", 4))
            if p.get("idx") is not None: q["indices"] = self._accessor(p["idx"].astype(np.uint32), 5125, "SCALAR", 34963)
            P.append(q)
        self.meshes.append(dict(primitives=P, **({"name": name} if name else {})))
        n = dict(mesh=len(self.meshes) - 1)
        if name: n["name"] = name
        if extras: n["extras"] = extras
        self.nodes.append(n)
    def write(self, path):
        with open(path, "wb") as f:
            f.write(self.to_bytes())

    def to_bytes(self):
        ext = ["KHR_materials_unlit"] if any("extensions" in m for m in self.materials) else []
        g = dict(asset=dict(version="2.0", generator="eavesdrip paint"), scene=0,
                 scenes=[dict(nodes=list(range(len(self.nodes))))], nodes=self.nodes, meshes=self.meshes,
                 accessors=self.acc, bufferViews=self.views, buffers=[dict(byteLength=len(self.bin))])
        for k in ("materials", "textures", "images", "samplers"):
            if getattr(self, k): g[k] = getattr(self, k)
        if ext: g["extensionsUsed"] = ext
        js = json.dumps(g, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
        bn = bytes(self.bin) + b"\0" * (-len(self.bin) % 4)
        return (struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bn))
                + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(bn), 0x004E4942) + bn)

def weld(pos, *attrs):
    """Merge identical vertices (pos + attributes) of a triangle soup -> (unique arrays..., indices)."""
    key = np.concatenate([np.round(pos * 1000)] + [np.round(np.asarray(a) * 1e5) for a in attrs if a is not None], 1)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return [pos[first]] + [None if a is None else np.asarray(a)[first] for a in attrs] + [inv.ravel().astype(np.uint32)]

def b3dm(glb_bytes, batch_length, batch_table):
    """Wrap a GLB as a 3D Tiles 1.0 Batched 3D Model (read by CesiumJS and ArcGIS Pro). batch_table: name -> list."""
    head = 28  # each section must start on an 8-byte boundary of the whole tile
    ft = json.dumps({"BATCH_LENGTH": int(batch_length)}, separators=(",", ":")).encode()
    ft += b" " * (-(head + len(ft)) % 8)
    bt = json.dumps(batch_table, separators=(",", ":"), allow_nan=False).encode()
    bt += b" " * (-(head + len(ft) + len(bt)) % 8)
    body = glb_bytes + b"\0" * (-len(glb_bytes) % 8)
    total = head + len(ft) + len(bt) + len(body)
    return struct.pack("<4sIIIIII", b"b3dm", 1, total, len(ft), 0, len(bt), 0) + ft + bt + body
