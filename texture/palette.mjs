// Make every building primitive textured, so QGIS and ArcGIS Pro show the same colours as Cesium.
//
// usage: node texture/palette.mjs FILE_OR_DIR ...   (rewrites the GLBs in place)
//
// pack.mjs writes unlit materials (KHR_materials_unlit) and, where no photo texture exists, colour as a
// baseColorFactor (dark roofs) or per-vertex COLOR_0 (the overview level), without normals. Cesium honours
// unlit; QGIS does not: it lights those primitives and, with no normals, draws them black, while textured
// primitives it draws unlit. Here each untextured primitive gets a tiny palette texture (one texel per
// distinct colour, nearest filtering) and texture coordinates at its texel, and loses COLOR_0, so all
// clients agree. Textured primitives (walls, roofs from the photos) are left alone.
import fs from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import {pathToFileURL} from 'node:url';
import {NodeIO, TextureInfo} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {draco} from '@gltf-transform/functions';
import draco3d from 'draco3d';

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({
  'draco3d.encoder': await draco3d.createEncoderModule(),
  'draco3d.decoder': await draco3d.createDecoderModule(),
});

const CRC = new Int32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c;
});
const crc32 = (buf) => {
  let c = -1;
  for (const b of buf) c = CRC[(c ^ b) & 255] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
};
function png(w, h, rgba) {
  const chunk = (type, data) => {
    const t = Buffer.concat([Buffer.from(type), data]);
    const out = Buffer.alloc(12 + data.length);
    out.writeUInt32BE(data.length, 0);
    t.copy(out, 4);
    out.writeUInt32BE(crc32(t), 8 + data.length);
    return out;
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; ihdr[9] = 6; // 8-bit RGBA
  const raw = Buffer.alloc(h * (1 + 4 * w));
  for (let y = 0; y < h; y++) Buffer.from(rgba.buffer, y * 4 * w, 4 * w).copy(raw, y * (1 + 4 * w) + 1);
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', ihdr),
    chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
}
const pow2 = (n) => 2 ** Math.ceil(Math.log2(Math.max(n, 1)));

function colours(prim, factor) {
  // One RGBA byte colour per vertex: COLOR_0 times the material factor, or the factor alone.
  const pos = prim.getAttribute('POSITION');
  const col = prim.getAttribute('COLOR_0');
  const n = pos.getCount(), out = new Uint8Array(4 * n), e = [];
  for (let i = 0; i < n; i++) {
    const c = col ? col.getElement(i, e) : [1, 1, 1, 1];
    for (let k = 0; k < 4; k++) {
      const v = (k < c.length ? c[k] : 1) * factor[k]; // getElement returns normalized floats
      out[4 * i + k] = Math.max(0, Math.min(255, Math.round(v * 255)));
    }
  }
  return out;
}

async function convert(file) {
  const doc = await io.read(file);
  const root = doc.getRoot();
  let changed = 0;
  for (const mesh of root.listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const mat = prim.getMaterial();
      if (!mat || mat.getBaseColorTexture()) continue;
      const vc = colours(prim, mat.getBaseColorFactor());
      const n = vc.length / 4;
      // Distinct colours (5 bits a channel if there are too many for a small texture).
      let shift = 0, keys, uniq;
      do {
        keys = new Uint32Array(n);
        uniq = new Map();
        for (let i = 0; i < n; i++) {
          const k = ((vc[4 * i] >> shift) << 24 | (vc[4 * i + 1] >> shift) << 16 | (vc[4 * i + 2] >> shift) << 8
            | vc[4 * i + 3]) >>> 0;
          keys[i] = k;
          if (!uniq.has(k)) uniq.set(k, uniq.size);
        }
        shift++;
      } while (uniq.size > 4096 && shift < 4);
      const w = Math.min(pow2(uniq.size), 64), h = pow2(Math.ceil(uniq.size / w));
      const tex = new Uint8Array(4 * w * h);
      const first = new Map();
      for (let i = 0; i < n; i++) if (!first.has(keys[i])) first.set(keys[i], i);
      for (const [k, j] of uniq) tex.set(vc.subarray(4 * first.get(k), 4 * first.get(k) + 4), 4 * j);
      const uv = new Float32Array(2 * n);
      for (let i = 0; i < n; i++) {
        const j = uniq.get(keys[i]);
        uv[2 * i] = ((j % w) + 0.5) / w;
        uv[2 * i + 1] = (Math.floor(j / w) + 0.5) / h;
      }
      const texture = doc.createTexture('palette').setImage(png(w, h, tex)).setMimeType('image/png');
      const m = mat.clone().setBaseColorFactor([1, 1, 1, 1]).setBaseColorTexture(texture);
      m.getBaseColorTextureInfo().setMagFilter(TextureInfo.MagFilter.NEAREST)
        .setMinFilter(TextureInfo.MinFilter.NEAREST).setWrapS(TextureInfo.WrapMode.CLAMP_TO_EDGE)
        .setWrapT(TextureInfo.WrapMode.CLAMP_TO_EDGE);
      // Only the colours in use decide blending: the pow2 padding texels stay transparent.
      if (vc.some((v, i) => i % 4 === 3 && v < 255)) m.setAlphaMode('BLEND');
      const buffer = prim.getAttribute('POSITION').getBuffer();
      prim.setAttribute('TEXCOORD_0', doc.createAccessor().setType('VEC2').setArray(uv).setBuffer(buffer));
      if (prim.getAttribute('COLOR_0')) prim.setAttribute('COLOR_0', null);
      prim.setMaterial(m);
      changed++;
    }
  }
  if (!changed) return 0;
  for (const m of root.listMaterials()) if (!m.listParents().some((p) => p !== root)) m.dispose();
  await doc.transform(draco({quantizePosition: 18, quantizeTexcoord: 16, quantizationVolume: 'scene'}));
  await io.write(file, doc);
  return changed;
}

export async function palette(targets) {
  const files = [];
  for (const t of targets) {
    const s = await fs.stat(t);
    if (s.isDirectory()) {
      for (const f of await fs.readdir(t)) if (f.endsWith('.glb')) files.push(path.join(t, f));
    } else files.push(t);
  }
  let prims = 0;
  for (const f of files) prims += await convert(f);
  return {files: files.length, prims};
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const r = await palette(process.argv.slice(2));
  console.log(`palette: ${r.prims} primitives in ${r.files} files`);
}
