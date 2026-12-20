// node ground_tiles.mjs <delivery>: ground.glb -> ground.json + ground/*.glb, a geometry-only quadtree.
//
// The viewers drape the MassGIS 2025 ortho service on the ground. Cesium picks ONE imagery level per
// glTF primitive, the level whose single tile spans the primitive, so a 1.6 km ground gets ~6 m
// pixels. Here the ground is cut into primitives small enough for the service's finest level
// (25 m -> level 20, ~0.11 m here) at the leaves, with coarser, resampled levels above them that
// Cesium swaps out (REPLACE) as the camera comes close. No imagery is processed locally.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Document, NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS, KHRMaterialsUnlit} from '@gltf-transform/extensions';
import {draco} from '@gltf-transform/functions';
import draco3d from 'draco3d';

export const LEAF = 28;  // m; a primitive this wide or less gets web mercator level >= 20 at 42.4 N
const SPLIT = 4;         // primitives per node side
const COARSE = 16;       // grid cells per primitive side on resampled levels
const RES = 1;           // m; height raster for resampling

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({
  'draco3d.encoder': await draco3d.createEncoderModule(),
  'draco3d.decoder': await draco3d.createDecoderModule(),
});

function raster(P, I, x0, z0, n) {
  // Heights of the triangulated ground on an n x n grid of RES cells (NaN outside it).
  const h = new Float32Array(n * n).fill(NaN);
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    const ax = P[a], az = P[a + 2], bx = P[b], bz = P[b + 2], cx = P[c], cz = P[c + 2];
    const d = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
    if (Math.abs(d) < 1e-12) continue;
    const i0 = Math.max(0, Math.ceil((Math.min(ax, bx, cx) - x0) / RES - 0.5));
    const i1 = Math.min(n - 1, Math.floor((Math.max(ax, bx, cx) - x0) / RES - 0.5));
    const j0 = Math.max(0, Math.ceil((Math.min(az, bz, cz) - z0) / RES - 0.5));
    const j1 = Math.min(n - 1, Math.floor((Math.max(az, bz, cz) - z0) / RES - 0.5));
    for (let j = j0; j <= j1; j++) {
      const z = z0 + (j + 0.5) * RES;
      for (let i = i0; i <= i1; i++) {
        const x = x0 + (i + 0.5) * RES;
        const l1 = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / d;
        const l2 = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / d;
        const l3 = 1 - l1 - l2;
        if (l1 < -1e-9 || l2 < -1e-9 || l3 < -1e-9) continue;
        h[j * n + i] = l1 * P[a + 1] + l2 * P[b + 1] + l3 * P[c + 1];
      }
    }
  }
  return h;
}

function sample(h, n, x0, z0, x, z) {
  // Bilinear; NaN if any neighbour is outside the ground.
  const fx = Math.min(Math.max((x - x0) / RES - 0.5, 0), n - 1.000001);
  const fz = Math.min(Math.max((z - z0) / RES - 0.5, 0), n - 1.000001);
  const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j;
  const q = (ii, jj) => h[jj * n + ii];
  return (q(i, j) * (1 - u) + q(i + 1, j) * u) * (1 - v) + (q(i, j + 1) * (1 - u) + q(i + 1, j + 1) * u) * v;
}

function grid(h, n, x0, z0, ax, az, size) {
  // A COARSE x COARSE triangulated patch over [ax, ax+size] x [az, az+size]; drops cells off the ground.
  const m = COARSE + 1, pos = new Float32Array(m * m * 3), idx = [];
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
    const x = ax + (i * size) / COARSE, z = az + (j * size) / COARSE, k = (j * m + i) * 3;
    pos[k] = x; pos[k + 1] = sample(h, n, x0, z0, x, z); pos[k + 2] = z;
  }
  const ok = (v) => Number.isFinite(pos[v * 3 + 1]);
  for (let j = 0; j < COARSE; j++) for (let i = 0; i < COARSE; i++) {
    const a = j * m + i, b = a + 1, c = a + m, d = c + 1;  // same winding as preview.ground
    if (ok(a) && ok(b) && ok(c) && ok(d)) idx.push(a, c, b, b, c, d);
  }
  return compact(pos, idx);
}

function compact(pos, idx) {
  if (!idx.length) return null;
  const map = new Map(), out = [], I = new Uint32Array(idx.length);
  idx.forEach((v, t) => {
    if (!map.has(v)) { map.set(v, map.size); out.push(pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]); }
    I[t] = map.get(v);
  });
  return {pos: new Float32Array(out), idx: I};
}

async function glb(prims, file) {
  const doc = new Document(), buffer = doc.createBuffer();
  const unlit = doc.createExtension(KHRMaterialsUnlit);
  const mat = doc.createMaterial('ground').setBaseColorFactor([0.62, 0.62, 0.6, 1]).setExtension('KHR_materials_unlit', unlit.createUnlit());
  const mesh = doc.createMesh('ground');
  for (const p of prims) {
    const a = doc.createAccessor().setType('VEC3').setArray(p.pos).setBuffer(buffer);
    const i = doc.createAccessor().setType('SCALAR').setArray(p.idx).setBuffer(buffer);
    mesh.addPrimitive(doc.createPrimitive().setAttribute('POSITION', a).setIndices(i).setMaterial(mat));
  }
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  await doc.transform(draco({quantizePosition: 18, quantizationVolume: 'scene'}));
  const bytes = await io.writeBinary(doc);
  await fs.writeFile(file, bytes);
  return bytes.length;
}

export async function groundTiles(dir) {
  const src = await io.read(path.join(dir, 'ground.glb'));
  const prim = src.getRoot().listMeshes()[0].listPrimitives()[0];
  const P = prim.getAttribute('POSITION').getArray(), I = prim.getIndices().getArray();
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let v = 0; v < P.length; v += 3) {
    x0 = Math.min(x0, P[v]); x1 = Math.max(x1, P[v]); z0 = Math.min(z0, P[v + 2]); z1 = Math.max(z1, P[v + 2]);
  }
  const side = Math.max(x1 - x0, z1 - z0);
  const depth = Math.max(0, Math.ceil(Math.log2(side / (SPLIT * LEAF))));
  const n = Math.ceil(side / RES) + 1, h = raster(P, I, x0, z0, n);
  const out = path.join(dir, 'ground');
  await fs.rm(out, {recursive: true, force: true});
  await fs.mkdir(out);

  // Leaves keep the source triangles, each placed by its centroid, so they meet the buildings exactly.
  const cells = SPLIT << depth, leafSize = side / cells, buckets = new Map();
  for (let t = 0; t < I.length; t += 3) {
    let cx = 0, cz = 0;
    for (let k = 0; k < 3; k++) { cx += P[I[t + k] * 3]; cz += P[I[t + k] * 3 + 2]; }
    const i = Math.min(cells - 1, Math.floor((cx / 3 - x0) / leafSize));
    const j = Math.min(cells - 1, Math.floor((cz / 3 - z0) / leafSize));
    const key = j * cells + i;
    if (!buckets.has(key)) buckets.set(key, []);
    buckets.get(key).push(I[t], I[t + 1], I[t + 2]);
  }

  let bytes = 0, files = 0;
  async function node(level, i, j) {
    // Node (level, i, j) covers 2^-level of the side; its content holds SPLIT x SPLIT primitives.
    const size = side / (1 << level), prim = size / SPLIT, ax = x0 + i * size, az = z0 + j * size;
    const prims = [];
    for (let b = 0; b < SPLIT; b++) for (let a = 0; a < SPLIT; a++) {
      let p;
      if (level === depth) {
        const ci = i * SPLIT + a, cj = j * SPLIT + b, tris = buckets.get(cj * cells + ci);
        p = tris && compact(P, tris);
      } else p = grid(h, n, x0, z0, ax + a * prim, az + b * prim, prim);
      if (p) prims.push(p);
    }
    const children = [];
    if (level < depth) for (const [di, dj] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
      const c = await node(level + 1, 2 * i + di, 2 * j + dj);
      if (c) children.push(c);
    }
    if (!prims.length && !children.length) return null;
    // Box in the tile's z-up frame: glTF (x, y, z) is (east, up, -north).
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const p of prims) for (let v = 0; v < p.pos.length; v += 3) {
      const e = [p.pos[v], -p.pos[v + 2], p.pos[v + 1]];
      for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], e[k]); hi[k] = Math.max(hi[k], e[k]); }
    }
    for (const c of children) {
      const [cx, cy, cz, hx, , , , hy, , , , hz] = c.boundingVolume.box;
      lo = [Math.min(lo[0], cx - hx), Math.min(lo[1], cy - hy), Math.min(lo[2], cz - hz)];
      hi = [Math.max(hi[0], cx + hx), Math.max(hi[1], cy + hy), Math.max(hi[2], cz + hz)];
    }
    const half = hi.map((v, k) => Math.max((v - lo[k]) / 2, 0.5));
    const tile = {
      boundingVolume: {box: [...hi.map((v, k) => (v + lo[k]) / 2), half[0], 0, 0, 0, half[1], 0, 0, 0, half[2]]},
      // Imagery texels here are about prim/256; refine once they pass ~1 pixel at the viewers' SSE 16.
      geometricError: level === depth ? 0 : prim / 16,
      refine: 'REPLACE',
    };
    if (prims.length) {
      const name = `${level}_${i}_${j}.glb`;
      bytes += await glb(prims, path.join(out, name)); files++;
      tile.content = {uri: `ground/${name}`};
    }
    if (children.length) tile.children = children;
    return tile;
  }

  const root = await node(0, 0, 0);
  const tileset = JSON.parse(await fs.readFile(path.join(dir, 'tileset.json'), 'utf8'));
  root.transform = tileset.root.transform;
  // Cesium skips a tileset whose top-level error projects under its threshold: keep it large.
  const doc = {asset: {version: '1.1'}, geometricError: 1000, root};
  await fs.writeFile(path.join(dir, 'ground.json'), JSON.stringify(doc));
  return {depth, files, bytes, leaf: leafSize};
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  for (const dir of process.argv.slice(2)) {
    const t = Date.now(), r = await groundTiles(dir);
    console.log(`${dir}: depth ${r.depth}, ${r.files} files, ${(r.bytes / 1e6).toFixed(1)} MB, leaf primitives ${r.leaf.toFixed(1)} m, ${((Date.now() - t) / 1000).toFixed(1)} s`);
  }
}
