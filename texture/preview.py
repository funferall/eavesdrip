"""Optional ortho-draped DEM for local Cesium inspection, separate from building data."""

import io
import json

import numpy as np
import rasterio
from PIL import Image
from pyproj import CRS
from scipy.ndimage import distance_transform_edt

from .gltfw import GLB


def adaptive(terrain):
    """Full resolution beside foundations, sparse elsewhere. Share block edges."""
    from scipy.spatial import Delaunay

    keep = terrain.touched.copy()
    h, w = keep.shape
    keep[::8, ::8] = True
    block = 384
    keep[::block, :] = keep[-1, :] = True
    keep[:, ::block] = keep[:, -1] = True
    row, col = np.nonzero(keep)
    index = np.empty(keep.shape, dtype=np.int32)
    index[row, col] = np.arange(len(row))
    triangles = []
    for y in range(0, h - 1, block):
        for x in range(0, w - 1, block):
            r, c = np.nonzero(keep[y : y + block + 1, x : x + block + 1])
            # Shear only for triangulation to break cocircular ties toward
            # the same NE-SW diagonal used in Terrain.sample. Flip Y for winding.
            faces = Delaunay(np.c_[c + 0.0001 * r, -r]).simplices
            triangles.append(index[y + r, x + c][faces])
    xy = terrain.origin + np.c_[col, row] * terrain.step
    return xy, row, col, np.concatenate(triangles).ravel()


def ground(scene, dem, path, crs):
    if scene.terrain is not None:
        xy, row, col, idx = adaptive(scene.terrain)
        z = scene.terrain.z
    else:
        with rasterio.open(dem) as src:
            grid_crs = CRS(src.crs)
            if grid_crs.is_compound:
                grid_crs = grid_crs.sub_crs_list[0]
            if not grid_crs.equals(crs, ignore_axis_order=True):
                raise ValueError("DEM and mesh CRS differ")
            bounds = src.bounds
            rows, cols = min(400, src.height), min(400, src.width)
            z = src.read(
                1,
                out_shape=(rows, cols),
                masked=True,
                resampling=rasterio.enums.Resampling.bilinear,
            ).filled(np.nan)
        row, col = np.indices(z.shape).reshape(2, -1)
        xy = np.c_[
            bounds.left + (col + 0.5) * (bounds.right - bounds.left) / cols,
            bounds.top - (row + 0.5) * (bounds.top - bounds.bottom) / rows,
        ]
        a = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
        idx = np.c_[a, a + cols, a + 1, a + 1, a + cols, a + cols + 1].ravel()
    holes = ~np.isfinite(z)
    if holes.all():
        raise ValueError("Empty DEM")
    if holes.any():
        nearest = distance_transform_edt(
            holes, return_distances=False, return_indices=True
        )
        z = z[tuple(nearest)]
    xyz = np.c_[xy, z[row, col]]
    col, row = scene.to_px(xyz[:, :2])
    _, h, w = scene.O8.shape
    uv = np.c_[(col + 0.5) / w, (row + 0.5) / h]
    if uv.min() < -1e-5 or uv.max() > 1 + 1e-5:
        raise ValueError("Ortho must cover DEM for preview")
    p = scene.frame.enu(xyz)[:, [0, 2, 1]] * [1, 1, -1]
    image = Image.fromarray(np.moveaxis(scene.O8, 0, -1))
    image.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=88)
    g = GLB()
    g.mesh([dict(pos=p, uv=uv, idx=idx, mat=g.material(g.image(buf.getvalue())))])
    g.write(path)


def ground_tileset(out, pad=20.0):
    """ground.json: ground.glb as a one-tile 3D Tiles tileset in the buildings' frame.

    A tileset (unlike a lone glTF Model) can take Cesium imagery layers, so a viewer can
    drape a streamed ortho service (MassGIS 2025, ~15 cm) on the DEM-shaped ground instead
    of the coarse local texture. The box is the buildings' box widened to the DEM margin."""
    root = json.loads((out / "tileset.json").read_text())["root"]
    c = root["boundingVolume"]["box"]
    box = [*c[:3], c[3] + pad, 0, 0, 0, c[7] + pad, 0, 0, 0, c[11] + pad]
    doc = dict(
        asset=dict(version="1.1"),
        # Cesium skips a whole tileset whose top-level error projects under its
        # threshold; 0 here would never draw the ground. The root itself is a leaf.
        geometricError=1000,
        root=dict(transform=root["transform"], boundingVolume=dict(box=box),
                  geometricError=0, refine="ADD", content=dict(uri="ground.glb")),
    )
    (out / "ground.json").write_text(json.dumps(doc, indent=1))
