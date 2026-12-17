"""Review sheet for one candidate: aerial photo, LiDAR roof heights, model error.

usage: python look.py WORKSPACE KEY [--fix NAME] [--pad 15]

KEY is a building PARENT_ID or RP<STRUCT_ID> from candidates.csv.
With --fix, a fourth panel shows the error after that fix (fixes/KEY/NAME).
Writes WORKSPACE/looks/KEY[__NAME].png and prints its path. Open the PNG and look.
"""

import argparse, io, json, math, urllib.request
from pathlib import Path

import numpy as np
import shapely as sh
from osgeo import gdal, osr
from pyproj import Transformer

from common import base, cfg, mesh_top, read_obj, ws_path

R0 = 156543.03392804097


def footprint_of(B, key):
    if key.startswith("RP"):
        rid = key[2:]
        for r in B["roofprints"]:
            if str(r["id"]) == rid:
                return r["geom"]
        raise SystemExit(f"no roofprint {rid}")
    if key not in B["plans"]:
        raise SystemExit(f"no building {key}")
    return B["plans"][key]


def aerial(ws, C, bounds, epsg, res=0.15):
    """Mosaic imagery tiles and warp them onto a north-up EPSG grid over bounds."""
    tr = Transformer.from_crs(epsg, 3857, always_xy=True)
    xs, ys = tr.transform([bounds[0], bounds[2], bounds[0], bounds[2]], [bounds[1], bounds[1], bounds[3], bounds[3]])
    z = 20
    r = R0 / 2**z
    tx0 = int((min(xs) + 20037508.342787) / r // 256)
    tx1 = int((max(xs) + 20037508.342787) / r // 256)
    ty0 = int((20037508.342787 - max(ys)) / r // 256)
    ty1 = int((20037508.342787 - min(ys)) / r // 256)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 400:
        raise SystemExit("area too large for imagery; use a smaller --pad")
    from PIL import Image

    W, H = (tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256
    mos = Image.new("RGB", (W, H), (200, 200, 200))
    cache = Path(ws) / "cache" / "tiles" / str(z)
    for tx in range(tx0, tx1 + 1):
        for ty in range(ty0, ty1 + 1):
            p = cache / f"{tx}_{ty}.jpg"
            if not p.exists():
                url = C["imagery"].format(z=z, x=tx, y=ty)
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "spotfix-review/1.0"})
                    data = urllib.request.urlopen(req, timeout=30).read()
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(f".{__import__('os').getpid()}.part")
                    tmp.write_bytes(data)
                    tmp.replace(p)
                except Exception as e:
                    print("tile failed", tx, ty, e)
                    continue
            try:
                mos.paste(Image.open(p).convert("RGB"), ((tx - tx0) * 256, (ty - ty0) * 256))
            except Exception:
                pass
    a = np.asarray(mos)
    drv = gdal.GetDriverByName("MEM")
    src = drv.Create("", W, H, 3, gdal.GDT_Byte)
    ox = tx0 * 256 * r - 20037508.342787
    oy = 20037508.342787 - ty0 * 256 * r
    src.SetGeoTransform((ox, r, 0, oy, 0, -r))
    s = osr.SpatialReference()
    s.ImportFromEPSG(3857)
    src.SetProjection(s.ExportToWkt())
    for i in range(3):
        src.GetRasterBand(i + 1).WriteArray(a[:, :, i])
    d = osr.SpatialReference()
    d.ImportFromEPSG(epsg)
    out = gdal.Warp("", src, format="MEM", dstSRS=d.ExportToWkt(), outputBounds=bounds,
                    xRes=res, yRes=res, resampleAlg="bilinear")
    return np.dstack([out.GetRasterBand(i + 1).ReadAsArray() for i in range(3)])


def draw(ax, geom, x0, y0, **kw):
    if geom is None or geom.is_empty:
        return
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type != "Polygon":
            continue
        for ring in [g.exterior, *g.interiors]:
            c = np.asarray(ring.coords)
            ax.plot(c[:, 0] - x0, c[:, 1] - y0, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key")
    ap.add_argument("--fix")
    ap.add_argument("--pad", type=float, default=15)
    a = ap.parse_args()
    ws = ws_path(a.ws)
    C, B = cfg(ws), base(ws)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fp = footprint_of(B, a.key)
    xmin, ymin, xmax, ymax = fp.bounds
    bounds = [math.floor(xmin - a.pad), math.floor(ymin - a.pad), math.ceil(xmax + a.pad), math.ceil(ymax + a.pad)]
    x0, y0 = bounds[0], bounds[1]
    ext = [0, bounds[2] - x0, 0, bounds[3] - y0]
    img = aerial(ws, C, bounds, B["epsg"])

    top, dem = B["top"], B["dem"]
    r0, r1, c0, c1 = top.window(bounds)
    X, Y = top.centres(r0, r1, c0, c1)
    lid = top.a[r0:r1, c0:c1].astype(float)
    gext = [X[0, 0] - 0.25 - x0, X[0, -1] + 0.25 - x0, Y[-1, 0] - 0.25 - y0, Y[0, 0] + 0.25 - y0]
    near = [b for b, p in B["plans"].items() if p.intersects(sh.box(*bounds))]
    model = np.full(X.shape, np.nan)
    for b in near:
        model = np.fmax(model, mesh_top(*B["meshes"][b], X, Y))
    panels = [("aerial", None), ("lidar", None), ("before", model)]
    fixdir = None
    if a.fix:
        fixdir = ws / "fixes" / a.key / a.fix
        after = model.copy()
        own = np.full(X.shape, np.nan)
        for b in near:
            if b != a.key and not (a.key.startswith("RP")):
                own = np.fmax(own, mesh_top(*B["meshes"][b], X, Y))
        if a.key.startswith("RP"):
            own = model.copy()
        for p in sorted(fixdir.glob("after_*.obj")):
            own = np.fmax(own, mesh_top(*read_obj(p), X, Y))
        panels.append(("after", own))
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(6.2 * n, 6.6), constrained_layout=True)
    rps = [r for r in B["roofprints"] if r["geom"].intersects(sh.box(*bounds))]
    pas = [p for p in B["parcels"] if p["geom"].intersects(sh.box(*bounds))]
    vmin = np.nanquantile(lid, 0.02) if np.isfinite(lid).any() else 0
    vmax = np.nanquantile(lid, 0.995) if np.isfinite(lid).any() else 1
    m = json.loads((fixdir / "metrics.json").read_text()) if fixdir else None
    for ax, (name, arr) in zip(axes, panels):
        if name == "aerial":
            ax.imshow(img, extent=ext, origin="upper")
            ax.set_title(f"{C.get('imagery_name', 'aerial')}\nred=eavesdrip plans  yellow=roofprints  cyan=parcels", fontsize=9)
        elif name == "lidar":
            im = ax.imshow(lid, extent=gext, origin="upper", cmap="viridis", vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax, shrink=0.7, label="LiDAR class 6 roof top (m)")
            ax.set_title("LiDAR roof heights (blank = no class 6 returns)", fontsize=9)
        else:
            im = ax.imshow(arr - lid, extent=gext, origin="upper", cmap="RdBu_r", vmin=-3, vmax=3)
            fig.colorbar(im, ax=ax, shrink=0.7, label="model minus LiDAR (m)")
            if name == "before":
                t = "BEFORE: eavesdrip model error"
                if m:
                    t += f"\nMAE {m['before'].get('mae_m')} m"
            else:
                t = f"AFTER: {a.fix} error"
                if m:
                    t += f"\nMAE {m['after'].get('mae_m')} m"
            ax.set_title(t, fontsize=9)
        for p in pas:
            draw(ax, p["geom"], x0, y0, color="cyan", lw=0.6)
        for r in rps:
            draw(ax, r["geom"], x0, y0, color="yellow", lw=1.1, ls="--")
        for b in near:
            draw(ax, B["plans"][b], x0, y0, color="red", lw=1.2 if b == a.key else 0.6)
        if a.key.startswith("RP"):
            draw(ax, fp, x0, y0, color="magenta", lw=1.6)
        if fixdir and (fixdir / "regions.json").exists():
            for g in json.loads((fixdir / "regions.json").read_text()):
                draw(ax, sh.from_wkt(g["wkt"]), x0, y0, color="blue", lw=1.0)
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    addr = ""
    for p in pas:
        if p["geom"].intersection(fp).area > 0.2 * min(p["geom"].area, fp.area) and p["addr"]:
            addr += p["addr"] + f" (built {p['year']}, {p['stories']} st); "
    fig.suptitle(f"{a.key}   origin E{x0} N{y0} (axes in m)   {addr[:160]}", fontsize=10)
    out = ws / "looks" / (a.key + (f"__{a.fix}" if a.fix else "") + ".png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
