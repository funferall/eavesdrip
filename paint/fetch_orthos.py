"""Download MassGIS 15 cm orthos for several years over a box and mosaic each year onto one grid.

MassGIS publishes its statewide orthos as 1.5 km tiles on the USNG grid, one zip per tile, on a public S3
bucket. The tile name is computed from UTM coordinates, so no index file is needed. Each year is written as
ortho_<year>.tif (RGB, uint8, 15 cm, the buildings' projected CRS), all on exactly the same pixel grid.

Different flights lean tall buildings in different directions, so several years together show more walls.

usage: python paint/fetch_orthos.py OUT_DIR xmin ymin xmax ymax --epsg 6348 [--years 2019 2021 2023 2025]
       [--halo 60] [--keep-downloads DIR]
"""

import argparse, glob, os, shutil, subprocess, tempfile, zipfile
from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from pyproj import CRS

S3 = "https://s3.us-east-1.amazonaws.com/download.massgis.digital.mass.gov/images"
# year -> (folder on the bucket, file name prefix)
YEARS = {
    "2019": ("coq2019_15cm_jp2", ""),
    "2021": ("coq2021_15cm_jp2", ""),
    "2023": ("coq2023_15cm_jp2", ""),
    "2025": ("coq2025_jp2", "oq25_"),
}
TILE = 1500.0
ROWS = "ABCDEFGHJKLMNPQRSTUV"
COLS = ["ABCDEFGH", "JKLMNPQR", "STUVWXYZ"]


def usng_tile(zone, e, n):
    """USNG name of the 1.5 km tile whose south-west corner is (e, n) in UTM `zone` (band T, Massachusetts)."""
    col = COLS[(zone - 1) % 3][int(e // 100000) - 1]
    row = ROWS[(int(n // 100000) + (5 if zone % 2 == 0 else 0)) % 20]
    return f"{zone}T{col}{row}{int(e % 100000) // 100:03d}{int(n % 100000) // 100:03d}"


def tiles_for_box(box, zone):
    x0, y0, x1, y1 = box
    out = []
    for e in np.arange(np.floor(x0 / TILE) * TILE, x1, TILE):
        for n in np.arange(np.floor(y0 / TILE) * TILE, y1, TILE):
            out.append(usng_tile(zone, e, n))
    return out


def utm_zone(epsg):
    crs = CRS.from_epsg(epsg)
    name = crs.name
    for z in (18, 19):
        if f"zone {z}N" in name:
            return z
    raise ValueError(f"EPSG:{epsg} is not UTM 18N or 19N ({name})")


def fetch_tile(year, tile, dl):
    folder, pre = YEARS[year]
    d = dl / year / tile
    jp2 = glob.glob(str(d / "**" / "*.jp2"), recursive=True)
    if jp2:
        return jp2
    d.mkdir(parents=True, exist_ok=True)
    z = d / f"{tile}.zip"
    url = f"{S3}/{folder}/{pre}{tile}.zip"
    r = subprocess.run(["curl", "-sS", "--fail", "--retry", "3", "-o", str(z), url])
    if r.returncode != 0:
        print(f"  {year} {tile}: not available ({url})", flush=True)
        shutil.rmtree(d, ignore_errors=True)
        return []
    with zipfile.ZipFile(z) as f:
        f.extractall(d)
    z.unlink()
    return glob.glob(str(d / "**" / "*.jp2"), recursive=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("box", type=float, nargs=4)
    p.add_argument("--epsg", type=int, required=True)
    p.add_argument("--years", nargs="+", default=list(YEARS))
    p.add_argument("--halo", type=float, default=60.0)
    p.add_argument("--res", type=float, default=0.15)
    p.add_argument("--keep-downloads", type=Path, help="reuse/keep the downloaded tiles here")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    zone = utm_zone(a.epsg)
    b = (a.box[0] - a.halo, a.box[1] - a.halo, a.box[2] + a.halo, a.box[3] + a.halo)
    # snap the grid to the pixel size so every year lands on identical pixels
    b = tuple(np.round(np.array(b) / a.res) * a.res)
    tiles = tiles_for_box(b, zone)
    print(len(tiles), "ortho tiles:", " ".join(tiles), flush=True)
    dl = a.keep_downloads or Path(tempfile.mkdtemp(prefix="orthos_"))
    for year in a.years:
        dst = a.out / f"ortho_{year}.tif"
        if dst.exists():
            print(year, "exists", flush=True)
            continue
        srcs = sum((fetch_tile(year, t, dl) for t in tiles), [])
        if not srcs:
            print(year, "no tiles, skipped", flush=True)
            continue
        ds = [rasterio.open(s) for s in srcs]
        vr = [WarpedVRT(x, crs=f"EPSG:{a.epsg}", resampling=1) if x.crs.to_epsg() != a.epsg else x for x in ds]
        arr, tr = merge(vr, bounds=b, indexes=[1, 2, 3], res=a.res)
        prof = dict(driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=3, dtype="uint8",
                    crs=f"EPSG:{a.epsg}", transform=tr, compress="deflate", tiled=True, BIGTIFF="IF_SAFER")
        with rasterio.open(dst, "w", **prof) as o:
            o.write(arr.astype(np.uint8))
        print(year, arr.shape, "->", dst, flush=True)
        for x in ds:
            x.close()
        if not a.keep_downloads:
            shutil.rmtree(dl / year, ignore_errors=True)
    if not a.keep_downloads:
        shutil.rmtree(dl, ignore_errors=True)


if __name__ == "__main__":
    main()
