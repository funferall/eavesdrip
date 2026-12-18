"""NAD83(2011) / NAVD88 to a global Cartesian frame at an explicit coordinate epoch."""

import hashlib
from pathlib import Path

import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError

GRID_URL = "https://cdn.proj.org/us_noaa_g2018u0.tif"
GRID_SHA256 = "fa9a407ac7ee3f5a3694008e4bcd09ce9cc250452f0c3b11700a4960340abce2"


class Geoid18:
    """Bilinear interpolation on NOAA's CONUS point grid, in NAD83(2011)."""

    def __init__(self, path):
        path = Path(path).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != GRID_SHA256:
            raise ValueError(f"Expected the unmodified GEOID18 grid from {GRID_URL}")
        if any(c in path.as_posix() for c in (",", '"')):
            raise ValueError("Grid path must not contain commas or double quotes")
        self.operation = Transformer.from_pipeline(
            f'+proj=vgridshift +grids="{path.as_posix()}" +multiplier=1'
        )

    def __call__(self, lon, lat):
        zero = np.zeros_like(lon, dtype=float) if np.ndim(lon) else 0.0
        try:
            n = self.operation.transform(lon, lat, zero, errcheck=True)[2]
        except ProjError as exc:
            raise ValueError("Position outside GEOID18 CONUS coverage") from exc
        if not np.isfinite(n).all():
            raise ValueError("Missing geoid height")
        return n


def global_xyz(lon, lat, height, epoch):
    """NAD83(2011) ellipsoidal coordinates to ITRF2014 geocentric metres."""
    return _global.transform(lon, lat, height, tt=epoch, errcheck=True)[:3]


_global = Transformer.from_crs(6319, 7789, always_xy=True, allow_ballpark=False)
_geographic = Transformer.from_crs(7789, 7912, always_xy=True, allow_ballpark=False)


class Frame:
    """ENU at the tile center. Every point, including preview ground, follows one path."""

    def __init__(self, crs, center, geoid=None, *, grid=None, epoch=2010.0):
        if (grid is None) == (geoid is None):
            raise ValueError("Choose a GEOID18 grid or an explicit approximate offset")
        if not np.isfinite(epoch) or not 1900 <= epoch <= 2100:
            raise ValueError("Invalid decimal coordinate epoch")
        self.epoch = epoch
        self.geoid = geoid
        self.grid = None
        self.xyz = None
        crs = CRS(crs)
        if grid is not None:
            sub = crs.sub_crs_list
            if (
                len(sub) != 2
                or sub[1].to_epsg() != 5703
                or sub[0].geodetic_crs.to_epsg() != 6318
            ):
                raise ValueError(
                    "GEOID18 requires NAD83(2011) and NAVD88 metre survey heights"
                )
            self.grid = Geoid18(grid)
            self.geo = Transformer.from_crs(
                sub[0], 6318, always_xy=True, allow_ballpark=False
            )
        else:
            # Explicit legacy mode for historical comparisons or other survey frames.
            if not np.isfinite(geoid):
                raise ValueError("Invalid geoid separation")
            h = crs.sub_crs_list[0] if crs.is_compound else crs
            self.geo = Transformer.from_crs(h, 4326, always_xy=True)
            self.xyz = Transformer.from_crs(4979, 4978, always_xy=True)
        self.origin = self.ecef(np.array([[*center, 0.0]]))[0]
        lon, lat, _ = _geographic.transform(*self.origin, errcheck=True)
        lo, la = np.radians([lon, lat])
        east = [-np.sin(lo), np.cos(lo), 0]
        up = [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        self.rotation = np.c_[east, np.cross(up, east), up]

    def ecef(self, p):
        lon, lat = self.geo.transform(*p[:, :2].T, errcheck=True)
        if self.grid is not None:
            h = p[:, 2] + self.grid(lon, lat)
            xyz = global_xyz(lon, lat, h, np.full(len(p), self.epoch, dtype=float))
        else:
            xyz = self.xyz.transform(lon, lat, p[:, 2] + self.geoid, errcheck=True)
        return np.column_stack(xyz)

    def enu(self, p):
        return (self.ecef(p) - self.origin) @ self.rotation

    def transform(self):
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.origin
        return m.T.ravel().tolist()

    def metadata(self):
        if self.grid is None:
            return {"mode": "legacy approximate constant", "separation_m": self.geoid}
        return {
            "mode": "GEOID18",
            "grid_sha256": GRID_SHA256,
            "epoch": self.epoch,
            "global_frame": "ITRF2014 (EPSG:7789)",
            "operation": _global.description,
        }
