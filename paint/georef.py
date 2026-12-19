"""Coordinate frames for the painted buildings.

Buildings come in a projected CRS (UTM) with orthometric NAVD88 heights. 3D Tiles needs Earth-centred
coordinates (ECEF) on the ellipsoid, so heights need the geoid (GEOID18 in Massachusetts). PROJ fetches the
geoid grid from cdn.proj.org when its network option is on; if the grid can't be found, a constant geoid
height N is used instead (it varies by about 4 m across the state, so pass --geoid-n for your area; it only
moves the whole tileset up or down).

Two local frames:
  ENU   east-north-up tangent plane at the tile centre (3D Tiles root transform). Exact through ECEF.
  GRID  plain projected coordinates minus the tile centre (x east, y north in the CRS grid, z up). Used for
        files that GIS software places itself (ArcGIS Import 3D Files with a placement point).
"""

import warnings
import numpy as np
import pyproj
from pyproj import CRS, Transformer

DEFAULT_N = -28.5  # GEOID18 near Boston (m); Western Massachusetts is closer to -31


class Frame:
    def __init__(self, epsg, centre, vertical_epsg=5703, geoid_n=None):
        self.epsg, self.vertical_epsg = epsg, vertical_epsg
        self.x0, self.y0 = float(centre[0]), float(centre[1])
        self.to_geo = Transformer.from_crs(epsg, 4979, always_xy=True)
        self.to_ecef = Transformer.from_crs(4979, 4978, always_xy=True)
        self.geoid_n, self.geoid_source = geoid_n, "given"
        if geoid_n is None:
            pyproj.network.set_network_enabled(True)
            try:
                t = Transformer.from_crs(CRS.from_user_input(f"EPSG:{epsg}+{vertical_epsg}"), 4979, always_xy=True)
                h = t.transform(self.x0, self.y0, 0.0)[2]
            except Exception:
                h = float("inf")
            if np.isfinite(h):
                self.geoid_n, self.geoid_source = float(h), "PROJ geoid grid"
            else:
                self.geoid_n, self.geoid_source = DEFAULT_N, "constant (geoid grid not available)"
                warnings.warn(f"geoid grid not available; using N = {DEFAULT_N} m (set --geoid-n)")
        lon, lat = self.to_geo.transform(self.x0, self.y0)
        self.lon0, self.lat0 = lon, lat
        lo, la = np.radians(lon), np.radians(lat)
        E = np.array([-np.sin(lo), np.cos(lo), 0])
        N = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
        U = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        self.R = np.c_[E, N, U]  # ENU -> ECEF rotation
        self.O = self._ecef(np.array([self.x0]), np.array([self.y0]), np.array([0.0]))[:, 0]

    def _ecef(self, x, y, z):
        lon, lat = self.to_geo.transform(x, y)
        return np.array(self.to_ecef.transform(lon, lat, np.asarray(z) + self.geoid_n))

    def enu(self, xyz):
        """(n,3) projected + orthometric -> local ENU metres."""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        P = self._ecef(xyz[:, 0], xyz[:, 1], xyz[:, 2]).T - self.O
        return P @ self.R

    def grid(self, xyz):
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        return xyz - [self.x0, self.y0, 0.0]

    def transform(self):
        """ENU -> ECEF 4x4, column-major (3D Tiles root.transform)."""
        M = np.eye(4)
        M[:3, :3] = self.R
        M[:3, 3] = self.O
        return M.T.ravel().tolist()

    def region(self, lo, hi):
        """3D Tiles 'region' (radians, ellipsoid heights) of a projected box lo..hi (x, y, z orthometric)."""
        xs = [lo[0], hi[0], lo[0], hi[0]]
        ys = [lo[1], lo[1], hi[1], hi[1]]
        lon, lat = self.to_geo.transform(xs, ys)
        return [np.radians(min(lon)), np.radians(min(lat)), np.radians(max(lon)), np.radians(max(lat)),
                lo[2] + self.geoid_n, hi[2] + self.geoid_n]


def yup(p):
    """z-up (x, y, z) -> glTF y-up (x, z, -y)."""
    p = np.asarray(p)
    return np.c_[p[:, 0], p[:, 2], -p[:, 1]]
