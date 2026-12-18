"""Fit window rows and draw repeating strips. Glass and openings are illustrative."""

import os
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

FPX = 128
TYPES = {  # storey heights (m), parapet, default bay, window width share, glass colour, fallback wall colour
    "office": dict(
        gh=4.5,
        fh=3.9,
        top=0.8,
        bay=1.6,
        wfrac=0.62,
        glass=(0.24, 0.29, 0.35),
        wall=(0.70, 0.69, 0.66),
    ),
    "house": dict(
        gh=3.2,
        fh=2.9,
        top=0.5,
        bay=3.0,
        wfrac=0.29,
        glass=(0.16, 0.18, 0.21),
        wall=(0.80, 0.78, 0.73),
    ),
}


def measure_patch(path):
    a = np.asarray(Image.open(path).convert("RGB"), np.float32) / 255
    lum = a.mean(2)
    if np.ptp(lum) < 1e-6:
        raise ValueError(f"Uniform wall patch: {path}")
    thr = (np.percentile(lum, 20) + np.percentile(lum, 80)) / 2
    lite, dark = lum >= thr, lum < thr
    out = dict(
        wall=np.median(a[lite], 0), glass=np.median(a[dark], 0), wwr=float(dark.mean())
    )
    prof = lum.mean(0) - lum.mean()
    bay = None
    if len(prof) >= 16:
        ac = np.correlate(prof, prof, "full")[len(prof) - 1 :]
        ac /= ac[0] + 1e-9
        lags = np.arange(len(ac))
        ok = (lags * 0.15 >= 1.2) & (lags * 0.15 <= 4.0) & (lags <= len(prof) / 2)
        if ok.any():
            j = lags[ok][ac[ok].argmax()]
            if ac[j] > 0.2:
                bay = round(float(j * 0.15), 2)
                out["bay_acf"] = round(float(ac[j]), 2)
    out["bay"] = bay
    return out


# ------------------------------------------------------------------ drawing
@lru_cache(maxsize=8)
def grain_map(path):
    s = np.asarray(Image.open(path).convert("L"), np.float32)
    return s / (gaussian_filter(s, 40) + 1)


def material(SWD, name, Hp, ppm_h, ppm_v, metres):
    """Brightness grain from an AI swatch at its real-world scale (swatch = `metres` wide), mean 1."""
    if not SWD or not os.path.exists(f"{SWD}/{name}.jpg"):
        return None
    s = grain_map(f"{SWD}/{name}.jpg")
    w = max(4, int(round(metres * ppm_h)))
    h = max(4, int(round(metres * ppm_v)))
    s = np.asarray(Image.fromarray(s).resize((w, h), Image.Resampling.BOX))
    reps = (int(np.ceil(Hp / h)) + 1, int(np.ceil(FPX / w)) + 1)
    return np.tile(s, reps)[:Hp, :FPX]


def draw_strip(kind, P, Hm, ppm_v, SWD, mat, seed, rows=None):
    """One bay wide, ground (bottom) to Hm (top). Returns uint8 image."""
    ppm_h = FPX / P["bay"]
    Hp = max(8, int(round(Hm * ppm_v)))
    rng = np.random.default_rng(seed)
    Cw, Cg = np.array(P["wall"], np.float32), np.array(P["glass"], np.float32)
    img = np.ones((Hp, FPX, 3), np.float32) * Cw
    grain = material(
        SWD,
        mat,
        Hp,
        ppm_h,
        ppm_v,
        {
            "brick": 0.8,
            "clapboard": 10,
            "vinyl": 1.0,
            "concrete": 4,
            "stone": 4,
            "metal": 3,
        }.get(mat, 3),
    )
    if grain is not None:
        img *= (1 + {"brick": 0.45, "vinyl": 0.12}.get(mat, 0.3) * (grain - 1))[
            ..., None
        ]
    row = lambda z: int(round(Hp - z * ppm_v))
    col = lambda u: int(round(u * FPX))

    def box(z0, z1, u0, u1, c, mul=False):
        r0, r1, c0, c1 = (
            max(row(z1), 0),
            min(row(z0), Hp),
            max(col(u0), 0),
            min(col(u1), FPX),
        )
        if r1 > r0 and c1 > c0:
            if mul:
                img[r0:r1, c0:c1] *= c
            else:
                img[r0:r1, c0:c1] = c

    def glass(z0, z1, u0, u1, base):
        r0, r1, c0, c1 = (
            max(row(z1), 0),
            min(row(z0), Hp),
            max(col(u0), 0),
            min(col(u1), FPX),
        )
        if r1 <= r0 or c1 <= c0:
            return
        g = (
            np.linspace(1.25, 0.8, r1 - r0)[:, None, None]
            * base
            * rng.uniform(0.9, 1.1)
        )
        img[r0:r1, c0:c1] = g
        if rng.random() < 0.3:
            img[r0 : r0 + max(1, (r1 - r0) // 3), c0:c1] = np.array(
                [0.82, 0.8, 0.74]
            ) * rng.uniform(0.8, 1.0)  # blind

    floors = [(0.0, P["gh"])]
    while floors[-1][1] + 0.5 < Hm:
        floors.append((floors[-1][1], floors[-1][1] + P["fh"]))
    wf = P["wfrac"]
    u0, u1 = 0.5 - wf / 2, 0.5 + wf / 2
    if kind == "office":
        for i, (z0, z1) in enumerate(floors):
            box(z0, z0 + 0.25, 0, 1, 0.82, mul=True)  # slab edge
            if i == 0 and P["gh"] >= 4:  # storefront
                glass(0.35, z1 - 0.9, 0.06, 0.94, Cg * 0.8)
                box(z1 - 0.9, z1 - 0.7, 0, 1, 0.7, mul=True)
                box(0.35, z1 - 0.9, 0.49, 0.51, Cw * 0.6)
            else:
                glass(z0 + 0.9, z1 - 0.45, u0, u1, Cg)
                box(z0 + 0.85, z0 + 0.9, u0 - 0.02, u1 + 0.02, Cw * 1.05)  # sill
                if wf * P["bay"] > 1.3:
                    box(z0 + 0.9, z1 - 0.45, 0.495, 0.505, Cw * 0.55)  # mullion
        box(Hm - P["top"], Hm, 0, 1, 1.08, mul=True)  # parapet band
    else:
        box(0, 0.7, 0, 1, np.array([0.52, 0.47, 0.44]))  # brick/stone foundation
        trim = np.array([0.93, 0.93, 0.9])
        for i, (z0, z1) in enumerate(floors):
            s0 = z0 + (1.5 if i == 0 else 0.8)
            s1 = s0 + 1.5
            if s1 > Hm - 0.2 or (rows is not None and i >= rows):
                break
            box(s0 - 0.12, s1 + 0.15, u0 - 0.06, u1 + 0.06, trim)  # casing
            glass(s0, s1, u0, u1, Cg)
            box(
                (s0 + s1) / 2 - 0.03, (s0 + s1) / 2 + 0.03, u0, u1, trim
            )  # meeting rail
            box(s0 - 0.18, s0 - 0.12, u0 - 0.09, u1 + 0.09, trim * 0.92)  # sill
        box(Hm - 0.35, Hm - 0.05, 0, 1, trim * 0.95)  # frieze board
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)
