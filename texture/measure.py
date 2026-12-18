"""Crisp facades drawn from what the orthos can actually measure, on straight walls (option Y).

Why: near-nadir orthos see a wall at 8-25 cm of image per metre of height, so wall pixels stretched onto a
wall (options W, X) come out as streaks. What they CAN measure is the wall colour, the glass colour, the
column rhythm and the height. So this script measures those, then draws a sharp facade from them:

  geometry   Roofer buildings keep their (clean) mesh. Other flat-roofed eavesdrip meshes, whose roof edges are
             spiky, are rebuilt as clean flat blocks: roof heights rasterised at 0.5 m in the building's own
             axis frame, grouped into levels, each level a polygon cut exactly to the roofprint and extruded
             to its height (LoD1.3). Pitched non-Roofer roofs keep their mesh.
  colour     wall colour = median of wall pixels that lean toward the camera and are not hidden, over the
             2019/2021/2023/2025 orthos (trees and deep shadow dropped); a real wall patch (15_patches.py),
             where one exists, also gives the glass colour, the column spacing (autocorrelation) and the
             window share. Missing values fall back to defaults for the building type.
  layout     floors = eave height / typical storey height (office 3.9 m, house 2.9 m), rounded and refitted so
             they end at the eave; bays refitted so every wall face holds a whole number of bays.
  texture    one strip per building (1 bay wide, ground to top), repeated along every wall; the window grid
             is drawn crisp. Optional AI material grain (20_material_swatches.py) only modulates brightness.
  roofs      lean-corrected 2023 ortho, as in option R.

"""

import io

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from . import gltfw
from .facades import FPX, TYPES, draw_strip
from .geometry import blocks, normals, prism, ring_uv, samples, wall_faces

ZRES = 0.3
SUN = np.array([0.55, -0.55, 0.63])
SUN /= np.linalg.norm(SUN)


class Scene:
    def __init__(
        self,
        features,
        yr,
        T,
        FP,
        PATCH,
        SWD,
        frame,
        *,
        terrain=None,
        fitted=None,
        contacts=None,
        limit=1.5,
    ):
        self.terrain, self.contacts, self.limit = terrain, contacts, limit
        self.fitted = fitted
        self.yr, self.T, self.FP, self.PATCH, self.SWD, self.frame = (
            yr,
            T,
            FP,
            PATCH,
            SWD,
            frame,
        )
        self.primary = next(iter(yr))
        self.px = T.a
        self.O8 = yr[self.primary]["O"]
        H, W = self.O8.shape[1:]
        self.ZW, self.ZH = int(W * T.a / ZRES) + 1, int(H * T.a / ZRES) + 1
        self.B = self.geometry(features)
        self.ZB = self.visibility()
        self.WCOL = self.measure()

    def to_px(self, xy):
        T, px = self.T, self.px
        return (xy[:, 0] - T.c) / px - 0.5, (T.f - xy[:, 1]) / px - 0.5

    def sample(self, O, xy):
        c, r = self.to_px(xy)
        col = (
            np.stack(
                [
                    map_coordinates(
                        b, [r, c], order=1, mode="nearest", output=np.float32
                    )
                    for b in O
                ],
                1,
            )
            / 255
        )
        valid = (
            (c >= 0) & (r >= 0) & (r < O.shape[1]) & (c < O.shape[2]) & col.any(axis=1)
        )
        col[~valid] = np.nan
        return col

    def zcell(self, xy):
        return ((self.T.f - xy[:, 1]) / ZRES).astype(int).clip(0, self.ZH - 1), (
            (xy[:, 0] - self.T.c) / ZRES
        ).astype(int).clip(0, self.ZW - 1)

    def geometry(self, features):
        FP, yr = self.FP, self.yr
        B = []
        for at, t in features:
            pid = at["PARENT_ID"]
            n, a = normals(t)
            keep = (n[:, 2] > -0.3) & (a > 1e-10)
            t, n, a = t[keep], n[keep], a[keep]
            zb = float(t[:, :, 2].min())
            c = t[:, :, :2].reshape(-1, 2).mean(0)
            roof = n[:, 2] > 0.3
            if not roof.any() or np.ptp(t[:, :, 2]) <= 0:
                raise ValueError(f"No elevated roof on {pid}")
            b = dict(
                pid=pid,
                src=at.get("SOURCE", ""),
                zb=zb,
                center=c,
                plan=float(at.get("PLAN_M2") or FP[pid].area),
                k={y: np.array(yr[y]["R"][pid]["k_used"]) for y in yr},
            )
            pitched = a[roof & (n[:, 2] > 0.5) & (n[:, 2] < 0.95)].sum() / max(
                a[roof].sum(), 1e-6
            )
            if b["src"] != "ROOFER" and pid in FP and pitched < 0.45 and roof.any():
                rt, wt = [], []
                for poly, z in blocks(t[roof], a[roof], FP[pid], zb):
                    r_, w_ = prism(poly, zb, z)
                    rt.append(r_)
                    wt.append(w_)
                b["geom"] = "blocks"
                b["roof"] = np.concatenate(rt)
                b["wall"] = np.concatenate(wt)

            else:
                b["geom"] = "mesh"
                b["roof"] = t[roof]
                b["wall"] = t[~roof]
            if self.terrain is not None:
                from .contact import fit

                if b["geom"] == "blocks":
                    b["wall"], self.contacts[pid]["detail"] = fit(
                        b["wall"], self.terrain, self.limit, bottom=zb
                    )
                else:
                    self.contacts[pid]["detail"] = self.contacts[pid]["solid"]
                    # Use the original roof and material measurements. Only the
                    # wall triangles are replaced, never the draped floor.
                    b["wall"] = self.fitted.get(pid, b["wall"])
            _, ar = normals(b["roof"])
            b["ra"] = ar
            nw, aw = (
                normals(b["wall"])
                if len(b["wall"])
                else (np.zeros((0, 3)), np.zeros(0))
            )
            b["wn"], b["wa"] = nw, aw
            B.append(b)
        return B

    def visibility(self):
        yr, B, ZH, ZW = self.yr, self.B, self.ZH, self.ZW
        # z-buffers per year (highest surface seen in each ortho cell, with that year's lean)
        ZB = {}
        for y in yr:
            zbuf = np.full((ZH, ZW), -1e9, np.float32)
            for b in B:
                for tt, aa in ((b["roof"], b["ra"]), (b["wall"], b["wa"])):
                    if len(tt):
                        s = samples(tt, aa, 0.3)
                        r, c = self.zcell(
                            s[:, :2] + b["k"][y][None] * (s[:, 2:3] - b["zb"])
                        )
                        np.maximum.at(zbuf, (r, c), s[:, 2].astype(np.float32))
            ZB[y] = zbuf
        return ZB

    def measure(self):
        yr, B, ZB = self.yr, self.B, self.ZB
        # --- wall colours from the orthos. Only walls that lean toward the camera and are not hidden are seen. Many
        #     of those are in shadow at photo time (bluish, dark), so colours are kept per wall direction (8 bins):
        #     the sunlit directions of each year are found from all buildings (brightest bins), shadow-only buildings
        #     get their shadow colour times that year's measured sunlit/shadow ratio (per channel, so the blue cast goes too).
        WB = {}
        for b in B:
            wt, wn, wa = b["wall"], b["wn"], b["wa"]
            WB[b["pid"]] = {}
            if not len(wt):
                continue
            az = (
                (np.degrees(np.arctan2(wn[:, 1], wn[:, 0])) % 360 + 22.5) // 45
            ).astype(int) % 8
            for y in yr:
                ky = b["k"][y]
                kn = -(wn[:, 0] * ky[0] + wn[:, 1] * ky[1])
                use = np.where(kn >= 0.05)[0]
                if not len(use):
                    continue
                n_ = np.clip(np.ceil(wa[use] / 0.25**2).astype(int), 3, 40000)
                ti = np.repeat(use, n_)
                s = samples(wt[use], wa[use], 0.25)
                r, c = self.zcell(s[:, :2] + ky[None] * (s[:, 2:3] - b["zb"]))
                tol = 0.4 + ZRES / max(float(np.median(kn[use])), 0.05)
                ok = (s[:, 2] >= ZB[y][r, c] - tol) & (
                    s[:, 2] > b["zb"] + 2.5
                )  # visible; not cars, fences, hedges
                s, ti = s[ok], ti[ok]
                if len(s) < 15:
                    continue
                col = self.sample(
                    yr[y]["O"], s[:, :2] + ky[None] * (s[:, 2:3] - b["zb"])
                )
                exg = col[:, 1] - (col[:, 0] + col[:, 2]) / 2
                for q in range(8):
                    m = (az[ti] == q) & (exg < 0.03)
                    if m.sum() >= 15:
                        WB[b["pid"]].setdefault(y, {})[q] = np.median(col[m], 0)
        WCOL = {}
        RATIO = {}
        for y in yr:
            lum = {
                q: [d[y][q].mean() for d in WB.values() if y in d and q in d[y]]
                for q in range(8)
            }
            med = {
                q: np.median(v)
                for q, v in lum.items()
                if len(v) >= 3 and q in (5, 6, 7)
            }  # Massachusetts: the sun is always to the south
            sb = max(med, key=med.get) if med else 6
            lit = {(sb - 1) % 8, sb, (sb + 1) % 8}
            rr = [
                np.median([d[y][q] for q in d[y] if q in lit], 0)
                / (np.median([d[y][q] for q in d[y] if q not in lit], 0) + 1e-3)
                for d in WB.values()
                if y in d
                and any(q in lit for q in d[y])
                and any(q not in lit for q in d[y])
            ]
            RATIO[y] = (
                np.clip(np.median(rr, 0), 1.0, 4.0)
                if len(rr) >= 3
                else np.array([1.6, 1.6, 1.4])
            )
            for pid, d in WB.items():
                if y not in d:
                    continue
                lc = [d[y][q] for q in d[y] if q in lit]
                WB[pid][y] = (
                    ("lit", np.median(lc, 0))
                    if lc
                    else (
                        "shadow",
                        np.clip(np.median(list(d[y].values()), 0) * RATIO[y], 0, 1),
                    )
                )
        for pid, d in WB.items():
            v = [d[y] for y in d if isinstance(d[y], tuple)]
            if v:
                nl = sum(t_ == "lit" for t_, _ in v)
                WCOL[pid] = (
                    np.median([c_ for _, c_ in v], 0),
                    f"ortho walls, {len(v)} years ({nl} sunlit, {len(v) - nl} shadow-corrected)",
                )
        return WCOL

    def add(self, g, b):
        WCOL, FP, PATCH, SWD, ZB = (
            self.WCOL,
            self.FP,
            self.PATCH,
            self.SWD,
            self.ZB,
        )
        O8 = self.O8
        H, W = O8.shape[1:]
        pid = b["pid"]
        k = b["k"][self.primary]
        rt, wt, wn = b["roof"], b["wall"], b["wn"]
        # --- heights
        if b["geom"] == "blocks":
            lev = {}
            for z, a_ in zip(rt[:, 0, 2], b["ra"]):
                lev[round(z, 2)] = lev.get(round(z, 2), 0) + a_
            Hmain = max(lev, key=lev.get) - b["zb"]
        else:
            tops = []
            for tr in wt:
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    e = tr[[i, j]]
                    if (
                        abs(e[0, 2] - e[1, 2]) < 0.2
                        and min(e[:, 2]) >= tr[:, 2].max() - 0.2
                        and np.hypot(*(e[1, :2] - e[0, :2])) > 0.5
                    ):
                        tops.append((e[:, 2].mean(), np.hypot(*(e[1, :2] - e[0, :2]))))
            if tops:
                z_, w_ = np.array(tops).T
                o = np.argsort(z_)
                cw = np.cumsum(w_[o])
                Hmain = float(z_[o][np.searchsorted(cw, cw[-1] / 2)]) - b["zb"]
            else:
                Hmain = float(np.percentile(rt[:, :, 2], 25)) - b["zb"]
        Htop = (
            float(max(rt[:, :, 2].max(), wt[:, :, 2].max() if len(wt) else 0)) - b["zb"]
        )
        kind = "house" if (Hmain < 14 and (b["plan"] or 1e9) < 500) else "office"
        P = dict(TYPES[kind])
        P["wall"] = np.array(P["wall"])
        P["glass"] = np.array(P["glass"])
        src = {}
        rp = rt.reshape(-1, 3)
        colors = self.sample(O8, rp[:, :2] + k[None] * (rp[:, 2:3] - b["zb"]))
        colors = colors[np.isfinite(colors).all(1)]
        roof_col = (
            np.median(colors, axis=0) if len(colors) else np.array([0.45, 0.45, 0.45])
        )
        if pid in WCOL:
            P["wall"] = np.clip(WCOL[pid][0], 0, 1)
            src["wall"] = WCOL[pid][1]
        else:
            if kind == "office":
                rc = roof_col
                P["wall"] = 0.4 * rc + 0.6 * P["wall"]
            src["wall"] = "default for type"
        if pid in PATCH:
            m = PATCH[pid]
            P["wall"] = 0.5 * P["wall"] + 0.5 * np.clip(m["wall"] * 1.1, 0, 1)
            P["glass"] = 0.5 * P["glass"] + 0.5 * m["glass"]
            P["wfrac"] = float(np.clip(np.sqrt(m["wwr"]) * 1.05, 0.3, 0.88))
            src["glass"] = src["wwr"] = "real wall patch"
            if m["bay"]:
                P["bay"] = max(m["bay"], 2.6) if kind == "house" else m["bay"]
                src["bay"] = f"patch column rhythm (acf {m['bay_acf']})"
            src["wall"] += " + real wall patch"
        # --- storeys fitted to the eave
        rows = None
        if kind == "house":
            # houses: fixed ~3 m storeys (no refit), one row of windows per storey; storeys under the eave, plus an
            # attic row in the gable when the gable is tall enough; full-size houses get at least 3 rows; never more than 4
            sill = lambda i: P["gh"] + (i - 1) * P["fh"] + 0.8 if i else 1.5
            fits = lambda i, lim: sill(i) + 1.5 <= lim
            nf = sum(1 for i in range(6) if fits(i, Hmain - 0.2)) or 1
            rows = nf + (1 if Htop - Hmain >= 2.5 and fits(nf, Htop - 0.6) else 0)
            if (b["plan"] or 0) >= 60 and Htop >= 8.5:
                rows = max(rows, sum(1 for i in range(3) if fits(i, Htop - 0.4)))
            rows = max(1, min(rows, 4))
            nf = rows
        else:
            nf = max(1, int(round((Hmain - P["top"] - P["gh"]) / P["fh"])) + 1)
            if nf > 1:
                P["fh"] = (Hmain - P["top"] - P["gh"]) / (nf - 1)
            else:
                P["gh"] = max(2.5, Hmain - P["top"])
        warm = P["wall"][0] - P["wall"][2]
        import hashlib

        seed = (
            int(pid[:8], 16)
            if all(c in "0123456789abcdefABCDEF" for c in pid[:8])
            else int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)
        )
        mat = (
            ("clapboard" if (seed >> 24) % 3 else "vinyl")
            if kind == "house"
            else (
                "brick"
                if warm > 0.07
                else "stone"
                if P["wall"].mean() > 0.62
                else "concrete"
            )
        )
        ppm_v = min(FPX / P["bay"], 4096 / max(Htop, 1))
        strip = draw_strip(kind, P, Htop, ppm_v, SWD, mat, seed, rows)
        jb = io.BytesIO()
        Image.fromarray(strip).save(jb, "JPEG", quality=90)
        report = dict(
            type=kind,
            geometry=b["geom"],
            eave_m=round(Hmain, 1),
            floors=nf,
            storey_m=round(P["fh"], 2),
            ground_storey_m=round(P["gh"], 2),
            bay_m=P["bay"],
            window_share=round(P["wfrac"], 2),
            wall_rgb=[int(v * 255) for v in P["wall"]],
            glass_rgb=[int(v * 255) for v in P["glass"]],
            material=mat if SWD else "plain",
            sources=src,
        )
        prims = []
        enu = lambda p: self.frame.enu(p.reshape(-1, 3))
        yup = lambda e: np.c_[e[:, 0], e[:, 2], -e[:, 1]]
        # --- roofs: lean-corrected ortho where visible, else flat roof colour
        bc = np.array(
            [
                [1 / 3, 1 / 3, 1 / 3],
                [0.7, 0.15, 0.15],
                [0.15, 0.7, 0.15],
                [0.15, 0.15, 0.7],
            ]
        )
        pts = np.einsum("pj,tjd->tpd", bc, rt).reshape(-1, 3)
        r, c = self.zcell(pts[:, :2] + k[None] * (pts[:, 2:3] - b["zb"]))
        vis = (pts[:, 2] >= ZB[self.primary][r, c] - 0.5).reshape(-1, 4).sum(1) >= 3
        uv = rt.reshape(-1, 3)
        projected = uv[:, :2] + k[None] * (uv[:, 2:3] - b["zb"])
        vis &= np.isfinite(self.sample(O8, projected)).all(1).reshape(-1, 3).all(1)
        if vis.any():
            tt = rt[vis].reshape(-1, 3)
            cc, rr = self.to_px(tt[:, :2] + k[None] * (tt[:, 2:3] - b["zb"]))
            c0, c1 = (
                max(int(np.floor(cc.min())) - 2, 0),
                min(int(np.ceil(cc.max())) + 3, W),
            )
            r0, r1 = (
                max(int(np.floor(rr.min())) - 2, 0),
                min(int(np.ceil(rr.max())) + 3, H),
            )
            crop = np.moveaxis(O8[:, r0:r1, c0:c1], 0, -1)
            h0, w0 = crop.shape[:2]
            sc = min(1.0, 2048 / max(h0, w0))
            if sc < 1:
                crop = np.asarray(
                    Image.fromarray(crop).resize(
                        (max(1, int(w0 * sc)), max(1, int(h0 * sc))),
                        Image.Resampling.BOX,
                    )
                )
            jr = io.BytesIO()
            Image.fromarray(crop).save(jr, "JPEG", quality=85)
            m = g.material(g.image(jr.getvalue()), name="roof_" + pid[:8])
            p, u_, idx = gltfw.weld(
                yup(enu(tt)),
                np.c_[(cc + 0.5 - c0) / (c1 - c0), (rr + 0.5 - r0) / (r1 - r0)],
            )
            prims.append(dict(pos=p, uv=u_, idx=idx, mat=m))
        if (~vis).any():
            p, idx = gltfw.weld(yup(enu(rt[~vis].reshape(-1, 3))))
            prims.append(
                dict(
                    pos=p,
                    idx=idx,
                    mat=g.material(None, color=(*roof_col, 1), name="roof_flat"),
                )
            )
        # --- walls: u = whole bays per face, v = ground .. top of the building
        if len(wt):
            TAN, S0, LEN = wall_faces(wt, wn)
            nb = np.maximum(1, np.round(LEN / P["bay"]))
            bw = LEN / nb
            pp = wt.reshape(-1, 3)
            s = np.einsum("ij,ij->i", pp[:, :2], np.repeat(TAN, 3, 0))
            u = (s - np.repeat(S0, 3)) / np.maximum(np.repeat(bw, 3), 1e-9)
            u = np.where(
                np.repeat(LEN, 3) < 0.6 * P["bay"], 0.03, u
            )  # slivers: plain wall
            if pid in FP:  # walls on the roofprint outline: bays along the outline
                ur, rl, dist = ring_uv(FP[pid], wt, P["bay"])
                on = np.repeat(dist < 0.8, 3)
                ur = np.where(rl < 0.6 * P["bay"], 0.03, ur)
                u = np.where(on, ur, u)
            v = (b["zb"] + Htop - pp[:, 2]) / Htop
            sh = np.repeat(0.7 + 0.3 * np.clip(wn @ SUN, 0, 1), 3)
            ti = g.image(jb.getvalue(), "image/jpeg", repeat=True)
            g.samplers[-1]["wrapT"] = 33071  # repeat across, clamp up/down
            p, u_, col, idx = gltfw.weld(yup(enu(wt)), np.c_[u, v], np.c_[sh, sh, sh])
            prims.append(
                dict(
                    pos=p,
                    uv=u_,
                    col=col,
                    idx=idx,
                    mat=g.material(ti, name="facade_" + pid[:8]),
                )
            )
        g.mesh(
            prims,
            name=pid,
            extras=dict(parent_id=pid, type=kind, floors=nf, geometry=b["geom"]),
        )
        report.update(
            roof_rgb=(roof_col * 255).astype(int).tolist(),
            source=b["src"],
            lean={str(y): v.tolist() for y, v in b["k"].items()},
        )
        return report
