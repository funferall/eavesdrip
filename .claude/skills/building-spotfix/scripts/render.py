"""Blender before/after render of one fix, with neighbours in white for context.

usage: python render.py WORKSPACE KEY FIX [--az 225] [--elev 32] [--zoom 1.0] [--samples 48]

--az is the compass direction the camera looks FROM (225 = from the south-west).
Writes WORKSPACE/renders/KEY__FIX.png (BEFORE left, AFTER right) and prints the path.
Takes about 1 to 2 minutes on CPU. Open the PNG and check the camera shows the building;
if it is hidden or cut off, rerun with another --az, --elev or --zoom.
"""

import argparse, json, math, os, shutil, subprocess, tempfile
from pathlib import Path

import numpy as np
import shapely as sh

from common import base, read_obj, ws_path, write_obj

BLENDER = os.environ.get("BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe")
BEFORE = (0.95, 0.55, 0.30)
AFTER = [(0.33, 0.62, 0.93), (0.45, 0.85, 0.80), (0.98, 0.80, 0.45), (0.85, 0.55, 0.85),
         (0.55, 0.85, 0.50), (0.95, 0.60, 0.65), (0.60, 0.70, 0.98), (0.98, 0.92, 0.55)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ws", type=Path)
    ap.add_argument("key")
    ap.add_argument("fix")
    ap.add_argument("--az", type=float, default=225)
    ap.add_argument("--elev", type=float, default=32)
    ap.add_argument("--zoom", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=48)
    a = ap.parse_args()
    ws = ws_path(a.ws)
    B = base(ws)
    fixdir = ws / "fixes" / a.key / a.fix
    after = [read_obj(p) for p in sorted(fixdir.glob("after_*.obj"), key=lambda p: int(p.stem.split("_")[1]))]
    if not after:
        raise SystemExit(f"no after_*.obj in {fixdir}")
    if a.key.startswith("RP"):
        fp = sh.union_all([sh.MultiPoint(V[:, :2]).convex_hull for V, _ in after])
        before = [B["meshes"][b] for b, p in B["plans"].items() if p.intersects(fp)]
        skip = {b for b, p in B["plans"].items() if p.intersects(fp)}
    else:
        fp = B["plans"][a.key]
        before = [B["meshes"][a.key]]
        skip = {a.key}
    allV = np.vstack([V for V, _ in after + before])
    c = np.array([fp.centroid.x, fp.centroid.y])
    zmin = float(np.percentile(allV[:, 2], 1))
    zmax = float(allV[:, 2].max())
    ext = max(fp.bounds[2] - fp.bounds[0], fp.bounds[3] - fp.bounds[1], 20)
    h = zmax - zmin
    radius = max(60.0, ext * 1.6)
    origin = np.array([c[0], c[1], zmin])
    tmp = Path(tempfile.mkdtemp(prefix="spotfix_"))
    try:
        ctx = [B["meshes"][b] for b, p in B["plans"].items()
               if b not in skip and p.distance(sh.Point(*c)) < radius]
        Vs, Fs, n = [], [], 0
        for V, F in ctx:
            Vs.append(V - origin)
            Fs.append(F + n)
            n += len(V)
        write_obj(tmp / "context.obj", np.vstack(Vs) if Vs else np.zeros((3, 3)),
                  np.vstack(Fs) if Fs else np.array([[0, 1, 2]]))
        bobjs, aobjs = [], []
        for i, (V, F) in enumerate(before):
            write_obj(tmp / f"b{i}.obj", V - origin, F)
            bobjs.append([str(tmp / f"b{i}.obj"), BEFORE])
        for i, (V, F) in enumerate(after):
            write_obj(tmp / f"a{i}.obj", V - origin, F)
            col = AFTER[0] if len(after) == 1 else AFTER[i % len(AFTER)]
            aobjs.append([str(tmp / f"a{i}.obj"), col])
        dist = (ext * 1.3 + h * 1.9) / a.zoom
        az, el = math.radians(a.az), math.radians(a.elev)
        cam = [dist * math.sin(az) * math.cos(el), dist * math.cos(az) * math.cos(el), h * 0.45 + dist * math.sin(el)]
        spec = dict(context=str(tmp / "context.obj"), ground=radius * 3, ground_z=-0.3,
                    cam=cam, target=[0, 0, h * 0.45], samples=a.samples, size=[1280, 900],
                    frames=[dict(objects=bobjs, out=str(tmp / "before.png")),
                            dict(objects=aobjs, out=str(tmp / "after.png"))])
        (tmp / "scene.json").write_text(json.dumps(spec))
        r = subprocess.run([BLENDER, "-b", "--factory-startup", "-P", str(Path(__file__).with_name("bl_scene.py")),
                            "--", str(tmp / "scene.json")], capture_output=True, text=True)
        if r.returncode or not (tmp / "after.png").exists():
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise SystemExit("blender failed")
        from PIL import Image, ImageDraw, ImageFont

        L, R = Image.open(tmp / "before.png").convert("RGB"), Image.open(tmp / "after.png").convert("RGB")
        out = Image.new("RGB", (L.width * 2 + 16, L.height), (255, 255, 255))
        out.paste(L, (0, 0))
        out.paste(R, (L.width + 16, 0))
        d = ImageDraw.Draw(out)
        try:
            f = ImageFont.truetype("arialbd.ttf", 34)
            s = ImageFont.truetype("arial.ttf", 22)
        except OSError:
            f = s = ImageFont.load_default()
        m = json.loads((fixdir / "metrics.json").read_text())
        d.text((24, 18), "BEFORE: eavesdrip", fill=(196, 80, 30), font=f)
        d.text((L.width + 40, 18), f"AFTER: spot fix ({m['method']})", fill=(30, 90, 190), font=f)
        d.text((24, 62), f"roof MAE {m['before'].get('mae_m')} m", fill=(60, 60, 60), font=s)
        d.text((L.width + 40, 62), f"roof MAE {m['after'].get('mae_m')} m, {m['pieces']} solid(s)",
               fill=(60, 60, 60), font=s)
        dst = ws / "renders" / f"{a.key}__{a.fix}.png"
        dst.parent.mkdir(exist_ok=True)
        out.save(dst)
        print(dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
