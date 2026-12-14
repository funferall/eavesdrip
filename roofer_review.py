"""Paired viewer for native full and withheld runs. All elevations are in metres."""

from pathlib import Path
import json, csv, argparse
import numpy as np
from roofer_score import cityseq, parse
from roofer_trial import outlines
from tiles import Mosaic


def read(folder):
    with (folder / "scores.csv").open() as f:
        return {
            r["PARENT_ID"]: r
            for r in csv.DictReader(f)
            if r["state"] == "ok" and int(r["joint"]) >= 25
        }


def views(folder, eaves, ids):
    with (eaves / "volumes.jsonl").open() as f:
        base = {o["PARENT_ID"]: o for o in map(json.loads, f) if o["PARENT_ID"] in ids}
    result = {}
    for uid, _, obj, v in cityseq(folder):
        if uid not in ids:
            continue
        f, n, *_ = parse(obj, v)
        left = [
            (np.array(part["xyz"]), part["faces"], part["attributes"]["ROOF_N"])
            for part in base[uid]["pieces"]
        ]
        result[uid] = (
            left,
            [
                (
                    v[np.unique(f)],
                    np.unique(f.ravel(), return_inverse=True)[1]
                    .reshape(-1, 3)
                    .tolist(),
                    n,
                )
            ],
        )
    return result


def gallery(a):
    scores = [read(a.full), read(a.gap)]
    ids = sorted(
        k
        for k in scores[0].keys() & scores[1].keys()
        if 100 < float(scores[0][k]["area_m2"]) < 920
    )
    if not ids:
        raise ValueError("no common examples")
    prior = [
        "a16d3dce09dcb70e45f7",
        "4f0bc99dabee252aa304",
        "ac9ac82a0cf78499bac3",
        "914c7d0ea2b7225ab017",
    ]
    take = [k for k in prior if k in ids]
    for rows in scores:
        order = sorted(ids, key=lambda k: float(rows[k]["r_minus_e"]))
        for i in np.linspace(0.025, 0.975, 9):
            k = order[round((len(ids) - 1) * i)]
            if k not in take:
                take.append(k)
    plans = outlines(a.root)
    holes = json.loads((a.root / "holes.json").read_text())
    runs = [views(a.native, a.eaves, take), views(a.native_gap, a.eaves_gap, take)]
    db = [json.loads(p.read_text()) for p in a.cache.glob("*/info.json")]
    examples = []
    for key in take:
        p = plans[key]
        cloud = Mosaic(a.cache, db, p.bounds).query(p.bounds)
        q = cloud[cloud[:, 3] == 6, :3]
        import shapely as sh

        q = q[sh.contains_xy(p, *q[:, :2].T)]
        x, y, r = holes[key]
        missing = np.round(np.linalg.norm(q[:, :2] - [x, y], axis=1), 6) < r
        side = np.diff(np.array(p.minimum_rotated_rectangle.exterior.coords), axis=0)
        dx, dy = side[np.argmax(np.linalg.norm(side, axis=1))]
        yaw = -np.arctan2(dy, dx) - 0.45
        pos = np.vstack(
            [mesh[0] for run in runs for scene in run[key] for mesh in scene]
        )
        center = (pos.max(0) + pos.min(0)) * 0.5
        span = 2 * np.linalg.norm(pos - center, axis=1).max()

        def mesh(data):
            return [
                dict(v=np.round(v - center, 5).tolist(), f=f, n=n, hot=False)
                for v, f, n in data
            ]

        pair = []
        for run, score in zip(runs, scores):
            left, right = run[key]
            row = score[key]
            pair.append(
                dict(
                    left=mesh(left),
                    right=mesh(right),
                    **{
                        k: float(row[k])
                        for k in (
                            "e_mae",
                            "r_mae",
                            "joint",
                            "e_volume",
                            "r_volume",
                            "r_roofs",
                            "e_tri",
                            "r_tri",
                        )
                    }
                )
            )
        examples.append(
            dict(
                id=key,
                center=center.tolist(),
                span=span,
                width=span,
                full=[0, 0, 0],
                yaw=yaw,
                radius=r,
                pair=pair,
                pts=np.round(q[:: max(1, len(q) // 3500)] - center, 3).tolist(),
                test=np.round(q[missing] - center, 3).tolist(),
            )
        )
    src = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    src = (
        src.replace("05</b>", "08</b>")
        .replace("Roof details in place", "Eavesdrip vs. Roofer")
        .replace(
            "Massachusetts · LiDAR roof geometry", "Northampton · Eavesdrip and Roofer"
        )
    )
    src = src.replace(
        '<label id="foldlabel" hidden><input type="checkbox" id="folds" checked> Ridges &amp; valleys</label>',
        '<label><input type="checkbox" id="masked"> Hide a roof patch</label>',
    ).replace("if($('folds').checked)", "if(false)")
    src = src.replace(
        "VERTICAL ERROR  /  AUDIT POINTS", "MEAN ABSOLUTE HEIGHT ERROR"
    ).replace(" Roof returns", " Show points")
    src = (
        src[: src.index("<footer>")]
        + """<footer>Drag to rotate both models. Each uses its own exported geometry with identical lighting. Select “Hide a roof patch” to rebuild the comparison from the masked runs. In that view, gold dots mark the withheld returns used for scoring. In the full view, they sample observed returns. Error uses common coverage only. Volumes include different ground estimates. The gallery includes earlier examples and a spread of wins and losses across both tests. <p id="key"></p></footer></main>
"""
        + src[src.index("<script>") :]
    )
    src = src[: src.index("function form")] + """
D.forEach((o,i)=>$('select').add(new Option(String(i+1).padStart(2,'0')+'  /  '+o.id.slice(0,8),i)));
function load(i){
index=(i+D.length)%D.length;let item=D[index],gap=$('masked').checked;
let row=item.pair[gap?1:0];e={...item,...row,pts:gap?item.test:item.pts,r:{strategy:'compare'}};
$('select').value=index;
$('coords').textContent='UTM metres   /   '+e.center.slice(0,2).map(x=>fmt(x,1)).join('   ');
$('aTitle').textContent='Eavesdrip V7';
$('bTitle').textContent='Roofer 1.0';
$('aN').textContent=fmt(row.e_volume,1)+' m³';
$('bN').textContent=fmt(row.r_volume,1)+' m³';
$('tag').textContent='MODEL '+String(index+1).padStart(2,'0')+'   /   '+D.length;
$('name').textContent=gap?'Hidden patch · '+fmt(2*item.radius)+' m across':'Full survey';
$('note').textContent=(gap?'Both engines were refit after removing the points in the disk.':'Both engines used the same LiDAR-derived outline.')+' Roofer generated '+row.r_roofs+' roof polygons. The two meshes have '+row.e_tri+' and '+row.r_tri+' roof triangles.';
$('stat').textContent=fmt(row.e_mae*100,1)+' vs. '+fmt(row.r_mae*100,1)+' cm';
$('detail').textContent='Eavesdrip and Roofer, respectively, across '+row.joint.toLocaleString()+(gap?' hidden returns.':' observed interior returns used in reconstruction.');
$('key').textContent='Parent '+e.id;
reset()}
$('masked').onchange=()=>{let pose=[yaw,tilt,scale];load(index);[yaw,tilt,scale]=pose;render()};
""" + src[src.index("function reset") :]
    src = src.replace("$('folds').onchange=", "").replace("e.r.strategy?1.25:1", "1.16")
    src = src[: src.index("if(false){")] + src[src.index("if($('returns').checked)") :]
    # Every non-roof face uses neutral wall shading, including vertical step faces.
    src = src.replace("m<2*obj.n?[133,157,165]:", "")
    a.out.write_text(
        src.replace(
            "/*EXAMPLES*/", json.dumps(examples, separators=(",", ":"), allow_nan=False)
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in [
        "root",
        "cache",
        "full",
        "gap",
        "eaves",
        "eaves_gap",
        "native",
        "native_gap",
        "out",
    ]:
        p.add_argument(name, type=Path)
    gallery(p.parse_args())
