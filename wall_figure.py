"""Reproduce the Northampton case study from an owner folder with --walls."""

import sys, json, csv, shapefile
import numpy as np
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def main(root, output):
    uid = "9be742cf5b6b625a5e8a"
    folder = root / "facades"

    def find(name):
        return next(
            r
            for r in csv.DictReader((folder / name).open())
            if r["id"] == uid and r["used"] == "1"
        )

    w = find("buildings.csv")
    e = find("edges.csv")
    q = next(
        v
        for v in map(json.loads, (folder / "profiles.jsonl").open())
        if v["id"] == uid and str(v["edge"]) == e["edge"]
    )
    t, d, z, c, src = np.array(q["samples"]).T
    b = float(e["inset_m"])
    m = float(e["slope"])
    good = abs(d - b - m * t) <= 0.115

    def ring(file):
        with shapefile.Reader(str(file)) as shp:
            return np.array(
                next(
                    r.shape.points
                    for r in shp.iterShapeRecords()
                    if r.record.BID == uid
                )
            )

    p = ring(root / "outlines.shp")
    a = ring(folder / "scenario_outlines.shp")
    origin = p.min(0)
    ink = "#143541"
    teal = "#007b79"
    gold = "#cb5118"
    grey = "#6c8085"
    paper = "#f7f7f2"
    plt.rcParams.update(
        {
            "text.color": ink,
            "font.size": 11,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#a7bfbd",
            "xtick.color": grey,
            "ytick.color": grey,
        }
    )
    fig = plt.figure(figsize=(12, 7), facecolor=paper)

    def label(x, y, s, n=11, color=ink, weight="normal"):
        fig.text(x, y, s, size=n, color=color, weight=weight)

    label(
        0.045,
        0.935,
        "NORTHAMPTON     /     MASSACHUSETTS      •      CLASSIFIED LIDAR                                      WALL TEST     /     01",
        11,
        teal,
        "bold",
    )
    label(0.044, 0.851, "Where does the roof end and the wall begin?", 24, ink, "bold")
    label(
        0.045,
        0.792,
        "Two point-source IDs support a wall line about %.2f m inside the west eave. The other edges stay fixed."
        % b,
        13,
    )
    ax = fig.add_axes([0.045, 0.21, 0.30, 0.49], facecolor=paper)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.fill(*(p - origin).T, color="#ffcc98", ec=ink, lw=1.6)
    ax.fill(*(a - origin).T, color="#c8e4df", ec=ink, lw=1.4)
    ax.plot(
        np.array([float(e["x1"]), float(e["x2"])]) - origin[0],
        np.array([float(e["y1"]), float(e["y2"])]) - origin[1],
        lw=3.2,
        color=gold,
    )
    ax.text(5.3, 7, "Roof plan", ha="center", fontsize=13, weight="bold")
    ax.text(5.3, 5.9, "%.1f m²" % float(w["base_m2"]), ha="center")
    ax.plot([3, 8], [2.9, 2.9], color=ink, lw=2)
    ax.text(5.5, 1.96, "5 m", ha="center")
    ax.text(0.3, 13.5, "N", ha="center", weight="bold")
    ax.arrow(0.3, 12.0, 0, 0.57, head_width=0.29, head_length=0.4, color=ink)
    label(0.05, 0.716, "01    Roof plan and proposed cut", 12, weight="bold")
    label(0.39, 0.716, "02    Returns below the eave", 12, weight="bold")
    ax = fig.add_axes([0.455, 0.291, 0.494, 0.335], facecolor=paper)
    ax.grid(axis="y", color="#dfe6e3", lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, c=ink, lw=1, ls="--")
    ax.text(-5.11, -0.13, "Eave", size=10)
    ax.scatter(t[~good], d[~good], s=12, alpha=0.6, c="#a9b2b6", label="Excluded")
    for k, col in zip(sorted(set(src)), [teal, "#5472b8"]):
        j = good & (src == k)
        ax.scatter(t[j], d[j], s=21, c=col, alpha=0.8, lw=0, label="Source %d" % k)
    x = np.array([t[good].min(), t[good].max()])
    ax.plot(x, b + m * x, color=gold, lw=2, label="Fitted line")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.04, 1.005),
        ncol=4,
        fontsize=9,
        frameon=False,
        handlelength=1.25,
        columnspacing=1.5,
    )
    ax.set(
        xlabel="Distance along edge from midpoint (m)",
        ylabel="Inward offset (m)",
        xlim=(-5.2, 5.2),
        ylim=(-0.7, 1.45),
    )
    ax.spines[["top", "right"]].set_visible(False)
    label(
        0.045,
        0.143,
        "%.1f m³   →   %.1f m³    (%+.1f%%)"
        % (float(w["base_m3"]), float(w["alt_m3"]), float(w["delta_pct"])),
        15,
        ink,
        "bold",
    )
    label(
        0.423,
        0.144,
        "%s inliers span %.1f m along the edge and %.1f m vertically."
        % (e["n_in"], float(e["span_m"]), float(e["zspan_m"])),
        12,
        ink,
    )
    label(
        0.045,
        0.072,
        "Candidate "
        + uid
        + "     •     Only %.1f%% of the perimeter moved. Actual wall position and volume remain unverified."
        % (100 * float(w["edge_frac"])),
        10,
        grey,
    )
    fig.savefig(output, dpi=180)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
