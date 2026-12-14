"""Make a comparison plate from the measured samples and refits embedded by viewer.py."""

from pathlib import Path
import sys, json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb, LinearSegmentedColormap
from matplotlib.collections import PolyCollection
import numpy as np


def draw(ax, example, mode):
    e = example
    v0 = np.array(e["xyz"])
    tri = np.array(e["faces"])
    roof = e["roof_faces"]
    wall = tri[roof * 2 :]
    d = v0[wall[:, 1], :2] - v0[wall[:, 0], :2]
    dx, dy = d[np.argmax(np.linalg.norm(d, axis=1))]
    a = -np.arctan2(dy, dx) - 0.63
    el = 0.63
    rot = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    rot = rot @ np.array(
        [[1, 0, 0], [0, np.sin(el), -np.cos(el)], [0, np.cos(el), np.sin(el)]]
    )
    base = v0 @ rot
    v = np.array(e["masked"]["xyz"]) @ rot
    t = np.array(e["masked"]["faces"])
    n = e["masked"]["roof_faces"]
    minimum = base.min(0)
    maximum = base.max(0)
    pitch = maximum - minimum
    mid = (minimum + maximum) / 2
    span = max(pitch[0] * 1.18, pitch[1] * 1.85)
    ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2)
    ax.set_ylim(mid[1] - 0.32 * span, mid[1] + 0.32 * span)
    ax.set_aspect("equal")
    ax.axis("off")
    p = np.array(e["pts"])
    mask = e["test"]
    relative = np.array([mask["cx"], mask["cy"]], float) - np.array(e["center"][:2])
    disk = np.linalg.norm(p[:, :2] - relative, axis=1) < float(mask["radius_m"])
    if mode in [0, 1]:
        pts = p[(p[:, 3] == 6) & ((~disk) | (mode == 0)), :3] @ rot
        pts = pts[np.argsort(pts[:, 2])]
        heights = (pts @ rot.T)[:, 2]
        ax.scatter(
            *pts[:, :2].T,
            s=np.clip(3600 / len(pts), 1.25, 5),
            c=heights,
            cmap=LinearSegmentedColormap.from_list("roof", ["#378bba", "#5de6cd"]),
            alpha=0.95,
            linewidths=0,
        )
    if mode == 2:
        A, B, C = v[t].transpose(1, 0, 2)
        N = np.cross(B - A, C - A)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        j = np.argsort(v[t][:, :, 2].mean(axis=1))
        j = j[N[j, 2] > 1e-7]
        light = np.clip(0.72 + 0.44 * (N @ np.array([-0.48, 0.68, 0.42])), 0.36, 1.0)
        cols = (
            np.where(
                (np.arange(len(t)) < n)[:, None], to_rgb("#32b6b0"), to_rgb("#eee6d4")
            )
            * light[:, None]
        )
        ax.add_collection(
            PolyCollection(
                v[t[j], :2], facecolors=cols[j], edgecolors="face", linewidths=0.48
            )
        )
    if mode == 0 or mode == 2:
        pts = np.array(e["masked"]["hidden"]) @ rot
        ax.scatter(*pts[:, :2].T, s=2.5, c="#ffb84b", lw=0, alpha=0.95)


def figure(src, dst):
    payload = (
        Path(src).read_text(encoding="utf8").split("const D=")[1].split(";\nconst $")[0]
    )
    data = json.loads(payload)
    viable = [e for e in data["data"] if "masked" in e]
    simple = [
        e
        for e in viable
        if e["meta"]["method"] in ["gable", "hip4"]
        and e["meta"]["status"]
        and float(e["test"]["mae_m"]) < 0.12
    ]
    complex = [e for e in viable if e["meta"]["method"] == "mixed_TIN"]
    if not simple or not complex:
        raise ValueError("Need gable or hip and mixed roof samples with mask tests")
    simple.sort(key=lambda e: e["test"].get("coupled") != "1")
    ex = [simple[0], min(complex, key=lambda e: abs(float(e["test"]["mae_m"]) - 0.42))]
    fig = plt.figure(figsize=(13, 8.5), facecolor="#102935")
    c = "#f2f3ee"
    muted = "#aac2c8"
    gold = "#ffb84b"

    def label(x, y, s, size, color=c, bold=False):
        fig.text(
            x,
            y,
            s,
            ha="left",
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    label(0.042, 0.946, "Northampton   /   Roof reconstruction", 23, c, True)
    label(
        0.043,
        0.893,
        "Two selected buildings  ·  Gold points were withheld during the refit. No existing 2D roof outlines were used.",
        12,
        muted,
    )
    for i, title in enumerate(
        [
            "01    Measured roof",
            "02    Interior returns hidden",
            "03    Refit with hidden points overlaid",
        ]
    ):
        label(0.044 + 0.312 * i, 0.815, title, 11, c, True)
    for row, e in enumerate(ex):
        ypos = 0.508 - row * 0.364
        for i in range(3):
            draw(fig.add_axes([0.033 + 0.312 * i, ypos, 0.305, 0.295]), e, i)
        t = e["test"]
        kind = (
            e["meta"]["method"]
            .replace("mixed_TIN", "Mixed roof")
            .replace("hip4", "Hip")
            .capitalize()
        )
        label(0.044, ypos - 0.017, kind + "   /   " + e["id"][:8], 11, muted)
        label(
            0.356,
            ypos - 0.017,
            f"{int(t['n_hidden']):,} points   ·   {float(t['radius_m']):.1f} m radius",
            11,
            muted,
        )
        label(
            0.668,
            ypos - 0.017,
            f"Mean absolute error   {float(t['mae_m']):.2f} m",
            11,
            gold,
            True,
        )
        fig.add_artist(
            plt.Line2D(
                [0.042, 0.96],
                [ypos - 0.05] * 2,
                transform=fig.transFigure,
                color="#34505d",
                lw=1.0,
            )
        )
    label(
        0.043,
        0.048,
        "USGS 3DEP   /   MA Western B24   ·   18TXM694687   ·   Flown 2024, published 2025   ·   Each row uses a separate scale.",
        10,
        muted,
    )
    fig.savefig(dst, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    figure(sys.argv[1], sys.argv[2])
