"""Create a joinable per-building color table from a facade report."""

import argparse
import csv
import json
from pathlib import Path


def write_table(report, destination):
    records = json.loads(report.read_text(encoding="utf-8"))
    with destination.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "PARENT_ID", "WALL_R", "WALL_G", "WALL_B", "WALL_HEX", "WALL_SOURCE",
            "ROOF_R", "ROOF_G", "ROOF_B", "EAVE_M", "FLOORS_EST", "WEB_TILE",
        ])
        for key, item in records.items():
            rgb = item["wall_rgb"]
            writer.writerow([
                key, *rgb, "#{:02X}{:02X}{:02X}".format(*rgb), item["sources"]["wall"],
                *item["roof_rgb"], item["eave_m"], item["floors"], item["tile"],
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    write_table(args.report, args.destination)
