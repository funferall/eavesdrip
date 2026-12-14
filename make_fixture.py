"""Recreate the Northampton test strip from the verified public USGS tile."""

from pathlib import Path
from tempfile import TemporaryDirectory

import laspy

import download_sample


def make_fixture(sample=Path("sample"), folder=Path("fixture")):
    dest = folder / "Northampton-strip.laz"
    if dest.exists():
        raise FileExistsError(f"Already present: {dest}. Keep it or choose a fresh folder.")
    download_sample.main(sample)
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / dest.name
        with laspy.open(sample / download_sample.NAME) as src, laspy.open(
            path, mode="w", header=src.header
        ) as out:
            for q in src.chunk_iterator(1_000_000):
                select = (q.y >= 4_688_848) & (q.y < 4_689_000)
                if select.any():
                    out.write_points(q[select])
                    count += int(select.sum())
            if src.header.evlrs:
                out.write_evlrs(src.header.evlrs)
        if count != 4_198_398:
            raise ValueError(f"Unexpected number of points: {count}")
        path.rename(dest)
    print(f"Created {dest} with {count:,} returns")


if __name__ == "__main__":
    make_fixture()
