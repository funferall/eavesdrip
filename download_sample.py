"""Download the unmodified pilot LAZ. Range resume, single transfer, checksum."""

from pathlib import Path
import sys, os, hashlib, time, urllib.request

NAME = "USGS_LPC_MA_Western_B24_18TXM694687.laz"
URL = (
    "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/LPC/Projects/MA_Western_B24/MA_Western_1_B24/LAZ/"
    + NAME
)
TOTAL = 263616594
SHA = "6904eb6521c5c6cce6ec139e86f9f34005ff6ac308333eec97e7d892d48fcf5b"


def main(folder):
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / NAME
    path = folder / (NAME + ".partial")
    if dest.exists():
        if checksum(dest) == SHA:
            print("Verified", dest)
            return
        raise FileExistsError(f"Different existing file at {dest}")
    for attempt in range(7):
        off = path.stat().st_size if path.exists() else 0
        if off >= TOTAL:
            break
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={off}-"})
            with urllib.request.urlopen(req, timeout=120) as response:
                if response.status == 206:
                    if (
                        response.headers.get("Content-Range")
                        != f"bytes {off}-{TOTAL-1}/{TOTAL}"
                    ):
                        raise ValueError("Unexpected response range")
                elif response.status != 200 or off:
                    raise ValueError("Host did not resume. Use the direct URL.")
                with path.open("ab") as f:
                    while data := response.read(1024 * 1024):
                        f.write(data)
                        print(f"\r{100*f.tell()/TOTAL:5.1f}%", end="", flush=True)
        except (OSError, TimeoutError) as e:
            print(e)
            time.sleep(min(120, 5 * 2**attempt))
    if not path.exists() or path.stat().st_size != TOTAL or checksum(path) != SHA:
        raise ValueError(
            "Download incomplete or differs from the pilot. Check the .partial file."
        )
    path.rename(dest)
    print("\nVerified", dest)


def checksum(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sample"))
