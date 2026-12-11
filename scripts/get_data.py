"""Download and verify the official AI4I dataset used by this checkout."""
from hashlib import md5
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = ("https://archive.ics.uci.edu/static/public/601/"
       "ai4i+2020+predictive+maintenance+dataset.zip")
EXPECTED_MD5 = "f0adaa9c5e25366c6df1cc2684479871"
TARGET = Path(__file__).resolve().parents[1] / "data/raw/ai4i2020.csv"


def main():
    if TARGET.exists():
        if md5(TARGET.read_bytes()).hexdigest() != EXPECTED_MD5:
            raise SystemExit(f"{TARGET} exists with a different hash. Move it before fetching.")
        print(f"Verified existing {TARGET}")
        return

    with urlopen(URL, timeout=60) as response, ZipFile(BytesIO(response.read())) as archive:
        content = archive.read("ai4i2020.csv")
    if md5(content).hexdigest() != EXPECTED_MD5:
        raise SystemExit("The UCI CSV does not match the version pinned in this repository.")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_bytes(content)
    print(f"Downloaded and verified {TARGET}")


if __name__ == "__main__":
    main()
