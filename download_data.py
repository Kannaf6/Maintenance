"""Download the NASA C-MAPSS archive and extract the FD001 files.

Primary source: NASA data catalog archive. Zenodo record is used as a fallback.
"""
from pathlib import Path
import io
import zipfile
import requests

OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)
URLS = [
    "https://data.nasa.gov/docs/legacy/CMAPSSData.zip",
    "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1",
]

def main():
    archive = None
    errors = []
    for url in URLS:
        try:
            print(f"Trying {url}")
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            if not response.content.startswith(b"PK"):
                raise ValueError("Response is not a ZIP archive.")
            archive = response.content
            print(f"Downloaded {len(archive):,} bytes.")
            break
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            print(f"Download failed: {exc}")
    if archive is None:
        raise RuntimeError(
            "Could not download dataset. Download CMAPSSData.zip manually from "
            "https://zenodo.org/records/15346912 and place it in data/raw/.\n"
            + "\n".join(errors)
        )
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        names = zf.namelist()
        wanted = {
            "train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt",
            "train_FD002.txt", "test_FD002.txt", "RUL_FD002.txt",
            "train_FD003.txt", "test_FD003.txt", "RUL_FD003.txt",
            "train_FD004.txt", "test_FD004.txt", "RUL_FD004.txt",
        }
        found = 0
        for name in names:
            short = Path(name).name
            if short in wanted:
                target = OUT / short
                target.write_bytes(zf.read(name))
                found += 1
        if found == 0:
            raise RuntimeError(
                "Archive downloaded, but expected CMAPSS text files were not found. "
                f"Archive members: {names[:15]}"
            )
    print(f"Extracted {found} dataset files into {OUT.resolve()}")
    print("FD001 is ready. Run: python train.py")

if __name__ == "__main__":
    main()
