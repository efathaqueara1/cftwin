"""Download the Virkler crack-growth data and write data/virkler/virkler.csv.

Source: the CRAN archive of the R package BaPreStoPro 0.1 (GPL >= 2), which
distributes the data collected by B. M. Hillberry and published in Virkler,
Hillberry and Goel (1979). The data file is not redistributed with this
repository; this script fetches it on request.

Usage (from the repository root):

    python scripts/fetch_virkler.py
"""

from __future__ import annotations

import io
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cftwin.datasets import rdata_frame_to_csv  # noqa: E402

URL = "https://cran.r-project.org/src/contrib/Archive/BaPreStoPro/BaPreStoPro_0.1.tar.gz"
MEMBER = "BaPreStoPro/data/Virkler.RData"


def main() -> None:
    target = ROOT / "data" / "virkler" / "virkler.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        member = tar.extractfile(MEMBER)
        if member is None:
            raise SystemExit(f"{MEMBER} not found in the archive")
        payload = member.read()
    with tempfile.TemporaryDirectory() as tmp:
        rdata = Path(tmp) / "Virkler.RData"
        rdata.write_bytes(payload)
        rows, specimens = rdata_frame_to_csv(rdata, target)
    print(f"wrote {target} ({rows} crack lengths x {specimens} specimens)")


if __name__ == "__main__":
    main()
