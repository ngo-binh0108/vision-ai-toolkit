"""Download a few sample photos from the COCO 2017 validation set into samples/.

Usage: python scripts/download_samples.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

SAMPLES = {
    "cats.jpg": "http://images.cocodataset.org/val2017/000000039769.jpg",
    "cooking.jpg": "http://images.cocodataset.org/val2017/000000397133.jpg",
    "street.jpg": "http://images.cocodataset.org/val2017/000000252219.jpg",
    "skateboard.jpg": "http://images.cocodataset.org/val2017/000000087038.jpg",
    "kitchen.jpg": "http://images.cocodataset.org/val2017/000000037777.jpg",
    "bike.jpg": "http://images.cocodataset.org/val2017/000000174482.jpg",
}


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "samples"
    out_dir.mkdir(exist_ok=True)
    failed = 0
    for name, url in SAMPLES.items():
        target = out_dir / name
        if target.exists():
            print(f"exists   {target.name}")
            continue
        try:
            urllib.request.urlretrieve(url, target)
            print(f"saved    {target.name}")
        except Exception as exc:
            failed += 1
            print(f"failed   {name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
