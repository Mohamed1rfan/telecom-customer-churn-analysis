"""Download the IBM Telco Customer Churn dataset into ``data/``.

Usage
-----
    python -m src.download_data
    python -m src.download_data --force

The download is verified against a known SHA-256 checksum and row count so a
truncated or unexpected file is never silently accepted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (  # noqa: E402
    DATA_URL,
    EXPECTED_DATA_SHA256,
    EXPECTED_ROW_COUNT,
    RAW_DATA_PATH,
    ensure_output_dirs,
)


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def download_dataset(
    destination: str | Path = RAW_DATA_PATH,
    force: bool = False,
    url: str = DATA_URL,
    expected_sha256: str = EXPECTED_DATA_SHA256,
) -> Path:
    """Download and verify the dataset, returning the saved file path."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not force:
        existing_hash = _sha256(destination.read_bytes())
        if existing_hash == expected_sha256:
            print(f"Dataset already present and verified: {destination}")
            return destination
        print(
            f"A file already exists at {destination}, but its checksum differs from "
            "the expected dataset. Re-run with --force to replace it."
        )
        return destination

    print(f"Downloading IBM Telco Customer Churn dataset from:\n  {url}")
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "churn-project/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            "Download failed. Check your internet connection or manually download "
            "the CSV as described in data/README.md."
        ) from exc

    actual_hash = _sha256(payload)
    if actual_hash != expected_sha256:
        raise ValueError(
            "Downloaded file failed checksum verification.\n"
            f"  expected: {expected_sha256}\n  actual:   {actual_hash}"
        )

    try:
        frame = pd.read_csv(io.BytesIO(payload))
    except Exception as exc:  # pragma: no cover - defensive
        raise ValueError(f"Downloaded file is not a readable CSV: {exc}") from exc

    if len(frame) != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ROW_COUNT} rows but downloaded {len(frame)} rows."
        )

    destination.write_bytes(payload)
    print(f"Saved {len(frame):,} rows x {frame.shape[1]} columns to: {destination}")
    print(f"SHA-256 verified: {actual_hash}")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing data file (after checksum verification).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_PATH,
        help="Destination CSV path (default: data/telco_customer_churn.csv).",
    )
    args = parser.parse_args()
    ensure_output_dirs()
    download_dataset(destination=args.output, force=args.force)


if __name__ == "__main__":
    main()
