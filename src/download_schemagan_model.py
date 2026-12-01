"""
Download the trained SchemaGAN model (schemaGAN.h5) from Zenodo.

Source: SchemaGAN trained model, Zenodo record 13143431 (MIT licence),
https://zenodo.org/records/13143431

Run from the repository root:
    python src/download_schemagan_model.py
    python src/download_schemagan_model.py --output path\\to\\schemaGAN.h5
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

MODEL_URL = "https://zenodo.org/api/records/13143431/files/schemaGAN.h5/content"
MODEL_MD5 = "c8a496c8df03180b905961c78cff2549"
MODEL_SIZE = 268_217_328
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "models" / "schemaGAN.h5"


def md5_of(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(output: Path, force: bool = False) -> Path:
    if output.exists() and not force:
        if md5_of(output) == MODEL_MD5:
            print(f"Model already present and verified: {output}")
            return output
        print(f"Existing file {output} has a wrong checksum; downloading again.")

    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    print(f"Downloading {MODEL_URL}\n  -> {output} ({MODEL_SIZE / 1e6:.0f} MB)")
    with requests.get(MODEL_URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        done = 0
        with partial.open("wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
                done += len(chunk)
                print(f"\r  {done / 1e6:6.0f} / {MODEL_SIZE / 1e6:.0f} MB", end="", flush=True)
    print()

    checksum = md5_of(partial)
    if checksum != MODEL_MD5:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch: got {checksum}, expected {MODEL_MD5}")
    partial.replace(output)
    print(f"Saved and verified: {output}")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"Target file (default {DEFAULT_OUTPUT}).")
    parser.add_argument("--force", action="store_true", help="Download even if a verified file exists.")
    args = parser.parse_args(argv)
    download(args.output, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
