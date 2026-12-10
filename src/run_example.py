"""
Run the complete workflow on the bundled example (cross-section cs_O62,7).

Inputs (public BRO data, tracked in git; same layout as data/):
    example/cs_guide.csv                    one cross-section
    example/profiles/cs_O62,7_profile.csv
    example/raw/coordinates.csv             RD coordinates of the 4 tests
    example/raw/cpts/                       1 CPT (.gef)
    example/raw/cpt_xml/                    the same CPT as BRO .xml (reference for the borehole comparison)
    example/raw/boreholes/                  3 boreholes (BRO .xml)

Outputs go to res/example/ (same layout as res/): borehole_ic/ and cross_sections/cs_O62,7/{1_input,2_schemagan}.

Steps:
    A. src/run_borehole_to_ic_profile.py   borehole -> synthetic Ic, compared with the nearby CPT
    1. src/run_cross_section_plot.py       borehole -> Ic, cross-section plot, SchemaGAN input
    2. src/run_schemagan_generation.py     SchemaGAN prediction + ground-surface mask
       (skipped with a message if the model is not downloaded yet)

Run from the repository root:
    python src/run_example.py
    python src/run_example.py --skip-schemagan
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "example"
DEFAULT_OUTPUT = REPO_ROOT / "res" / "example"
DEFAULT_MODEL = REPO_ROOT / "data" / "models" / "schemaGAN.h5"


def run(args: list[str]) -> None:
    command = [sys.executable, *args]
    print("\n>>> " + " ".join(f'"{a}"' if " " in a or "," in a else a for a in command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help=f"Output folder (default {DEFAULT_OUTPUT}).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"SchemaGAN model (default {DEFAULT_MODEL}).")
    parser.add_argument("--skip-schemagan", action="store_true", help="Only run step 1 (no TensorFlow needed).")
    parser.add_argument("--seed", type=int, default=42, help="SchemaGAN random seed (default 42, reproducible).")
    args = parser.parse_args(argv)

    cs_out = args.output_dir / "cross_sections"
    if cs_out.exists():
        shutil.rmtree(cs_out)

    run([
        str(REPO_ROOT / "src" / "run_borehole_to_ic_profile.py"),
        "--cpt-xml", str(EXAMPLE_DIR / "raw" / "cpt_xml" / "CPT000000061801.xml"),
        "--borehole-xml", *[str(p) for p in sorted((EXAMPLE_DIR / "raw" / "boreholes").glob("*.xml"))],
        "--output-dir", str(args.output_dir / "borehole_ic"),
    ])

    run([
        str(REPO_ROOT / "src" / "run_cross_section_plot.py"),
        "--data-root", str(EXAMPLE_DIR),
        "--out-root", str(args.output_dir),
    ])

    cs_folder = cs_out / "cs_O62,7"
    if args.skip_schemagan:
        print("\nSkipping SchemaGAN (--skip-schemagan).")
    elif not args.model.exists():
        print(
            f"\nSchemaGAN model not found at {args.model}; skipping step 2.\n"
            "Download it with:  python src/download_schemagan_model.py\n"
            "and run this script again."
        )
    else:
        run([
            str(REPO_ROOT / "src" / "run_schemagan_generation.py"),
            "--cs-folder", str(cs_folder),
            "--model", str(args.model),
            "--seed", str(args.seed),
        ])

    print(f"\nDone. Results are in {args.output_dir}")
    for folder in (args.output_dir / "borehole_ic", cs_folder):
        print(f"  {folder.relative_to(args.output_dir)}{os.sep}")
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            print(f"    {path.relative_to(folder)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
