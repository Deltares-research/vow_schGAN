"""Run the whole pipeline from one place: edit the settings below, then run

    .venv\\Scripts\\python.exe src\\run_all.py

Steps (switch them on or off in STEPS), per cross-section of the guide:
    "input"    run_cross_section_plot.py      cross-section plot + model inputs (aug/noaug; SchemaGAN 512px, TabPFN grid) -> 1_input
    "fill"     run_schemagan_generation.py    SchemaGAN / TabPFN fill, one folder per run          -> 2_fill\\<method>_<variant>
    "layers"   modules.cross_section.cs_layers  soil layers + D-Stability model                    -> 3_layers
All outputs: res\\benchmark\\cross_sections\\<stem>\\. A section that fails is reported and the run continues.
"""

import subprocess
import sys
from pathlib import Path

# ============================== SETTINGS ==============================
SECTIONS = []        # cs_name values from data\cs_guide.csv; [] = every row of the guide
STEPS = ["input", "fill", "layers"]   # any of "input", "fill", "layers"
# What to fill: (method, input variant). schemagan: <aug|noaug>_<32px|64px>_512px (windows); tabpfn: <aug|noaug>_<64px|full>_grid (whole line).
# TabPFN needs TABPFN_TOKEN (see README).
RUNS = [("schemagan", "aug_32px_512px"), ("schemagan", "aug_64px_512px"),
        ("tabpfn", "aug_64px_grid"), ("tabpfn", "noaug_64px_grid")]

X_SPACING_M = 0.25                 # TabPFN grid: column width in m (wider automatically on very long lines, see README)
SEED = 42                          # None = random
PART = None                        # only one window of a split section, e.g. "1of2"; None = all
CALCULATE = False                  # layers step: also run the D-Stability Console (factor of safety)
LAYERS_RUNS = RUNS                 # runs that get a D-Stability model; a run without output is skipped
DSTABILITY_CONSOLE = r"C:\Program Files\Deltares\D-GEO Suite\D-Stability 2025.01\bin\D-Stability Console.exe"
# ======================================================================

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to sys.path

from modules.cross_section.cs_data import read_guide  # noqa: E402


def run_script(script, *args):
    """Run one of the step scripts in its own process (own TensorFlow session, errors stay contained)."""
    command = [sys.executable, str(REPO_ROOT / "src" / script), *[str(a) for a in args]]
    return subprocess.run(command, cwd=REPO_ROOT).returncode


def main():
    # Pick the cross-sections from the guide; the folder name is the profile file name without "_profile"
    guide = read_guide(REPO_ROOT / "data" / "cs_guide.csv")
    if SECTIONS:
        guide = guide[guide["cs_name"].str.strip().isin(SECTIONS)]
    summary = []

    for row in guide.itertuples():
        name = row.cs_name.strip()
        stem = Path(row.cs_profile).stem.removesuffix("_profile")
        cs_folder = REPO_ROOT / "res" / "benchmark" / "cross_sections" / stem
        print(f"\n################ {name}  ({cs_folder}) ################")

        # Step 1 may exit with code 1 on harmless GEF warnings, so success is judged by the files it wrote
        if "input" in STEPS:
            run_script("run_cross_section_plot.py", "--cs-name", name, "--x-spacing", X_SPACING_M)
        if not list((cs_folder / "1_input").glob("*_input_aug_32px_512px.csv")):
            summary.append((name, "no input written (no tests or missing data), skipped"))
            continue

        # Step 2: fill with the chosen runs
        if "fill" in STEPS:
            args = ["--cs-folder", cs_folder, "--run", *[f"{m}:{v}" for m, v in RUNS]]
            if SEED is not None:
                args += ["--seed", SEED]
            if PART:
                args += ["--part", PART]
            code = run_script("run_schemagan_generation.py", *args)
            summary.append((name, "fill finished" if code == 0 else f"fill failed (exit code {code})"))

        # Step 3: layers and D-Stability (imported here because it needs the d_series_parser package)
        if "layers" in STEPS:
            from modules.cross_section.cs_layers import make_layers
            for method, variant in LAYERS_RUNS:
                results = make_layers(cs_folder, method, variant, PART, CALCULATE, DSTABILITY_CONSOLE)
                if not results:
                    summary.append((name, f"layers {method}_{variant}: no filled output, skipped"))
                for section, n_layers, fos, error in results:
                    if error:
                        summary.append((section, f"layers {method}_{variant} failed: {error}"))
                    else:
                        summary.append((section, f"layers {method}_{variant}: {n_layers} layers"
                                                 + (f", factor of safety {fos:.2f}" if fos else "")))

    print("\n================ SUMMARY ================")
    for section, text in summary:
        print(f"{section}: {text}")


if __name__ == "__main__":
    main()
