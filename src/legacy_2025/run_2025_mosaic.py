"""Build the 2025-method SchemaGAN mosaic of cross-sections listed in data\\cs_guide.csv.

The 2025 pipeline (main_processing.py, steps 1-6) is used with one change: no cropping at the top. The window starts at
the highest CPT / borehole top and lower tops get Ic = 0 above them (2025 cut everything at the lowest top). The six
soil classes of IC_SOIL_CLASSES are used for the colours.
Pipeline: CPT data compressed to 64 px, 32-row depth
windows with 50 % vertical overlap, 6 CPTs per section with 2 shared, 10 % padding, weighted-average blending.

Inputs : data\\cs_guide.csv. CPT lines (names CPT...) are read from data\\raw\\cpts\\*.gef; borehole lines (names BHR...)
         from the Ic profiles that step 1 of the 2026 pipeline wrote (res\\benchmark\\cross_sections\\cs_x\\1_input).
Outputs: res\\benchmark\\cross_sections\\cs_x\\2_fill\\schemagan_2025ver\\ with the 2025 step folders, and
         cs_x_mosaic_2025ver.png / .csv. Seeds are random per section (as in 2025), so reruns differ slightly.
Run    : .venv\\Scripts\\python.exe src\\legacy_2025\\run_2025_mosaic.py Of_paral Wf_paral Ob_paral Wb_paral
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import config  # noqa: E402
import main_processing  # noqa: E402
from core.extract_data import compress_cpt_data, equalize_depth, fill_top_with_zeros, save_cpt_to_csv  # noqa: E402


def write_borehole_inputs(input_dir: Path, out_dir: Path):
    """Replace 2025 steps 1-2 for boreholes: write coordinates and the 64 px compressed Ic columns.

    Uses the 2025 equalise / compress / save functions on the Ic profiles of the 2026 step 1 (no augmented copies)."""
    # Union of the boreholes of all windows (neighbouring windows share boreholes)
    profiles = pd.concat([pd.read_csv(f) for f in sorted(input_dir.glob("*_ic_profiles_noaug.csv"))])
    tests = pd.concat([pd.read_csv(f) for f in sorted(input_dir.glob("*_tests_noaug.csv"))]).drop_duplicates("name")

    # One dict per borehole in the format of the 2025 CPT reader: elevation (m NAP) top-down and Ic
    data_cpts, coords = [], []
    for name, g in profiles.drop_duplicates(["name", "elevation_m_nap"]).groupby("name"):
        g = g.sort_values("elevation_m_nap", ascending=False)
        depth = g["elevation_m_nap"].tolist()
        data_cpts.append({"Name": name, "depth": depth, "depth_max": max(depth), "depth_min": min(depth),
                          "IC": g["ic"].tolist()})
        t = tests[tests["name"] == name].iloc[0]
        coords.append({"name": name, "x": t["x"], "y": t["y"], "fixed": "FALSE"})

    # Same sequence as the 2025 step 2, without cropping: the window starts at the highest top (lower tops get Ic = 0
    # above them), equalise the bottom, compress to 64 px with the mean
    y_top = max(c["depth_max"] for c in data_cpts)
    y_bottom = min(c["depth_min"] for c in data_cpts)
    compressed = compress_cpt_data(equalize_depth(fill_top_with_zeros(data_cpts), y_bottom), method="mean", n_pixels=64)

    (out_dir / "1_coords").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coords).to_csv(out_dir / "1_coords" / "cpt_coordinates.csv", index=False)
    save_cpt_to_csv(compressed, str(out_dir / "2_compressed_cpt"), "compressed_cpt_data_mean_64px.csv")
    (out_dir / "depth_range.json").write_text(json.dumps({"y_top_m": float(y_top), "y_bottom_m": float(y_bottom)}))


guide = pd.read_csv(ROOT / "data" / "cs_guide.csv")
for cs_name in sys.argv[1:]:
    row = guide[guide["cs_name"] == cs_name].iloc[0]
    tests = [t.strip() for t in row["cpts_in_cs"].split(",")]
    cs_dir = ROOT / "res" / "benchmark" / "cross_sections" / f"cs_{cs_name.lower()}"
    exp_dir = cs_dir / "2_fill" / "schemagan_2025ver"
    boreholes = tests[0].startswith("BHR")

    # Point the 2025 config at this line: experiment folder = <cs>\2_fill\schemagan_2025ver
    config.RES_DIR = cs_dir
    config.REGION, config.EXP_NAME = "2_fill", "schemagan_2025ver"
    config.SCHGAN_MODEL_PATH = ROOT / "data" / "models" / "schemaGAN.h5"
    config.RUN_STEP_1_GET_COORDS = config.RUN_STEP_2_PREPARE_CPTS = not boreholes
    config.RUN_STEP_7_MODEL_UNCERTAINTY = config.RUN_STEP_8_VALIDATION = config.RUN_STEP_9_LEAVEOUT_UNCERT = False
    config.COMPUTE_UNCERTAINTY = False

    # Start from a clean experiment folder (the 2025 steps write numbered subfolders into it)
    shutil.rmtree(exp_dir, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        if boreholes:
            write_borehole_inputs(cs_dir / "1_input", exp_dir)
        else:
            # The 2025 coordinate step moves files without coordinates, so it works on a copy of the CPT files
            for t in tests:
                shutil.copy(ROOT / "data" / "raw" / "cpts" / f"{t}.gef", tmp)
        config.CPT_FOLDER = Path(tmp)
        main_processing.main()

    # Final mosaic next to the other fill results
    for ext in ["png", "csv"]:
        shutil.copy(exp_dir / "6_mosaic" / f"original_mosaic.{ext}", exp_dir / f"cs_{cs_name.lower()}_mosaic_2025ver.{ext}")
    print(cs_name, "done:", exp_dir)
