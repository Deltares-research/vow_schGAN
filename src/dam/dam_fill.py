"""SchemaGAN fill of the DAM lines, 2025 method: one 512-column section, 64 rows, 3 vertical windows, ground mask.

For every usable line of res/dam/augment/plan.csv (made by dam_augment.py):
  1. Paint the 6 columns (real anchors and copies) into a 64 x 512 matrix: the window of the plan spans the 512 columns,
     the rows span the highest DAM ground in the window down to the deepest anchor column (equal elevation steps).
     Each column is one pixel wide; Ic = 0 where there is no data (below a short column, above the local DAM ground).
  2. SchemaGAN on 3 vertical windows of 32 rows (stride 16, 50 % overlap); overlapping rows are averaged.
  3. Mask: cells above the DAM ground line are set to NaN.
A real borehole column (kind "test" in the plan) is built from its BRO XML with the NEN 5104 to Ic conversion.

Outputs (res/dam/fill/<dike>_<location>): fill_raw.csv, fill_masked.csv (64 x 512), axes.json, fill.png
Run: .venv\\Scripts\\python.exe src\\dam\\dam_fill.py Oost:64.4        (several lines, or --all)
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from modules.visualization import create_ic_class_colormap  # noqa: E402
from modules.borehole_ic.file_lookup import find_file, index_files  # noqa: E402
from modules.cross_section.cs_data import build_ic_profile  # noqa: E402

N_ROWS, N_COLS, WINDOW_ROWS, STRIDE = 64, 512, 32, 16
IC_MAX = 4.3  # Ic 0..4.3 is scaled to -1..1 for the model
DAM_ROOT = REPO_ROOT / "data" / "DAM"
OUT_ROOT = REPO_ROOT / "res" / "dam" / "fill"
PROJECTS = {"Oost": "DAM BPO2", "West": "DAM BPW2"}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("lines", nargs="*", help="lines as Dike:location, e.g. Oost:64.4")
parser.add_argument("--all", action="store_true", help="all usable lines")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

plan = pd.read_csv(REPO_ROOT / "res" / "dam" / "augment" / "plan.csv", dtype={"location": str})
guide = pd.read_csv(REPO_ROOT / "res" / "dam" / "dam_guide.csv", dtype={"location": str})
plan = plan[plan["status"] == "ok"]
if not args.all:
    wanted = [tuple(a.split(":")) for a in args.lines]
    plan = plan[[(d, l) in wanted for d, l in zip(plan["dike"], plan["location"])]]

tf.random.set_seed(args.seed)
np.random.seed(args.seed)
model = load_model(REPO_ROOT / "data" / "models" / "schemaGAN.h5", compile=False)
cmap, vmin, vmax = create_ic_class_colormap()


def read_surfacelines(path):
    """Return {location id: (n x 3 array of x, y, z)} from a DAM surfacelines.csv."""
    lines = {}
    for text in path.read_text().splitlines()[1:]:
        values = [v for v in text.split(";") if v != ""]
        lines[values[0]] = np.array(values[1:], dtype=float).reshape(-1, 3)
    return lines


borehole_index = index_files(REPO_ROOT / "data" / "raw" / "boreholes", {".xml"})
surface = {d: read_surfacelines(DAM_ROOT / f / "csv" / "surfacelines.csv") for d, f in PROJECTS.items()}

for p in plan.itertuples():
    columns = [c.split(":") for c in p.columns.split("; ")]  # [pos, kind, (name)]

    # DAM ground along the line (distance from the start, as in dam_augment.py)
    xyz = surface[p.dike][p.location]
    dist = np.r_[0, np.cumsum(np.hypot(*np.diff(xyz[:, :2], axis=0).T))]
    # Window and rows: top = highest ground inside the window, bottom = deepest anchor column
    row = guide[(guide["dike"] == p.dike) & (guide["location"] == p.location)].iloc[0]
    anchors = {"front": pd.read_csv(REPO_ROOT / row["front_column_csv"]), "back": pd.read_csv(REPO_ROOT / row["back_column_csv"])}
    start, end = p.window_start_m, p.window_end_m
    inside = (dist >= start) & (dist <= end)
    y_top = float(xyz[inside, 2].max())
    y_bottom = min(a["elevation_m_nap"].min() for a in anchors.values())
    z_rows = y_top + np.arange(N_ROWS) / (N_ROWS - 1) * (y_bottom - y_top)
    x_cols = start + np.arange(N_COLS) / (N_COLS - 1) * (end - start)
    ground_cols = np.interp(x_cols, dist, xyz[:, 2])

    # Paint the 6 columns (one pixel each)
    grid = np.zeros((N_ROWS, N_COLS))
    painted = []
    for pos, kind, *name in [(float(c[0]), *c[1:]) for c in columns]:
        if kind == "test":
            # Real borehole: Ic from its own description, ground level from its XML (DAM ground if missing)
            path, _ = find_file(borehole_index, name[0])
            a, _ = build_ic_profile("borehole", path, float(np.interp(pos, dist, xyz[:, 2])))
            side = name[0]
        else:
            # Real anchors take their own column, a copy takes the nearest anchor (as in the plan figure)
            side = "front" if abs(pos - p.front_m) <= abs(pos - p.back_m) else "back"
            a = anchors[side]
        z, ic = a["elevation_m_nap"].values, a["ic"].values
        step = abs(z[0] - z[1])
        j = int(round((pos - start) / (end - start) * (N_COLS - 1)))
        values = np.zeros(N_ROWS)
        for i, zi in enumerate(z_rows):
            k = int(np.argmin(np.abs(z - zi)))
            if abs(z[k] - zi) <= step / 2 + 1e-9 and not np.isnan(ic[k]):
                values[i] = ic[k]  # no data above / below the column, no soil above its own ground
        values[z_rows > np.interp(pos, dist, xyz[:, 2])] = 0  # no soil above the local DAM ground
        grid[:, j] = values
        painted.append((pos, j, kind, side))

    # SchemaGAN on vertical windows, overlapping rows averaged
    acc, wts = np.zeros((N_ROWS, N_COLS)), np.zeros((N_ROWS, N_COLS))
    for r0 in range(0, N_ROWS - WINDOW_ROWS + 1, STRIDE):
        window = grid[r0:r0 + WINDOW_ROWS][None, :, :, None] / IC_MAX * 2 - 1
        pred = (model.predict(window, verbose=0)[0, :, :, 0] + 1) / 2 * IC_MAX
        acc[r0:r0 + WINDOW_ROWS] += pred
        wts[r0:r0 + WINDOW_ROWS] += 1
    raw = acc / wts

    # Ground mask
    masked = raw.copy()
    masked[z_rows[:, None] > ground_cols[None, :]] = np.nan

    out = OUT_ROOT / f"{p.dike}_{p.location.replace(',', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw).to_csv(out / "fill_raw.csv", index=False, header=False)
    pd.DataFrame(masked).to_csv(out / "fill_masked.csv", index=False, header=False)
    (out / "axes.json").write_text(json.dumps({
        "x_start_m": start, "x_end_m": end, "y_top_m": y_top, "y_bottom_m": y_bottom, "n_rows": N_ROWS, "n_cols": N_COLS,
        "columns": [{"pos_m": a, "pixel": b, "kind": c, "source": d} for a, b, c, d in painted], "seed": args.seed}, indent=1))

    # Figure: input columns (top) and masked fill (bottom)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    shown = np.where(grid > 0, grid, np.nan)
    for ax, data, title in [(axes[0], shown, "SchemaGAN input: 6 columns (1 pixel each)"),
                            (axes[1], masked, f"SchemaGAN fill (2025 method, 3 vertical windows, seed {args.seed}), masked at the DAM ground")]:
        ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest",
                  extent=[start, end, y_bottom, y_top])
        ax.plot(dist, xyz[:, 2], color="red", lw=1.5, label="DAM ground")
        ax.set_xlim(start, end)
        ax.set_ylim(y_bottom, y_top + 1)
        ax.set_ylabel("Elevation (m NAP)")
        ax.set_title(f"{p.dike} {p.location}: {title}")
    for pos, j, kind, side in painted:
        axes[1].axvline(pos, color="k", lw=0.6, ls=":" if kind == "copy" else "-")
    axes[1].set_xlabel("Distance along the DAM line (m)   (solid = real anchor or borehole, dotted = copy)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fill.png", dpi=110)
    plt.close(fig)
    print(f"{p.dike} {p.location}: written {out}")
