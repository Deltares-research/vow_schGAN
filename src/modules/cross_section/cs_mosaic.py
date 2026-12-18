"""Mosaic of the SchemaGAN results of the windows of one long cross-section.

Every window keeps its own frame (own top, own cell size), so each one uses the full 32 x 512 resolution.
The mosaic resamples them onto one common grid in real coordinates (distance along the line, m NAP):
- cell size = the finest cell width / height of the windows (nothing is coarsened),
- where windows overlap, each column is taken from the window whose centre is nearest, so the switch
  happens halfway through the overlap,
- cells outside every window, or above the ground surface (masked), are empty (NaN).
"""

import json
from pathlib import Path
from typing import List

import numpy as np

from .cs_mask import ground_at_columns, read_frame


def build_mosaic(frames: List[dict], masked: List[np.ndarray]):
    """Resample the masked windows onto one grid. Returns (mosaic, info dict)."""
    # Common extent: union of the windows, with the finest cell size so no window loses resolution
    left = min(f["left_m"] for f in frames)
    right = max(f["right_m"] for f in frames)
    top = max(f["top_m_nap"] for f in frames)
    bottom = min(f["bottom_m_nap"] for f in frames)
    dx = min(f["col_width_m"] for f in frames)
    dy = min((f["top_m_nap"] - f["bottom_m_nap"]) / f["n_rows"] for f in frames)
    n_cols = int(np.ceil((right - left) / dx))
    n_rows = int(np.ceil((top - bottom) / dy))

    # Cell centres of the common grid (x along the line, y in m NAP, row 0 at the top)
    x = left + (np.arange(n_cols) + 0.5) * dx
    y = top - (np.arange(n_rows) + 0.5) * dy

    # For every column pick the covering window whose centre is nearest (switch halfway through overlaps)
    centres = np.array([(f["left_m"] + f["right_m"]) / 2.0 for f in frames])
    covers = np.array([(x >= f["left_m"]) & (x <= f["right_m"]) for f in frames])
    owner = np.where(covers, np.abs(x[None, :] - centres[:, None]), np.inf).argmin(axis=0)

    # Fill the grid window by window with nearest-cell sampling of its masked matrix
    mosaic = np.full((n_rows, n_cols), np.nan)
    for i, (f, m) in enumerate(zip(frames, masked)):
        cols = np.flatnonzero((owner == i) & covers[i])
        if not len(cols):
            continue
        # Source cell (column, row) in the window matrix for each mosaic cell
        src_col = np.clip(np.floor((x[cols] - f["left_m"]) / f["col_width_m"]).astype(int), 0, f["n_cols"] - 1)
        row_h = (f["top_m_nap"] - f["bottom_m_nap"]) / f["n_rows"]
        src_row = np.floor((f["top_m_nap"] - y) / row_h).astype(int)
        # Rows above the window top or below its bottom stay empty
        valid = (src_row >= 0) & (src_row < f["n_rows"])
        block = np.full((n_rows, len(cols)), np.nan)
        block[valid, :] = m[src_row[valid]][:, src_col]
        mosaic[:, cols] = block

    info = {"left_m": left, "right_m": right, "top_m_nap": top, "bottom_m_nap": bottom,
            "n_cols": n_cols, "n_rows": n_rows, "col_width_m": dx, "row_height_m": dy,
            "windows": [{"left_m": f["left_m"], "right_m": f["right_m"]} for f in frames]}
    return mosaic, info


def write_mosaic(input_folder: Path, output_folder: Path, stem: str, stems: List[str], run: str, variant: str):
    """Build and save the mosaic of the windows `stems` (their step-2 outputs of `run`, e.g. 'schemagan_aug', must exist).

    `variant` ('aug' / 'noaug') selects the frame json in input_folder. Returns the file paths."""
    from matplotlib.colors import Normalize

    from ..visualization import IC_SOIL_CLASSES, create_ic_class_colormap, ic_class_boundaries
    from .cs_plot import save_png
    import matplotlib.pyplot as plt

    # Load every window's frame and masked result, then resample them onto one grid
    frames = [read_frame(input_folder / f"{s}_frame_{variant}.json") for s in stems]
    masked = [np.genfromtxt(output_folder / f"{s}_{run}_output_masked.csv", delimiter=",") for s in stems]
    mosaic, info = build_mosaic(frames, masked)

    # Save the mosaic matrix and its frame (NaN = empty)
    csv_path = output_folder / f"{stem}_mosaic_masked.csv"
    np.savetxt(csv_path, mosaic, delimiter=",", fmt="%.4f")
    json_path = output_folder / f"{stem}_mosaic_frame.json"
    json_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    # Figure: continuous Ic on top, soil classes below, same extent
    extent = (info["left_m"], info["right_m"], info["bottom_m_nap"], info["top_m_nap"])
    cmap, vmin, vmax = create_ic_class_colormap()
    inner = ic_class_boundaries()
    names = [f"{code} {label}" for code, label, *_ in IC_SOIL_CLASSES]
    fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
    panels = [("viridis", Normalize(0.0, 4.3), "Ic (-)", None), (cmap, Normalize(vmin, vmax), "Ic classes", inner)]
    for ax, (cm, norm, label, ticks) in zip(axes, panels):
        mesh = ax.imshow(np.ma.masked_invalid(mosaic), cmap=cm, norm=norm, aspect="auto", interpolation="nearest",
                         extent=extent)
        # Per window: a bar along the bottom, its ground line and its test positions
        for k, (f, s) in enumerate(zip(frames, stems)):
            ax.axvspan(f["left_m"], f["right_m"], ymin=0.0, ymax=0.02, color="C0" if k % 2 == 0 else "C1", alpha=0.7)
            ground = ground_at_columns(input_folder / f["profile_csv"], f)
            centres = f["left_m"] + (np.arange(f["n_cols"]) + 0.5) * f["col_width_m"]
            ax.plot(centres, ground, color="black", linewidth=0.8)
            for c in f["data_columns"]:
                if not c["augmented"]:
                    xt = f["left_m"] + (c["column"] + 0.5) * f["col_width_m"]
                    ax.plot([xt], [info["top_m_nap"]], marker="v", markersize=4, color="black", clip_on=False)
        ax.set_ylabel("Elevation (m NAP)")
        cbar = fig.colorbar(mesh, ax=ax, pad=0.01, extend="both", ticks=ticks)
        cbar.set_label(label)
        # Name the soil classes next to the class colour bar
        if ticks is not None:
            for name, (_, _, lower, upper, _, _) in zip(names, IC_SOIL_CLASSES):
                cbar.ax.text(1.6, (lower + upper) / 2.0, name, transform=cbar.ax.get_yaxis_transform(),
                             ha="left", va="center", fontsize=7)
    axes[1].set_xlabel("Distance along line from A (m)   (blue / orange bars: windows; triangles: tests)")
    axes[0].set_title(f"Mosaic of {len(stems)} windows - {stem} - cell {info['col_width_m']:.1f} x {info['row_height_m']:.2f} m",
                      fontsize=10)
    fig.subplots_adjust(right=0.88, hspace=0.12)
    png_path = output_folder / f"{stem}_mosaic.png"
    save_png(fig, png_path)
    plt.close(fig)
    return [csv_path, json_path, png_path]
