"""Run SchemaGAN on a cross-section input matrix and mask the result above the ground surface.

Input (from `run_cross_section_plot.py`), in <cs-folder>\\1_input\\ (one set per section; a long
cross-section split into windows has one set per window, <stem>_1of2_..., <stem>_2of2_...;
all of them are processed, or one with --part 1of2):
    <stem>_schemagan_input.csv    32 x 512 matrix, Ic or 0
    <stem>_schemagan_frame.json   frame (top/bottom/cell size) and the profile CSV used for the ground
    (<cs-folder> = <out-root>\\cross_sections\\<stem>, e.g. res\\cross_sections\\cs_O62,7)

Steps:
    1. normalise Ic 0..4.3 -> -1..1 (same as the existing pipeline, core.utils.IC_normalization)
    2. SchemaGAN prediction (one pass). The generator keeps its Dropout layers active at inference
       (pix2pix design), so every run gives a slightly different realization; use --seed to reproduce one.
    3. de-normalise back to Ic
    4. mask: keep a cell when its centre is at or below the ground surface (masked = empty / NaN)

Outputs in <cs-folder>\\2_schemagan\\:
    <stem>_schemagan_output_raw.csv      32 x 512 Ic straight from the model (no mask)
    <stem>_schemagan_output_masked.csv   32 x 512 Ic, empty fields above the ground surface
    <stem>_schemagan_output.png          input | raw output | masked output, plus the masked result in m NAP
    <stem>_schemagan_classes_output.png  the same output in six soil-behaviour classes
                                         (modules/visualization.IC_SOIL_CLASSES: Robertson zones, all Ic < 2.05
                                         as sand, clay split at Ic 3.30 into 3a clay / 3b potential organic clay)
For a split cross-section, once every window has its output, also (named after <cs-folder>):
    <stem>_mosaic_masked.csv / _mosaic_frame.json / _mosaic.png
                                         all windows on one common grid in real coordinates (each window keeps
                                         its own frame; the finest cell size is used, overlaps switch halfway)

Run from the repository root (TensorFlow needs write access to C:\\Users\\<you>\\.keras):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7"
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --seed 42
Redraw only the class figure from existing outputs (no TensorFlow needed):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --classes-plot-only
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to sys.path

from modules.cross_section.cs_mask import apply_mask, ground_at_columns, read_frame, surface_mask, write_matrix  # noqa: E402
from modules.cross_section.cs_mosaic import write_mosaic  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "data" / "models" / "schemaGAN.h5"
IC_NORMALISATION_MAX = 4.3  # must match core.utils.IC_normalization / reverse_IC_normalization


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cs-folder", type=Path, default=None,
                        help="Cross-section output folder, e.g. res\\cross_sections\\cs_O62,7 (required)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"SchemaGAN .h5 model (default {DEFAULT_MODEL}).")
    parser.add_argument("--classes-plot-only", action="store_true",
                        help="Skip the model; redraw only <stem>_schemagan_classes_output.png from the existing output CSVs.")
    parser.add_argument("--part", default=None, metavar="1of2",
                        help="Only this window of a split cross-section (e.g. 1of2). Default: every section in 1_input.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for the generator's Dropout, for a reproducible realization. Default: random.")
    args = parser.parse_args()
    if args.cs_folder is None:
        available = sorted(p.name for p in (REPO_ROOT / "res" / "cross_sections").glob("cs_*"))
        parser.exit(2, "error: --cs-folder is required (the output folder of step 1 for one cross-section).\n"
                       "Example:\n"
                       '  .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --seed 42\n'
                       f"Available in res\\cross_sections: {', '.join(available) or 'none yet (run run_cross_section_plot.py first)'}\n")
    return args


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        sys.exit(f"Expected exactly one '{pattern}' in {folder}, found {[m.name for m in matches]}. "
                 "Run src\\run_cross_section_plot.py first.")
    return matches[0]


def plot_result(input_m, raw, masked, frame, ground, title, path):
    from modules.cross_section.cs_plot import IC_VMAX, IC_VMIN, ROBERTSON_THRESHOLDS, save_png
    from matplotlib.colors import Normalize

    norm = Normalize(IC_VMIN, IC_VMAX)
    fig, axes = plt.subplots(4, 1, figsize=(16, 15), gridspec_kw={"height_ratios": [1, 1, 1, 1.6]})
    extent_idx = (-0.5, frame["n_cols"] - 0.5, frame["n_rows"] - 0.5, -0.5)
    # Three matrix panels in cell (column / row) coordinates
    panels = [
        (np.ma.masked_equal(input_m, 0.0), "Input (white = 0, to be filled)"),
        (raw, "SchemaGAN output (raw, no mask)"),
        (np.ma.masked_invalid(masked), "SchemaGAN output, masked above the ground surface (white = masked)"),
    ]
    for ax, (data, label) in zip(axes[:3], panels):
        mesh = ax.imshow(data, cmap="viridis", norm=norm, aspect="auto", interpolation="nearest", extent=extent_idx)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("row")
        ax.set_xticks(np.arange(0, frame["n_cols"] + 1, 64))
    # Mark the input data columns on the raw output panel
    for col in np.flatnonzero((input_m != 0).any(axis=0)):
        axes[1].plot([col], [-0.5], marker="v", markersize=5, color="black", clip_on=False)

    # Bottom panel: the masked result in real coordinates with the ground line and the data columns
    ax = axes[3]
    left, right = frame["left_m"], frame["right_m"]
    mesh = ax.imshow(np.ma.masked_invalid(masked), cmap="viridis", norm=norm, aspect="auto", interpolation="nearest",
                     extent=(left, right, frame["bottom_m_nap"], frame["top_m_nap"]))
    centres = left + (np.arange(frame["n_cols"]) + 0.5) * frame["col_width_m"]
    ax.plot(centres, ground, color="black", linewidth=1.2, label="ground surface")
    for c in frame["data_columns"]:
        x = left + (c["column"] + 0.5) * frame["col_width_m"]
        ax.annotate("copy" if c["augmented"] else "data", xy=(x, frame["top_m_nap"]), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                    color="dimgray" if c["augmented"] else "black")
        ax.plot([x], [frame["top_m_nap"]], marker="v", markersize=5, clip_on=False,
                color="dimgray" if c["augmented"] else "black")
    ax.set_xlabel("Distance along line from A (m)   (triangles: input data columns; 'copy' = augmented)")
    ax.set_ylabel("Elevation (m NAP)")
    ax.set_title("Masked result in real coordinates", fontsize=10)
    ax.legend(loc="lower right", fontsize=8)
    cax = fig.add_axes([0.93, 0.25, 0.012, 0.5])
    fig.colorbar(mesh, cax=cax, extend="both", ticks=ROBERTSON_THRESHOLDS).set_label("Ic (-)")
    fig.suptitle(title, y=0.995)
    fig.subplots_adjust(top=0.95, hspace=0.35, right=0.91)
    save_png(fig, path)
    plt.close(fig)


def plot_classes(raw, masked, frame, ground, title, path):
    """Secondary figure: SchemaGAN output in six soil-behaviour classes.

    Classes and colours: `modules.visualization.IC_SOIL_CLASSES` (Robertson zones,
    everything below 2.05 is sand, clay split at Ic 3.30 into 3a clay / 3b
    potential organic clay), one light-to-dark ramp per class. Masked cells are white.
    """
    from matplotlib.colors import Normalize
    from modules.cross_section.cs_plot import save_png
    from modules.visualization import IC_SOIL_CLASSES, create_ic_class_colormap, ic_class_boundaries

    # Class boundaries, names and the colour map come from the shared visualisation module
    inner = ic_class_boundaries()
    names = [f"{code} {label}" for code, label, *_ in IC_SOIL_CLASSES]
    cmap, vmin, vmax = create_ic_class_colormap()
    norm = Normalize(vmin, vmax)

    # Share of the below-ground cells in each class, for the figure title
    kept = masked[np.isfinite(masked)]
    shares = np.histogram(kept, bins=[-np.inf, *inner, np.inf])[0] / max(kept.size, 1)
    share_text = ", ".join(f"{code} {s:.1%}" if 0 < s < 0.01 else f"{code} {s:.0%}"
                           for (code, *_), s in zip(IC_SOIL_CLASSES, shares))

    # Top panel: raw output in cell coordinates; bottom panel: masked result in real coordinates
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [1, 1.6]})
    ax = axes[0]
    ax.imshow(raw, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
              extent=(-0.5, frame["n_cols"] - 0.5, frame["n_rows"] - 0.5, -0.5))
    ax.set_title("SchemaGAN output (raw, no mask)", fontsize=10, pad=14)
    ax.set_ylabel("row")
    ax.set_xticks(np.arange(0, frame["n_cols"] + 1, 64))
    for c in frame["data_columns"]:
        ax.plot([c["column"]], [-0.5], marker="v", markersize=5, clip_on=False,
                color="dimgray" if c["augmented"] else "black")

    ax = axes[1]
    left, right = frame["left_m"], frame["right_m"]
    mesh = ax.imshow(np.ma.masked_invalid(masked), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
                     extent=(left, right, frame["bottom_m_nap"], frame["top_m_nap"]))
    centres = left + (np.arange(frame["n_cols"]) + 0.5) * frame["col_width_m"]
    ax.plot(centres, ground, color="black", linewidth=1.2, label="ground surface")
    for c in frame["data_columns"]:
        x = left + (c["column"] + 0.5) * frame["col_width_m"]
        ax.annotate("copy" if c["augmented"] else "data", xy=(x, frame["top_m_nap"]), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                    color="dimgray" if c["augmented"] else "black")
        ax.plot([x], [frame["top_m_nap"]], marker="v", markersize=5, clip_on=False,
                color="dimgray" if c["augmented"] else "black")
    ax.set_title(f"Masked result in real coordinates - share of cells below ground per class: {share_text}",
                 fontsize=10, pad=14)
    ax.set_xlabel("Distance along line from A (m)   (triangles: input data columns; 'copy' = augmented)")
    ax.set_ylabel("Elevation (m NAP)")
    ax.legend(loc="lower right", fontsize=8)

    cax = fig.add_axes([0.93, 0.15, 0.012, 0.7])
    cbar = fig.colorbar(mesh, cax=cax, extend="both", ticks=inner)
    cbar.set_label("Ic (-)")
    for name, (_, _, lower, upper, _, _) in zip(names, IC_SOIL_CLASSES):
        cax.text(-1.2, (lower + upper) / 2.0, name, transform=cax.get_yaxis_transform(),
                 ha="right", va="center", fontsize=8)
    fig.suptitle(title, y=0.995)
    fig.subplots_adjust(top=0.93, hspace=0.3, right=0.80)
    save_png(fig, path)
    plt.close(fig)


def process_section(args, model, folder, out_folder, stem):
    """SchemaGAN prediction, surface mask and figures for one section (`<stem>_schemagan_input.csv` in 1_input)."""
    frame = read_frame(folder / f"{stem}_schemagan_frame.json")
    input_csv = folder / f"{stem}_schemagan_input.csv"

    # Input matrix (32 x 512 Ic, 0 = no data) must match the frame from step 1
    input_m = np.loadtxt(input_csv, delimiter=",")
    if input_m.shape != (frame["n_rows"], frame["n_cols"]):
        sys.exit(f"Input matrix shape {input_m.shape} does not match the frame {(frame['n_rows'], frame['n_cols'])}")

    # --- Model step (2/2, predict): to use another model, replace this block (it must produce `raw`, 32 x 512 Ic) ---
    x = 2.0 * (input_m / IC_NORMALISATION_MAX) - 1.0  # Ic 0..4.3 -> -1..1, as the model was trained
    y = model.predict(x.reshape(1, frame["n_rows"], frame["n_cols"], 1), verbose=0)
    raw = (np.squeeze(y) + 1.0) * (IC_NORMALISATION_MAX / 2.0)  # back to Ic

    # --- end of model step ---

    # Mask: drop cells whose centre lies above the ground surface
    ground = ground_at_columns(folder / frame["profile_csv"], frame)
    keep = surface_mask(frame, ground)
    masked = apply_mask(raw, keep)

    # Write the matrices and figures
    out_folder.mkdir(parents=True, exist_ok=True)
    write_matrix(raw, out_folder / f"{stem}_schemagan_output_raw.csv")
    write_matrix(masked, out_folder / f"{stem}_schemagan_output_masked.csv")
    plot_result(input_m, raw, masked, frame, ground, f"SchemaGAN generation - {stem}",
                out_folder / f"{stem}_schemagan_output.png")
    plot_classes(raw, masked, frame, ground, f"SchemaGAN generation - {stem} - Ic classes",
                 out_folder / f"{stem}_schemagan_classes_output.png")

    # Sanity check: the output should reproduce the input at the data columns
    data = input_m != 0
    diff = np.abs(raw[data] - input_m[data])
    print(f"[{stem}] output Ic range: {raw.min():.3f} - {raw.max():.3f}; masked cells: {int((~keep).sum())} of {keep.size}")
    print(f"[{stem}] at the input data cells: mean |output - input| = {diff.mean():.3f}, max = {diff.max():.3f}")
    print(f"[{stem}] outputs written to: {out_folder}")


def section_stems(folder: Path, part):
    """Stems of the sections in 1_input (one per window of a long section); `part` e.g. '1of2' selects one."""
    stems = sorted(p.name[: -len("_schemagan_input.csv")] for p in folder.glob("*_schemagan_input.csv"))
    if part:
        stems = [s for s in stems if s.endswith(f"_{part}")]
    if not stems:
        sys.exit(f"No *_schemagan_input.csv{' for part ' + part if part else ''} in {folder}. "
                 "Run src\\run_cross_section_plot.py first.")
    return stems


def main():
    args = _parse_args()
    # Step 1 wrote 1_input (one section, or several windows of a long section); this step writes 2_schemagan
    cs_folder = args.cs_folder
    folder = cs_folder / "1_input"
    out_folder = cs_folder / "2_schemagan"
    stems = section_stems(folder, args.part)

    # Shortcut: redraw the class figure from existing outputs, no model needed
    if args.classes_plot_only:
        for stem in stems:
            frame = read_frame(folder / f"{stem}_schemagan_frame.json")
            raw = np.genfromtxt(out_folder / f"{stem}_schemagan_output_raw.csv", delimiter=",")
            masked = np.genfromtxt(out_folder / f"{stem}_schemagan_output_masked.csv", delimiter=",")
            ground = ground_at_columns(folder / frame["profile_csv"], frame)
            out = out_folder / f"{stem}_schemagan_classes_output.png"
            plot_classes(raw, masked, frame, ground, f"SchemaGAN generation - {stem} - Ic classes", out)
            print(f"Written: {out}")
        make_mosaic(folder, out_folder, cs_folder, args.part)
        return

    if not args.model.exists():
        sys.exit(f"Model not found: {args.model}")

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # imported late: slow and only needed here
    from tensorflow.keras.models import load_model

    # --- Model step (1/2, load): the model is loaded once and used for every section ---
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    model = load_model(args.model, compile=False)

    print(f"Model: {args.model}; sections: {', '.join(stems)}")
    for stem in stems:
        process_section(args, model, folder, out_folder, stem)
    make_mosaic(folder, out_folder, cs_folder, args.part)


def make_mosaic(folder: Path, out_folder: Path, cs_folder: Path, part):
    """Mosaic of all windows of a split cross-section (needs every window's step-2 output)."""
    all_stems = section_stems(folder, None)
    if len(all_stems) < 2:
        return
    missing = [s for s in all_stems if not (out_folder / f"{s}_schemagan_output_masked.csv").exists()]
    if missing:
        print(f"Mosaic skipped: no SchemaGAN output yet for {', '.join(missing)}")
        return
    files = write_mosaic(folder, out_folder, cs_folder.name, all_stems)
    print(f"Mosaic of {len(all_stems)} windows written: " + ", ".join(p.name for p in files))


if __name__ == "__main__":
    main()
