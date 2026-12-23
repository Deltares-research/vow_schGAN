"""Fill a cross-section input matrix (SchemaGAN or TabPFN) and mask the result above the ground surface.

Input (from `run_cross_section_plot.py`), in <cs-folder>\\1_input\\ (one set per section; a long
cross-section split into windows has one set per window, <stem>_1of2_..., <stem>_2of2_...;
all of them are processed by SchemaGAN, or one with --part 1of2). Each input exists in variants <v>:
"aug" (with augmented copies of tests near the line ends) and "noaug" (real tests only), with 32 or 64 rows
(SchemaGAN, 512 columns per section / window) or 64 rows / full resolution on a metre grid of the whole line
(TabPFN, suffix _grid, never windowed):
    <stem>_input_<v>.csv    Ic matrix, 0 = no data
    <stem>_frame_<v>.json   frame (top/bottom/cell size) and the profile CSV used for the ground
    (<cs-folder> = <out-root>\\cross_sections\\<stem>, e.g. res\\benchmark\\cross_sections\\cs_O62,7)

Runs (--run, each "method" or "method:variant"; default variant: schemagan -> aug_64px_512px, tabpfn -> noaug_64px_grid):
    --run schemagan tabpfn                  SchemaGAN on aug_64px_512px, TabPFN on noaug_64px_grid
    --run tabpfn:aug_64px_grid tabpfn:noaug_64px_grid   compare TabPFN with and without the copies
Methods:
    schemagan
        1. normalise Ic 0..4.3 -> -1..1 (same as the existing pipeline, core.utils.IC_normalization)
        2. SchemaGAN prediction (one pass). The generator keeps its Dropout layers active at inference
           (pix2pix design), so every run gives a slightly different realization; use --seed to reproduce one.
        3. de-normalise back to Ic
    tabpfn
        TabPFN regression on cell position in metres (distance along the line, m NAP): fitted on the
        known cells (Ic != 0), predicts the unknown cells (Ic == 0); the known cells keep their value.
        Point estimate: median of the predictive distribution, softmax temperature 0.9
        (same settings as tabpfn-for-subsurface-schematisation, configs/tabpfn.json).
        Uncertainty: the 90 % prediction interval (5 % and 95 % quantiles) of the same distribution;
        the known cells are data and get a zero-width interval.
        Beyond the first and last data column it copies the nearest column (flat extension) and the
        interval stays narrow there, so the ends look more certain than they are.
Then, for both:
    mask: keep a cell when its centre is at or below the ground surface (masked = empty / NaN)

Outputs in <cs-folder>\\2_fill\\<method>_<variant>\\ (e.g. 2_fill\\tabpfn_noaug_64px_grid), file prefix <stem>_<method>_<variant>:
    <prefix>_output_raw.csv      Ic matrix straight from the model (no mask)
    <prefix>_output_masked.csv   Ic matrix, empty fields above the ground surface
    <prefix>_output.png          input | raw output | masked output, plus the masked result in m NAP
    <prefix>_classes_output.png  the same output in six soil-behaviour classes
                                 (modules/visualization.IC_SOIL_CLASSES: Robertson zones, all Ic < 2.05
                                 as sand, clay split at Ic 3.30 into 3a clay / 3b potential organic clay)
tabpfn only, the 90 % prediction interval (each CSV raw = no mask, and masked = empty above the ground surface):
    <prefix>_lower_{raw,masked}.csv        5 % quantile of Ic
    <prefix>_upper_{raw,masked}.csv        95 % quantile of Ic
    <prefix>_uncertainty_{raw,masked}.csv  interval width (upper - lower) in Ic; 0 at the known cells
    <prefix>_uncertainty.png               the interval width, raw and masked in m NAP
schemagan only, for a split cross-section, once every window has its output (named after <cs-folder>):
    <stem>_mosaic_masked.csv / _mosaic_frame.json / _mosaic.png
                                        all windows on one common grid in real coordinates (each window keeps
                                        its own frame; the finest cell size is used, overlaps switch halfway)
    (no mosaic for tabpfn: it has no limit on the number of data columns)

Run from the repository root (TensorFlow needs write access to C:\\Users\\<you>\\.keras):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7"
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7" --seed 42
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7" --run tabpfn
Several runs, one after the other (same --seed):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7" --run schemagan:aug_64px_512px tabpfn:aug_64px_grid tabpfn:noaug_64px_grid
Redraw only the class figure from existing outputs (no TensorFlow needed):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7" --classes-plot-only
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to sys.path

from modules.cross_section.cs_mask import apply_mask, ground_at_columns, read_frame, surface_mask, write_matrix  # noqa: E402
from modules.cross_section.cs_mosaic import write_mosaic  # noqa: E402
from modules.cross_section.cs_vertical import WINDOW_ROWS, blend_windows, window_starts  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "data" / "models" / "schemaGAN.h5"
IC_NORMALISATION_MAX = 4.3  # must match core.utils.IC_normalization / reverse_IC_normalization
# method name (CLI value, output folder and file prefix) -> label used in plot titles and console output
METHOD_LABELS = {"schemagan": "SchemaGAN", "tabpfn": "TabPFN"}
# input variants per method (step 1): SchemaGAN reads the 512-column inputs of each section / window,
# TabPFN reads the whole-line metre grid (suffix _grid)
VARIANTS = {
    "schemagan": [f"{a}_{r}_512px" for a in ("aug", "noaug") for r in ("32px", "64px")],
    "tabpfn": [f"{a}_{r}_grid" for a in ("aug", "noaug") for r in ("64px", "full")],
}
# input variant used when a run names only the method: SchemaGAN needs the copies, TabPFN does not
DEFAULT_VARIANTS = {"schemagan": "aug_64px_512px", "tabpfn": "noaug_64px_grid"}
# as in tabpfn-for-subsurface-schematisation (configs/tabpfn.json); the v3.5 checkpoint default is 1.0
TABPFN_SOFTMAX_TEMPERATURE = 0.9
TABPFN_CHUNK = 20000  # cells per TabPFN predict call, keeps the full-resolution matrix within 4 GB GPU memory
# central prediction interval written as the TabPFN uncertainty; one of the reference's levels (0.5, 0.8, 0.9, 0.95)
TABPFN_INTERVAL = 0.90


def parse_runs(tokens):
    """['schemagan', 'tabpfn:aug_64px_grid'] -> [('schemagan', 'aug_64px_512px'), ('tabpfn', 'aug_64px_grid')] (repeats dropped, order kept)."""
    runs = []
    for token in tokens:
        method, _, variant = token.partition(":")
        variant = variant or DEFAULT_VARIANTS.get(method, "")
        if method not in METHOD_LABELS or variant not in VARIANTS[method]:
            sys.exit(f"Unknown run '{token}': use <method> or <method>:<variant>, method in {list(METHOD_LABELS)}; "
                     f"variants of {method}: {VARIANTS.get(method)}.")
        if (method, variant) not in runs:
            runs.append((method, variant))
    return runs


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cs-folder", type=Path, default=None,
                        help="Cross-section output folder, e.g. res\\benchmark\\cross_sections\\cs_O62,7 (required)")
    parser.add_argument("--run", nargs="+", default=["schemagan"], metavar="METHOD[:VARIANT]",
                        help="What to run, one after the other: schemagan, tabpfn, each optionally with the input "
                             "variant (schemagan: aug_32px_512px, aug_64px_512px, noaug_32px_512px, noaug_64px_512px; tabpfn: aug_64px_grid, noaug_64px_grid, aug_full_grid, noaug_full_grid; e.g. --run schemagan:aug_32px_512px tabpfn:noaug_full_grid). Default variant: "
                             "schemagan aug_64px_512px, tabpfn noaug_64px_grid. Outputs go to <cs-folder>\\2_fill\\<method>_<variant>.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"SchemaGAN .h5 model, only used with schemagan runs (default {DEFAULT_MODEL}).")
    parser.add_argument("--classes-plot-only", action="store_true",
                        help="Skip the model; redraw only <prefix>_classes_output.png "
                             "from the existing output CSVs.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for a reproducible realization (SchemaGAN: the generator's Dropout; "
                             "TabPFN: random_state). Default: random.")
    parser.add_argument("--part", default=None, metavar="1of2",
                        help="Only this window of a split cross-section (e.g. 1of2). Default: every section in 1_input.")
    args = parser.parse_args()
    # Without --cs-folder, show an example and the available sections instead of a bare argparse error
    if args.cs_folder is None:
        available = sorted(p.name for p in (REPO_ROOT / "res" / "benchmark" / "cross_sections").glob("cs_*"))
        parser.exit(2, "error: --cs-folder is required (the output folder of step 1 for one cross-section).\n"
                       "Example:\n"
                       '  .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\benchmark\\cross_sections\\cs_O62,7" --seed 42\n'
                       f"Available in res\\benchmark\\cross_sections: {', '.join(available) or 'none yet (run run_cross_section_plot.py first)'}\n")
    args.runs = parse_runs(args.run)
    return args


def section_stems(folder: Path, part):
    """Stems of the sections in 1_input (one per window of a long section); `part` e.g. '1of2' selects one."""
    stems = sorted(p.name[: -len("_input_aug_32px_512px.csv")] for p in folder.glob("*_input_aug_32px_512px.csv"))
    if part:
        stems = [s for s in stems if s.endswith(f"_{part}")]
    if not stems:
        sys.exit(f"No *_input_aug_32px_512px.csv{' for part ' + part if part else ''} in {folder}. "
                 "Run src\\run_cross_section_plot.py first.")
    return stems


def run_stems(folder: Path, method: str, variant: str, part):
    """Sections to fill for one run: SchemaGAN every window of the line (or the whole line); TabPFN the one whole-line grid."""
    if method == "schemagan":
        return section_stems(folder, part)
    suffix = f"_input_{variant}.csv"
    stems = [p.name[: -len(suffix)] for p in folder.glob(f"*{suffix}")]
    if not stems:
        sys.exit(f"No *{suffix} in {folder}. Run src\\run_cross_section_plot.py first.")
    return stems


def make_mosaic(folder: Path, cs_folder: Path, method: str, variant: str):
    """Mosaic of all windows of a split cross-section (SchemaGAN only; needs every window's output of this run)."""
    all_stems = section_stems(folder, None)
    if len(all_stems) < 2:
        return
    run = f"{method}_{variant}"
    out_folder = cs_folder / "2_fill" / run
    missing = [s for s in all_stems if not (out_folder / f"{s}_{run}_output_masked.csv").exists()]
    if missing:
        print(f"Mosaic skipped: no {run} output yet for {', '.join(missing)}")
        return
    files = write_mosaic(folder, out_folder, cs_folder.name, all_stems, run, variant)
    print(f"Mosaic of {len(all_stems)} windows written: " + ", ".join(p.name for p in files))


def plot_result(input_m, raw, masked, frame, ground, title, path, method_label="SchemaGAN"):
    from modules.cross_section.cs_plot import IC_VMAX, IC_VMIN, ROBERTSON_THRESHOLDS, save_png
    from matplotlib.colors import Normalize

    norm = Normalize(IC_VMIN, IC_VMAX)
    fig, axes = plt.subplots(4, 1, figsize=(16, 15), gridspec_kw={"height_ratios": [1, 1, 1, 1.6]})
    extent_idx = (-0.5, frame["n_cols"] - 0.5, frame["n_rows"] - 0.5, -0.5)
    panels = [
        (np.ma.masked_equal(input_m, 0.0), "Input (white = 0, to be filled)"),
        (raw, f"{method_label} output (raw, no mask)"),
        (np.ma.masked_invalid(masked), f"{method_label} output, masked above the ground surface (white = masked)"),
    ]
    for ax, (data, label) in zip(axes[:3], panels):
        mesh = ax.imshow(data, cmap="viridis", norm=norm, aspect="auto", interpolation="nearest", extent=extent_idx)
        ax.set_title(label, fontsize=10)
        ax.set_ylabel("row")
        ax.set_xticks(np.linspace(0, frame["n_cols"] - 1, 9).astype(int))
    # Triangles on the input panel and the output panel mark every data column
    data_cols = np.flatnonzero((input_m != 0).any(axis=0))
    for ax in axes[:2]:
        for col in data_cols:
            ax.plot([col], [-0.5], marker="v", markersize=5, color="black", clip_on=False)
    # On a wide grid (TabPFN) a one-column line is thinner than a screen pixel and nearest-neighbour drawing drops most
    # of them: redraw every data column on top of the input panel as a strip about 0.4 % of the width.
    if frame["n_cols"] > 1000:
        strip = frame["n_cols"] / 250
        for col in data_cols:
            axes[0].imshow(np.ma.masked_equal(input_m[:, [col]], 0.0), cmap="viridis", norm=norm, aspect="auto",
                           interpolation="nearest", extent=(col - strip / 2, col + strip / 2, frame["n_rows"] - 0.5, -0.5))
        axes[0].set_xlim(-0.5, frame["n_cols"] - 0.5)
        axes[0].set_ylim(frame["n_rows"] - 0.5, -0.5)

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


def plot_classes(raw, masked, frame, ground, title, path, method_label="SchemaGAN"):
    """Secondary figure: the generated output (SchemaGAN or TabPFN) in six soil-behaviour classes.

    Classes and colours: `modules.visualization.IC_SOIL_CLASSES` (Robertson zones,
    everything below 2.05 is sand, clay split at Ic 3.30 into 3a clay / 3b
    potential organic clay), one light-to-dark ramp per class. Masked cells are white.
    """
    from matplotlib.colors import Normalize
    from modules.cross_section.cs_plot import save_png
    from modules.visualization import IC_SOIL_CLASSES, create_ic_class_colormap, ic_class_boundaries

    inner = ic_class_boundaries()
    names = [f"{code} {label}" for code, label, *_ in IC_SOIL_CLASSES]
    cmap, vmin, vmax = create_ic_class_colormap()
    norm = Normalize(vmin, vmax)

    kept = masked[np.isfinite(masked)]
    shares = np.histogram(kept, bins=[-np.inf, *inner, np.inf])[0] / max(kept.size, 1)
    share_text = ", ".join(f"{code} {s:.1%}" if 0 < s < 0.01 else f"{code} {s:.0%}"
                           for (code, *_), s in zip(IC_SOIL_CLASSES, shares))

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [1, 1.6]})
    ax = axes[0]
    ax.imshow(raw, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
              extent=(-0.5, frame["n_cols"] - 0.5, frame["n_rows"] - 0.5, -0.5))
    ax.set_title(f"{method_label} output (raw, no mask)", fontsize=10, pad=14)
    ax.set_ylabel("row")
    ax.set_xticks(np.linspace(0, frame["n_cols"] - 1, 9).astype(int))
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


def plot_uncertainty(width_raw: npt.NDArray[np.float64], width_masked: npt.NDArray[np.float64],
                     frame: Dict[str, Any], ground: npt.NDArray[np.float64], title: str, path: Path) -> None:
    """TabPFN uncertainty figure: the width of the prediction interval, raw and masked in real coordinates.

    Args:
        width_raw: interval width (upper - lower) of shape (n_rows, n_cols), not masked [-].
        width_masked: the same width with NaN above the ground surface [-].
        frame: cross-section frame from `read_frame`.
        ground: ground elevation at each column centre [m NAP].
        title: figure title.
        path: PNG file to write.
    """
    from matplotlib.colors import ListedColormap, Normalize
    from modules.cross_section.cs_plot import save_png

    # single-hue light-to-dark ramp, started above white so a zero width (data column) differs from a masked cell
    cmap = ListedColormap(plt.get_cmap("Purples")(np.linspace(0.15, 1.0, 256)))
    norm = Normalize(0.0, max(float(width_raw.max()), 1e-6))
    level = f"{TABPFN_INTERVAL:.0%}"
    tail = (1.0 - TABPFN_INTERVAL) / 2.0

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [1, 1.6]})
    ax = axes[0]
    ax.imshow(width_raw, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest",
              extent=(-0.5, frame["n_cols"] - 0.5, frame["n_rows"] - 0.5, -0.5))
    ax.set_title(f"Width of the {level} prediction interval (raw, no mask)", fontsize=10, pad=14)
    ax.set_ylabel("row")
    ax.set_xticks(np.linspace(0, frame["n_cols"] - 1, 9).astype(int))
    for c in frame["data_columns"]:
        ax.plot([c["column"]], [-0.5], marker="v", markersize=5, clip_on=False,
                color="dimgray" if c["augmented"] else "black")

    ax = axes[1]
    left, right = frame["left_m"], frame["right_m"]
    mesh = ax.imshow(np.ma.masked_invalid(width_masked), cmap=cmap, norm=norm, aspect="auto",
                     interpolation="nearest", extent=(left, right, frame["bottom_m_nap"], frame["top_m_nap"]))
    centres = left + (np.arange(frame["n_cols"]) + 0.5) * frame["col_width_m"]
    ax.plot(centres, ground, color="black", linewidth=1.2, label="ground surface")
    for c in frame["data_columns"]:
        x = left + (c["column"] + 0.5) * frame["col_width_m"]
        ax.annotate("copy" if c["augmented"] else "data", xy=(x, frame["top_m_nap"]), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.5,
                    color="dimgray" if c["augmented"] else "black")
        ax.plot([x], [frame["top_m_nap"]], marker="v", markersize=5, clip_on=False,
                color="dimgray" if c["augmented"] else "black")
    ax.set_title("Masked result in real coordinates (white = above the ground surface)", fontsize=10, pad=14)
    ax.set_xlabel("Distance along line from A (m)   (triangles: input data columns; 'copy' = augmented)")
    ax.set_ylabel("Elevation (m NAP)")
    ax.legend(loc="lower right", fontsize=8)

    cax = fig.add_axes([0.93, 0.15, 0.012, 0.7])
    fig.colorbar(mesh, cax=cax).set_label(f"{level} interval width: upper - lower Ic (-)")
    fig.text(0.5, 0.01, f"Interval: {100 * tail:g} % to {100 * (1 - tail):g} % quantile of TabPFN's predictive "
             "distribution. The data columns have zero width: the uncertainty of the input Ic itself is not included.",
             ha="center", fontsize=8, color="dimgray")
    fig.suptitle(title, y=0.995)
    fig.subplots_adjust(top=0.93, bottom=0.09, hspace=0.3, right=0.91)
    save_png(fig, path)
    plt.close(fig)


def generate_schemagan(input_m: npt.NDArray[np.float64], frame: Dict[str, Any], model_path: Path,
                       seed: Optional[int]) -> npt.NDArray[np.float64]:
    """Fill the cross-section with SchemaGAN: one prediction, or blended 32-row windows for a taller matrix.

    Args:
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        frame: cross-section frame from `read_frame`.
        model_path: SchemaGAN .h5 model.
        seed: random seed for the generator's Dropout; None gives a new realization each run.

    Returns:
        Generated Ic matrix of shape (n_rows, n_cols), not masked; the input data cells keep their input value [-].
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # imported late: slow and only needed here
    from tensorflow.keras.models import load_model

    model = load_model(model_path, compile=False)  # loaded once for all windows
    x = 2.0 * (input_m / IC_NORMALISATION_MAX) - 1.0  # Ic 0..4.3 -> -1..1, as the model was trained

    # The model takes 32 rows: a taller matrix (64px) is cut into overlapping 32-row windows (one window for 32px)
    starts = window_starts(frame["n_rows"])
    predictions = []
    for k, start in enumerate(starts):
        if seed is not None:
            tf.keras.utils.set_random_seed(seed + k)  # own seed per window; window 0 uses `seed` itself
        window = x[start:start + WINDOW_ROWS]
        y = model.predict(window.reshape(1, WINDOW_ROWS, frame["n_cols"], 1), verbose=0)
        predictions.append((np.squeeze(y) + 1.0) * (IC_NORMALISATION_MAX / 2.0))  # back to Ic
    ic = blend_windows(predictions, starts, frame["n_rows"])  # overlapping rows: weighted average
    # the GAN only conditions on the input, it does not reproduce it exactly: paste the real data back
    known = input_m != 0
    ic[known] = input_m[known]
    return ic


def generate_tabpfn(
        input_m: npt.NDArray[np.float64], frame: Dict[str, Any], seed: Optional[int]
) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Fill the cross-section by interpolating the known cells with TabPFN, with a prediction interval.

    Like `generate_schemagan` it returns the full (n_rows, n_cols) Ic matrix, plus the bounds of the
    prediction interval; the caller applies the ground-surface mask and writes the CSVs and figures.

    TabPFN is used as a regressor on cell position. Each cell is described by its matrix indices:
    horizontal (column) index and vertical (row) index. The known cells (input_m != 0) are the
    training set with Ic as target; the unknown cells (input_m == 0) are predicted. The known cells
    keep their input value, so the output reproduces the data exactly.

    The point estimate is the median of TabPFN's predictive distribution, with softmax temperature
    `TABPFN_SOFTMAX_TEMPERATURE`, as in tabpfn-for-subsurface-schematisation (configs/tabpfn.json).
    The uncertainty is the central `TABPFN_INTERVAL` prediction interval of the same distribution
    (with 0.90: the 5 % and 95 % quantiles), from the same predict call. The known cells are data:
    their lower and upper bounds equal the input value (zero width).

    All known cells are used, including the columns flagged `augmented` in frame["data_columns"]
    (copies made for SchemaGAN) and the top-fill rows written by `run_cross_section_plot.py`.

    Args:
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        seed: random seed passed to TabPFN as random_state; None for a random one.

    Returns:
        Three matrices of shape (n_rows, n_cols), not masked: the generated Ic (median), and the lower
        and upper bounds of the prediction interval [-].
    """
    from tabpfn import TabPFNRegressor  # imported late: slow (torch) and only needed here

    known = ~np.isclose(input_m, 0.0)

    # features: position of each cell in metres (horizontal along the line, vertical m NAP), so the result does
    # not depend on the number of rows
    centres_x = frame["left_m"] + (np.arange(frame["n_cols"]) + 0.5) * frame["col_width_m"]
    centres_z = frame["top_m_nap"] - (np.arange(frame["n_rows"]) + 0.5) * frame["row_height_m"]
    train_rows, train_cols = np.nonzero(known)
    test_rows, test_cols = np.nonzero(~known)
    x_train = np.column_stack([centres_x[train_cols], centres_z[train_rows]])
    y_train = input_m[known]
    x_test = np.column_stack([centres_x[test_cols], centres_z[test_rows]])

    reg = TabPFNRegressor(random_state=seed, softmax_temperature=TABPFN_SOFTMAX_TEMPERATURE)
    reg.fit(x_train, y_train)
    # median, not the default mean: near a layer boundary the predictive distribution can be bimodal,
    # and the mean then lands between the two soil types
    # predict in chunks of cells: 300k cells at once do not fit in GPU memory
    tail = (1.0 - TABPFN_INTERVAL) / 2.0
    chunks = [reg.predict(x_test[i:i + TABPFN_CHUNK], output_type="main", quantiles=[tail, 1.0 - tail])
              for i in range(0, len(x_test), TABPFN_CHUNK)]
    predictions = {
        "median": np.concatenate([c["median"] for c in chunks]),
        "quantiles": [np.concatenate([c["quantiles"][q] for c in chunks]) for q in (0, 1)],
    }

    # boolean assignment fills the unknown cells in the same row-major order as x_test;
    # the known cells keep their input value in all three matrices
    ic = input_m.astype(float).copy()
    ic[~known] = predictions["median"]
    lower = input_m.astype(float).copy()
    lower[~known] = predictions["quantiles"][0]
    upper = input_m.astype(float).copy()
    upper[~known] = predictions["quantiles"][1]
    return ic, lower, upper


def redraw_classes(method: str, variant: str, cs_folder: Path, stem: str, frame: Dict[str, Any],
                   ground: npt.NDArray[np.float64]) -> None:
    """Redraw only the class figure of one run from its existing output CSVs (no model needed).

    Args:
        method: method name, a key of METHOD_LABELS.
        variant: input variant of the run, e.g. 'aug_64px_512px'.
        cs_folder: cross-section folder holding 2_fill/<method>_<variant>.
        stem: cross-section name used as file prefix, e.g. cs_O62,7.
        frame: cross-section frame from `read_frame`.
        ground: ground elevation at each column centre [m NAP].
    """
    label = f"{METHOD_LABELS[method]} ({variant})"
    run = f"{method}_{variant}"
    out_folder = cs_folder / "2_fill" / run
    prefix = f"{stem}_{run}"
    raw = np.genfromtxt(out_folder / f"{prefix}_output_raw.csv", delimiter=",")
    masked = np.genfromtxt(out_folder / f"{prefix}_output_masked.csv", delimiter=",")
    out = out_folder / f"{prefix}_classes_output.png"
    plot_classes(raw, masked, frame, ground, f"{label} generation - {stem} - Ic classes", out, label)
    print(f"Written: {out}")


def run_method(method: str, variant: str, input_m: npt.NDArray[np.float64], cs_folder: Path, stem: str,
               frame: Dict[str, Any], ground: npt.NDArray[np.float64], model_path: Path, seed: Optional[int]) -> None:
    """Fill the cross-section with one method, mask it, and write its CSVs and figures to 2_fill/<method>_<variant>.

    Args:
        method: method name, a key of METHOD_LABELS.
        variant: input variant that `input_m` comes from, 'aug' or 'noaug' (used in names and titles).
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        cs_folder: cross-section folder; outputs go to its 2_fill/<method>_<variant> subfolder.
        stem: cross-section name used as file prefix, e.g. cs_O62,7.
        frame: cross-section frame from `read_frame`.
        ground: ground elevation at each column centre [m NAP].
        model_path: SchemaGAN .h5 model, only used by the schemagan method.
        seed: random seed for the method; None gives a new realization each run.
    """
    label = f"{METHOD_LABELS[method]} ({variant})"
    run = f"{method}_{variant}"
    out_folder = cs_folder / "2_fill" / run
    prefix = f"{stem}_{run}"

    # Model step: each method returns `raw`, the full Ic matrix, unmasked;
    # TabPFN also returns the prediction interval bounds (SchemaGAN has none: one realization, no distribution)
    bounds = None
    if method == "schemagan":
        raw = generate_schemagan(input_m, frame, model_path, seed)
    elif method == "tabpfn":
        raw, lower, upper = generate_tabpfn(input_m, frame, seed)
        bounds = {"lower": lower, "upper": upper, "uncertainty": upper - lower}

    # Mask: drop cells whose centre lies above the ground surface
    keep = surface_mask(frame, ground)
    masked = apply_mask(raw, keep)

    # Write the matrices and figures
    out_folder.mkdir(parents=True, exist_ok=True)
    write_matrix(raw, out_folder / f"{prefix}_output_raw.csv")
    write_matrix(masked, out_folder / f"{prefix}_output_masked.csv")
    plot_result(input_m, raw, masked, frame, ground, f"{label} generation - {stem}",
                out_folder / f"{prefix}_output.png", label)
    plot_classes(raw, masked, frame, ground, f"{label} generation - {stem} - Ic classes",
                 out_folder / f"{prefix}_classes_output.png", label)

    # Sanity check: the output should reproduce the input at the data columns
    data = input_m != 0
    diff = np.abs(raw[data] - input_m[data])
    print(f"Method: {label}" + (f", model: {model_path}" if method == "schemagan" else ""))
    print(f"Output Ic range: {raw.min():.3f} - {raw.max():.3f}; masked cells: {int((~keep).sum())} of {keep.size}")
    print(f"At the input data cells: mean |output - input| = {diff.mean():.3f}, max = {diff.max():.3f}")

    # Uncertainty (TabPFN only): interval bounds and width, raw and masked, plus the width figure
    if bounds is not None:
        for name, matrix in bounds.items():
            write_matrix(matrix, out_folder / f"{prefix}_{name}_raw.csv")
            write_matrix(apply_mask(matrix, keep), out_folder / f"{prefix}_{name}_masked.csv")
        width = bounds["uncertainty"]
        plot_uncertainty(width, apply_mask(width, keep), frame, ground,
                         f"{label} uncertainty - {stem}", out_folder / f"{prefix}_uncertainty.png")
        scored = np.isclose(input_m, 0.0) & keep
        print(f"{TABPFN_INTERVAL:.0%} interval width at the unknown cells below ground: "
              f"mean {width[scored].mean():.3f}, max {width[scored].max():.3f}")
    print(f"Outputs written to: {out_folder}")


def main():
    args = _parse_args()
    runs = args.runs  # [(method, variant), ...]
    # Step 1 wrote 1_input (one section, or one set per window of a long section, two variants each);
    # this step reads it and writes 2_fill/<method>_<variant>, so the runs never overwrite each other
    cs_folder = args.cs_folder
    folder = cs_folder / "1_input"

    # Shortcut: redraw the class figures from existing outputs, no model needed
    if args.classes_plot_only:
        for method, variant in runs:
            for stem in run_stems(folder, method, variant, args.part):
                frame = read_frame(folder / f"{stem}_frame_{variant}.json")
                ground = ground_at_columns(folder / frame["profile_csv"], frame)
                redraw_classes(method, variant, cs_folder, stem, frame, ground)
        for method, variant in runs:
            if method == "schemagan":
                make_mosaic(folder, cs_folder, method, variant)
        return

    # checked before any run starts, so a missing model does not stop the work halfway
    if any(method == "schemagan" for method, _ in runs) and not args.model.exists():
        sys.exit(f"Model not found: {args.model}")

    # Every run fills its own sections: SchemaGAN every window, TabPFN the whole line at once
    for method, variant in runs:
        for stem in run_stems(folder, method, variant, args.part):
            print(f"\n=== {stem} ({method}_{variant}) ===")
            frame = read_frame(folder / f"{stem}_frame_{variant}.json")
            ground = ground_at_columns(folder / frame["profile_csv"], frame)

            # Input matrix (Ic, 0 = no data) must match the frame from step 1
            input_m = np.loadtxt(folder / f"{stem}_input_{variant}.csv", delimiter=",")
            if input_m.shape != (frame["n_rows"], frame["n_cols"]):
                sys.exit(f"Input matrix shape {input_m.shape} does not match the frame {(frame['n_rows'], frame['n_cols'])}")

            run_method(method, variant, input_m, cs_folder, stem, frame, ground, args.model, args.seed)

        # Windows of a split cross-section are joined into one mosaic as soon as this SchemaGAN run has all its
        # windows, so TabPFN runs later in the list do not delay it
        if method == "schemagan":
            make_mosaic(folder, cs_folder, method, variant)


if __name__ == "__main__":
    main()
