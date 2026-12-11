"""Fill a cross-section input matrix (SchemaGAN or TabPFN) and mask the result above the ground surface.

Input (from `run_cross_section_plot.py`), in <cs-folder>\\1_input\\:
    <stem>_schemagan_input.csv    32 x 512 matrix, Ic or 0
    <stem>_schemagan_frame.json   frame (top/bottom/cell size) and the profile CSV used for the ground
    (<cs-folder> = <out-root>\\cross_sections\\<stem>, e.g. res\\cross_sections\\cs_O62,7)

Methods (--method):
    schemagan (default)
        1. normalise Ic 0..4.3 -> -1..1 (same as the existing pipeline, core.utils.IC_normalization)
        2. SchemaGAN prediction (one pass). The generator keeps its Dropout layers active at inference
           (pix2pix design), so every run gives a slightly different realization; use --seed to reproduce one.
        3. de-normalise back to Ic
    tabpfn
        TabPFN regression on cell position (column index, row index): fitted on the
        known cells (Ic != 0), predicts the unknown cells (Ic == 0); the known cells keep their value.
Then, for both:
    mask: keep a cell when its centre is at or below the ground surface (masked = empty / NaN)

Outputs in <cs-folder>\\2_<method>\\ (2_schemagan or 2_tabpfn):
    <stem>_<method>_output_raw.csv      32 x 512 Ic straight from the model (no mask)
    <stem>_<method>_output_masked.csv   32 x 512 Ic, empty fields above the ground surface
    <stem>_<method>_output.png          input | raw output | masked output, plus the masked result in m NAP
    <stem>_<method>_classes_output.png  the same output in six soil-behaviour classes
                                        (modules/visualization.IC_SOIL_CLASSES: Robertson zones, all Ic < 2.05
                                        as sand, clay split at Ic 3.30 into 3a clay / 3b potential organic clay)

Run from the repository root (TensorFlow needs write access to C:\\Users\\<you>\\.keras):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7"
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --seed 42
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --method tabpfn
Both methods, one after the other (same input, same --seed):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --method schemagan tabpfn
Redraw only the class figure from existing outputs (no TensorFlow needed):
    .venv\\Scripts\\python.exe src\\run_schemagan_generation.py --cs-folder "res\\cross_sections\\cs_O62,7" --classes-plot-only
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to sys.path

from modules.cross_section.cs_mask import apply_mask, ground_at_columns, read_frame, surface_mask, write_matrix  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO_ROOT / "data" / "models" / "schemaGAN.h5"
IC_NORMALISATION_MAX = 4.3  # must match core.utils.IC_normalization / reverse_IC_normalization
# method name (CLI value, output folder and file prefix) -> label used in plot titles and console output
METHOD_LABELS = {"schemagan": "SchemaGAN", "tabpfn": "TabPFN"}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cs-folder", type=Path, required=True,
                        help="Cross-section output folder, e.g. res\\cross_sections\\cs_O62,7")
    parser.add_argument("--method", choices=list(METHOD_LABELS), nargs="+", default=["schemagan"],
                        help="How to fill the cross-section: schemagan (default), tabpfn, or several to run them "
                             "one after the other (e.g. --method schemagan tabpfn). "
                             "Outputs go to <cs-folder>\\2_<method>.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help=f"SchemaGAN .h5 model, only used with --method schemagan (default {DEFAULT_MODEL}).")
    parser.add_argument("--classes-plot-only", action="store_true",
                        help="Skip the model; redraw only <stem>_<method>_classes_output.png "
                             "from the existing output CSVs.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed for a reproducible realization (SchemaGAN: the generator's Dropout; "
                             "TabPFN: random_state). Default: random.")
    return parser.parse_args()


def find_one(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        sys.exit(f"Expected exactly one '{pattern}' in {folder}, found {[m.name for m in matches]}. "
                 "Run src\\run_cross_section_plot.py first.")
    return matches[0]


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
        ax.set_xticks(np.arange(0, frame["n_cols"] + 1, 64))
    for col in np.flatnonzero((input_m != 0).any(axis=0)):
        axes[1].plot([col], [-0.5], marker="v", markersize=5, color="black", clip_on=False)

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


def generate_schemagan(input_m: npt.NDArray[np.float64], frame: Dict[str, Any], model_path: Path,
                       seed: Optional[int]) -> npt.NDArray[np.float64]:
    """Fill the cross-section with one SchemaGAN prediction.

    Args:
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        frame: cross-section frame from `read_frame`.
        model_path: SchemaGAN .h5 model.
        seed: random seed for the generator's Dropout; None gives a new realization each run.

    Returns:
        Generated Ic matrix of shape (n_rows, n_cols), not masked [-].
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    # import tensorflow as tf  # imported late: slow and only needed here
    # from tensorflow.keras.models import load_model

    # if seed is not None:
    #     tf.keras.utils.set_random_seed(seed)
    # model = load_model(model_path, compile=False)
    x = 2.0 * (input_m / IC_NORMALISATION_MAX) - 1.0  # Ic 0..4.3 -> -1..1, as the model was trained
    y = model.predict(x.reshape(1, frame["n_rows"], frame["n_cols"], 1), verbose=0)
    return (np.squeeze(y) + 1.0) * (IC_NORMALISATION_MAX / 2.0)  # back to Ic


def generate_tabpfn(input_m: npt.NDArray[np.float64], seed: Optional[int]) -> npt.NDArray[np.float64]:
    """Fill the cross-section by interpolating the known cells with TabPFN.

    The contract is the same as `generate_schemagan`: return the full (n_rows, n_cols) Ic matrix;
    the caller applies the ground-surface mask and writes the CSVs and figures.

    TabPFN is used as a regressor on cell position. Each cell is described by its matrix indices:
    horizontal (column) index and vertical (row) index. The known cells (input_m != 0) are the
    training set with Ic as target; the unknown cells (input_m == 0) are predicted. The known cells
    keep their input value, so the output reproduces the data exactly.

    All known cells are used, including the columns flagged `augmented` in frame["data_columns"]
    (copies made for SchemaGAN) and the top-fill rows written by `run_cross_section_plot.py`.

    Args:
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        seed: random seed passed to TabPFN as random_state; None for a random one.

    Returns:
        Generated Ic matrix of shape (n_rows, n_cols), not masked [-].
    """
    from tabpfn import TabPFNRegressor  # imported late: slow (torch) and only needed here

    known = ~np.isclose(input_m, 0.0)

    # features: (column index, row index) of each cell
    train_rows, train_cols = np.nonzero(known)
    test_rows, test_cols = np.nonzero(~known)
    x_train = np.column_stack([train_cols, train_rows])
    y_train = input_m[known]
    x_test = np.column_stack([test_cols, test_rows])

    reg = TabPFNRegressor(random_state=seed)
    reg.fit(x_train, y_train)
    predictions = reg.predict(x_test)

    # boolean assignment fills the unknown cells in the same row-major order as x_test
    out = input_m.astype(float).copy()
    out[~known] = predictions
    return out


def redraw_classes(method: str, cs_folder: Path, stem: str, frame: Dict[str, Any],
                   ground: npt.NDArray[np.float64]) -> None:
    """Redraw only the class figure of one method from its existing output CSVs (no model needed).

    Args:
        method: method name, a key of METHOD_LABELS.
        cs_folder: cross-section folder holding 2_<method>.
        stem: cross-section name used as file prefix, e.g. cs_O62,7.
        frame: cross-section frame from `read_frame`.
        ground: ground elevation at each column centre [m NAP].
    """
    label = METHOD_LABELS[method]
    out_folder = cs_folder / f"2_{method}"
    prefix = f"{stem}_{method}"
    raw = np.genfromtxt(out_folder / f"{prefix}_output_raw.csv", delimiter=",")
    masked = np.genfromtxt(out_folder / f"{prefix}_output_masked.csv", delimiter=",")
    out = out_folder / f"{prefix}_classes_output.png"
    plot_classes(raw, masked, frame, ground, f"{label} generation - {stem} - Ic classes", out, label)
    print(f"Written: {out}")


def run_method(method: str, input_m: npt.NDArray[np.float64], cs_folder: Path, stem: str, frame: Dict[str, Any],
               ground: npt.NDArray[np.float64], model_path: Path, seed: Optional[int]) -> None:
    """Fill the cross-section with one method, mask it, and write its CSVs and figures to 2_<method>.

    Args:
        method: method name, a key of METHOD_LABELS.
        input_m: input matrix of shape (n_rows, n_cols), Ic at the data cells and 0 elsewhere [-].
        cs_folder: cross-section folder; outputs go to its 2_<method> subfolder.
        stem: cross-section name used as file prefix, e.g. cs_O62,7.
        frame: cross-section frame from `read_frame`.
        ground: ground elevation at each column centre [m NAP].
        model_path: SchemaGAN .h5 model, only used by the schemagan method.
        seed: random seed for the method; None gives a new realization each run.
    """
    label = METHOD_LABELS[method]
    out_folder = cs_folder / f"2_{method}"
    prefix = f"{stem}_{method}"

    # Model step: each method returns `raw`, the full 32 x 512 Ic matrix, unmasked
    if method == "schemagan":
        raw = generate_schemagan(input_m, frame, model_path, seed)
    elif method == "tabpfn":
        raw = generate_tabpfn(input_m, seed)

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
    print(f"Outputs written to: {out_folder}")


def main():
    args = _parse_args()
    methods = list(dict.fromkeys(args.method))  # drop repeats, keep the order given
    # Step 1 wrote 1_input; this step reads it and writes 2_<method>, so the methods never overwrite each other
    cs_folder = args.cs_folder
    folder = cs_folder / "1_input"
    input_csv = find_one(folder, "*_schemagan_input.csv")
    frame_json = find_one(folder, "*_schemagan_frame.json")
    stem = input_csv.name[: -len("_schemagan_input.csv")]
    frame = read_frame(frame_json)
    ground = ground_at_columns(folder / frame["profile_csv"], frame)

    # Shortcut: redraw the class figures from existing outputs, no model needed
    if args.classes_plot_only:
        for method in methods:
            redraw_classes(method, cs_folder, stem, frame, ground)
        return

    # checked before any method runs, so a missing model does not stop the run halfway
    if "schemagan" in methods and not args.model.exists():
        sys.exit(f"Model not found: {args.model}")

    # Input matrix (32 x 512 Ic, 0 = no data) must match the frame from step 1
    input_m = np.loadtxt(input_csv, delimiter=",")
    if input_m.shape != (frame["n_rows"], frame["n_cols"]):
        sys.exit(f"Input matrix shape {input_m.shape} does not match the frame {(frame['n_rows'], frame['n_cols'])}")

    for method in methods:
        run_method(method, input_m, cs_folder, stem, frame, ground, args.model, args.seed)


if __name__ == "__main__":
    main()
