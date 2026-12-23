"""Entry point: plot cross-sections defined in the cross-section guide CSV.

For each selected row of the guide (columns cs_id, cs_name, cs_profile,
cpts_in_cs) this finds the profile CSV (in <data-root>/profiles),
places every listed test on the straight line from the profile's first to its
last point, builds its Ic profile (real CPT: geolib_plus Ic; borehole "BHR...":
synthetic Ic, seed 42), adds augmented copies near the line ends (see
`modules/cross_section/cs_augment.py`: 5 m from the start, 10 m and 50 m from
the end) and writes to <out-root>/cross_sections/<stem>/1_input/:

    <stem>_cross_section_<a>.png   distance along the line vs elevation (m NAP), frame drawn
    <stem>_tests_<a>.csv           one row per test incl. copies (augmented, copy_of): position, offset, ground level, status
    <stem>_ic_profiles_<a>.csv     every Ic sample: name, kind, distance_along_m, depth_m, elevation_m_nap, ic, augmented
    <stem>_profile.csv         copy of the ground profile (the outputs of this cross-section are self-contained)
    <stem>_profile_filled.csv  only if the profile has missing elevations: the profile with gaps
                               filled by linear interpolation (elev_nap), original values in
                               elev_nap_raw and filled rows flagged in elev_filled
    <stem>_input_<v>.csv       the model input: <rows> lines x 512 comma-separated values,
                               no header, no index; Ic or 0 (see cs_matrix.py for the rules)
    <stem>_input_<v>_info.txt  frame, rules, which test fills which column, row elevations
    <stem>_input_<v>.png       image of the matrix (white = 0)
    <stem>_frame_<v>.json      frame and the profile CSV used for the ground
  The cross-section figure, tests and Ic profiles are per <a> = "aug" (with the augmented copies) or "noaug"
  (real tests only). SchemaGAN matrix files (512 columns, per section or window) are per <v> = <a>_<res>_512px,
  res = "32px" (32 rows) or "64px" (64 rows): 4 combinations; step 2 picks one per run (e.g. aug_64px_512px).
  TabPFN grid files are per <v> = <a>_<res>_grid, res = "64px" or "full" (rows of 0.02 m, the sample spacing
  of the tests), always on the whole line (never windowed): columns of X_SPACING_M (0.25 m), wider when the grid
  would exceed TABPFN_MAX_CELLS (cs_data.py); the frame json gives the column width.

(<stem> is the profile name without a trailing "_profile", e.g. cs_O62,7_profile.csv -> cs_O62,7.)

Augmentation (copies of the nearest test near the line ends, see modules/cross_section/cs_augment.py):
distances come from --augment-left / --augment-right / --no-augment, else from the guide columns
augment_left_m / augment_right_m ("2;5;8" = three copies, empty cell = none), else the defaults
(5 m from A; 10 m and 50 m from B).

Windows (long lines with many tests, see modules/cross_section/cs_split.py): with --window-size N (or guide
column window_size) the tests are cut into overlapping windows of up to N tests (--window-overlap, default 2;
--window-margin-m). All windows share one folder; files get a suffix: <stem>_1of2_*, <stem>_2of2_*. The profile
is cropped to each window, despiked and thinned (<stem>_<i>of<k>_profile.csv). No augmentation for windows.

Inputs (defaults; --data-root moves them all):
    <data-root>/cs_guide.csv            <data-root>/profiles/            <data-root>/raw/coordinates.csv
    <data-root>/raw/cpts/               <data-root>/raw/boreholes/
Nothing is ever written under <data-root>.

Run with (defaults: data-root = data/, out-root = res/benchmark/):
    .venv/Scripts/python.exe src/run_cross_section_plot.py [--cs-id 1] [--cs-name "62,7"]
"""

import argparse
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to sys.path

from modules.borehole_ic.file_lookup import index_files  # noqa: E402
from modules.cross_section.cs_augment import (  # noqa: E402
    AUGMENT_LEFT_FROM_START_M, AUGMENT_RIGHT_FROM_END_M, augment_cross_section, occupied_columns, parse_distances,
)
from modules.cross_section.cs_data import (  # noqa: E402
    collect_cross_section, find_profile, load_coordinate_index, read_guide, read_profile_line, schemagan_frame, split_names,
    X_SPACING_M,
)
from modules.cross_section.cs_matrix import build_matrix, write_frame_json, write_matrix_csv, write_metadata  # noqa: E402
from modules.cross_section.cs_plot import plot_cross_section, plot_matrix_preview  # noqa: E402
from modules.cross_section.cs_split import (  # noqa: E402
    DEFAULT_WINDOW_OVERLAP, clean_profile, parse_optional_number, window_bounds, window_label, window_ranges,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STRAIGHTNESS_WARNING_M = 1.0


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="Input root (default data/).")
    parser.add_argument("--out-root", type=Path, default=REPO_ROOT / "res" / "benchmark", help="Output root (default res/benchmark/).")
    parser.add_argument("--cs-guide", type=Path, default=None, help="Cross-section guide CSV (default <data-root>/cs_guide.csv).")
    parser.add_argument("--cs-id", action="append", help="Only this cs_id (repeatable). Default: all rows.")
    parser.add_argument("--cs-name", action="append", help="Only this cs_name (repeatable). Default: all rows.")
    parser.add_argument("--augment-left", type=float, nargs="*", default=None, metavar="M",
                        help="Copies at these distances (m) from the start A, e.g. 2 5 8; no value = none. "
                             "Overrides the guide column augment_left_m.")
    parser.add_argument("--augment-right", type=float, nargs="*", default=None, metavar="M",
                        help="Copies at these distances (m) back from the end B, e.g. 10 50; no value = none. "
                             "Overrides the guide column augment_right_m.")
    parser.add_argument("--no-augment", action="store_true", help="No augmented copies at all.")
    parser.add_argument("--x-spacing", type=float, default=X_SPACING_M, metavar="M",
                        help=f"TabPFN grid: column width in metres (default {X_SPACING_M}). Made wider on very long "
                             "lines so the grid stays within the cell limit (cs_data.TABPFN_MAX_CELLS).")
    parser.add_argument("--window-size", type=int, default=None, metavar="N",
                        help="Split a section with more than N tests into overlapping windows of N tests. "
                             "Overrides the guide column window_size (empty = no splitting).")
    parser.add_argument("--window-overlap", type=int, default=None, metavar="K",
                        help=f"Minimum number of tests shared by neighbouring windows (default {DEFAULT_WINDOW_OVERLAP}; "
                             "guide column window_overlap).")
    parser.add_argument("--window-margin-m", type=float, default=None, metavar="M",
                        help="Margin (m) around the first and last test of a window (default half the median test spacing; "
                             "guide column window_margin_m).")
    parser.add_argument("--profiles-dir", type=Path, default=None, help="Folder with the ground profile CSVs (default <data-root>/profiles).")
    parser.add_argument("--coords-dir", type=Path, default=None, help="Folder with coordinate CSVs (name, x, y) (default <data-root>/raw).")
    parser.add_argument("--cpt-dir", type=Path, default=None, help="Folder with CPT .gef/.xml files (default <data-root>/raw/cpts).")
    parser.add_argument("--borehole-dir", type=Path, default=None, help="Folder with borehole BRO XMLs (default <data-root>/raw/boreholes).")
    args = parser.parse_args()
    root = args.data_root
    args.cs_guide = args.cs_guide or root / "cs_guide.csv"
    args.profiles_dir = args.profiles_dir or root / "profiles"
    args.coords_dir = args.coords_dir or root / "raw"
    args.cpt_dir = args.cpt_dir or root / "raw" / "cpts"
    args.borehole_dir = args.borehole_dir or root / "raw" / "boreholes"
    return args


def _augmentation_distances(args, guide, row):
    """(left, right) augmentation distances for one guide row."""
    if args.no_augment:
        return (), ()
    left = tuple(args.augment_left) if args.augment_left is not None else (
        parse_distances(getattr(row, "augment_left_m", None)) if "augment_left_m" in guide.columns
        else AUGMENT_LEFT_FROM_START_M)
    right = tuple(args.augment_right) if args.augment_right is not None else (
        parse_distances(getattr(row, "augment_right_m", None)) if "augment_right_m" in guide.columns
        else AUGMENT_RIGHT_FROM_END_M)
    return left, right


def _setting(args_value, guide, row, column):
    """Command-line value if given, else the guide cell (None when the column is missing or empty)."""
    if args_value is not None:
        return args_value
    return parse_optional_number(getattr(row, column, None)) if column in guide.columns else None


def _windows(args, guide, row, line, tests):
    """[None] for one normal section, or one dict (names, left, right) per window of a long section."""
    size = _setting(args.window_size, guide, row, "window_size")
    if size is None:
        return [None]
    overlap = _setting(args.window_overlap, guide, row, "window_overlap")
    overlap = DEFAULT_WINDOW_OVERLAP if overlap is None else overlap
    margin = _setting(args.window_margin_m, guide, row, "window_margin_m")
    placed = tests[(tests["status"] == "ok") & tests["distance_along_m"].notna()]  # already sorted along the line
    ranges = window_ranges(len(placed), int(size), int(overlap))
    if len(ranges) == 1:
        print(f"{len(placed)} tests (window_size {int(size)}): no splitting needed.")
        return [None]
    windows = []
    for first, last in ranges:
        sub = placed.iloc[first:last + 1]
        left, right = window_bounds(sub["distance_along_m"].to_numpy(), line.length_m, margin)
        windows.append({"names": list(sub["name"]), "left": left, "right": right})
    print(f"{len(placed)} tests split into {len(windows)} windows of up to {int(size)} (overlap {int(overlap)}): "
          + "; ".join(f"tests {f + 1}-{l + 1} ({w['left']:.0f}-{w['right']:.0f} m)" for (f, l), w in zip(ranges, windows)))
    return windows


def _write_section(args, guide, row, line, tests, ic_profiles, profile_path, stem, label, window):
    """Frame, augmentation, figures and SchemaGAN input files for one section (the whole line or one window)."""
    section_stem = f"{stem}_{label}" if window else stem
    title_part = f" - window {label.replace('of', ' of ')}" if window else ""
    if window:
        print(f"\n--- window {label}: {window['left']:.1f}-{window['right']:.1f} m along the line ---")

    # Output folder (inputs are never written to); the profile used is written here so the folder is self-contained
    out_dir = args.out_root / "cross_sections" / stem / "1_input"
    out_dir.mkdir(parents=True, exist_ok=True)
    if window:
        keep = tests["name"].isin(window["names"]) | (tests["status"] != "ok")
        tests = tests[keep].reset_index(drop=True)
        tests["number"] = range(1, len(tests) + 1)
        ic_profiles = ic_profiles[ic_profiles["name"].isin(tests["name"])]
        cleaned = clean_profile(line.profile, window["left"], window["right"])
        profile_name = f"{section_stem}_profile.csv"
        cleaned.rename(columns={"elev_nap": "elev_NAP"}).to_csv(out_dir / profile_name, index=False)
        plot_line = replace(line, profile=cleaned, elevation_gaps=[])
        left_m, right_m = (), ()  # no augmentation on a window
        bounds = (window["left"], window["right"])
    else:
        profile_name = profile_path.name
        shutil.copy2(profile_path, out_dir / profile_name)
        if line.elevation_gaps:
            print("Ground elevation interpolated over gaps: "
                  + ", ".join(f"{s:.1f}-{e:.1f} m" for s, e in line.elevation_gaps))
            line.profile.to_csv(out_dir / f"{stem}_profile_filled.csv", index=False)
            profile_name = f"{stem}_profile_filled.csv"
        plot_line = line
        # Distances: command line > guide columns (empty cell = none) > defaults
        left_m, right_m = _augmentation_distances(args, guide, row)
        bounds = (0.0, None)

    # One frame per SchemaGAN resolution (32px, 64px); they differ only in the number of rows, so the
    # columns (and the augmentation) are the same. The 32px frame is used for the cross-section figure.
    frames = {res: schemagan_frame(line, tests, *bounds, profile=plot_line.profile, resolution=res)
              for res in ('32px', '64px')}
    frame = frames["32px"]
    print(f"Frame {frame.n_cols} x {frame.n_rows}: x {frame.left_m:.1f}-{frame.right_m:.1f} m, "
          f"top {frame.top_m_nap:.2f} m NAP ({frame.top_source}), bottom {frame.bottom_m_nap:g} m NAP, "
          f"cell {frame.col_width_m:.3f} x {frame.row_height_m:.3f} m; "
          f"64px: {frames['64px'].row_height_m:.3f} m rows")

    # Two inputs per section: "aug" with copies of tests near the line ends, "noaug" with the real tests only
    # (a section without copies, such as a window, gets two identical inputs)
    variants = {"aug": (left_m, right_m), "noaug": ((), ())}
    for aug, (variant_left, variant_right) in variants.items():
        print(f"\n[{aug}]")
        v_tests, v_ic = augment_cross_section(tests, ic_profiles, line, frame.col_width_m, variant_left, variant_right)
        occupied = occupied_columns(v_tests, frame)
        v_tests.to_csv(out_dir / f"{section_stem}_tests_{aug}.csv", index=False)
        if len(v_ic):
            v_ic.to_csv(out_dir / f"{section_stem}_ic_profiles_{aug}.csv", index=False)
        print(f"occupied columns {occupied}")

        # Cross-section figure (tests along the line, frame, augmented copies)
        fig = plot_cross_section(plot_line, v_tests, v_ic,
                                 title=f"Cross-section {row.cs_name} (cs_id {row.cs_id}){title_part} - "
                                       f"{int((~v_tests['augmented']).sum())} tests + {int(v_tests['augmented'].sum())} augmented copies",
                                 output_path=out_dir / f"{section_stem}_cross_section_{aug}.png", frame=frame, occupied=occupied)
        plt.close(fig)

        # Input matrix per resolution (one column per test, 0 = no data) plus the files step 2 needs
        for res, res_frame in frames.items():
            variant = f"{aug}_{res}_512px"
            matrix, assignments = build_matrix(v_tests, v_ic, res_frame)
            matrix_file = out_dir / f"{section_stem}_input_{variant}.csv"
            write_matrix_csv(matrix, matrix_file)
            write_metadata(out_dir / f"{section_stem}_input_{variant}_info.txt",
                           f"{row.cs_name} (cs_id {row.cs_id}){title_part}, {variant}", res_frame, assignments, matrix, matrix_file.name)
            # The frame json records which profile csv step 2 must use for the ground-surface mask
            write_frame_json(out_dir / f"{section_stem}_frame_{variant}.json", res_frame, assignments, profile_filled=profile_name)
            fig = plot_matrix_preview(matrix, res_frame, assignments,
                                      title=f"Input {res_frame.n_cols} x {res_frame.n_rows} ({variant}) - cross-section {row.cs_name}{title_part}",
                                      output_path=out_dir / f"{section_stem}_input_{variant}.png")
            plt.close(fig)
            dropped = assignments[~assignments["used"]]
            print(f"{variant}: matrix {matrix.shape[0]} x {matrix.shape[1]}, {int((matrix != 0).any(axis=0).sum())} columns "
                  f"with data, {int(np.count_nonzero(matrix))} non-zero cells"
                  + (f"; dropped (same column): {', '.join(dropped['name'])}" if len(dropped) else ""))
        print(assignments[["number", "name", "column", "used", "first_row", "last_row", "n_rows_filled"]].to_string(index=False))
    print(f"Line length {line.length_m:.1f} m. Outputs written to: {out_dir}")


def _write_grid_inputs(args, guide, row, line, tests, ic_profiles, profile_path, stem):
    """TabPFN inputs on the whole line (never split into windows): columns of --x-spacing metres (default X_SPACING_M), wider on very long lines.

    Writes <stem>_input_<aug|noaug>_<64px|full>_grid.csv/png/_info.txt and <stem>_frame_<same>.json to 1_input.
    The grid variants carry no 512-column assumption: the frame json gives the column width."""
    out_dir = args.out_root / "cross_sections" / stem / "1_input"
    out_dir.mkdir(parents=True, exist_ok=True)
    # profile the frame json points to (same handling as for a whole section)
    profile_name = profile_path.name
    shutil.copy2(profile_path, out_dir / profile_name)
    if line.elevation_gaps:
        line.profile.to_csv(out_dir / f"{stem}_profile_filled.csv", index=False)
        profile_name = f"{stem}_profile_filled.csv"
    left_m, right_m = _augmentation_distances(args, guide, row)

    print("\n--- TabPFN grid inputs (whole line) ---")
    for res in ("64px", "full"):
        frame = schemagan_frame(line, tests, 0.0, None, profile=line.profile, resolution=res, x_spacing_m=args.x_spacing)
        print(f"{res}: grid {frame.n_cols} columns x {frame.n_rows} rows, {frame.col_width_m:.3f} m per column")
        for aug, (variant_left, variant_right) in {"aug": (left_m, right_m), "noaug": ((), ())}.items():
            variant = f"{aug}_{res}_grid"
            v_tests, v_ic = augment_cross_section(tests, ic_profiles, line, frame.col_width_m, variant_left, variant_right)
            matrix, assignments = build_matrix(v_tests, v_ic, frame)
            matrix_file = out_dir / f"{stem}_input_{variant}.csv"
            write_matrix_csv(matrix, matrix_file)
            write_metadata(out_dir / f"{stem}_input_{variant}_info.txt", f"{row.cs_name} (cs_id {row.cs_id}), {variant}",
                           frame, assignments, matrix, matrix_file.name)
            write_frame_json(out_dir / f"{stem}_frame_{variant}.json", frame, assignments, profile_filled=profile_name)
            fig = plot_matrix_preview(matrix, frame, assignments, title=f"Input {frame.n_cols} x {frame.n_rows} ({variant}) - cross-section {row.cs_name}",
                                      output_path=out_dir / f"{stem}_input_{variant}.png")
            plt.close(fig)
            dropped = assignments[~assignments["used"]]
            print(f"{variant}: {int((matrix != 0).any(axis=0).sum())} columns with data, {int(np.count_nonzero(matrix))} non-zero cells"
                  + (f"; dropped (same column): {', '.join(dropped['name'])}" if len(dropped) else ""))


def main():
    args = _parse_args()

    # Select the cross-sections to process from the guide
    guide = read_guide(args.cs_guide)
    if args.cs_id:
        guide = guide[guide["cs_id"].str.strip().isin([s.strip() for s in args.cs_id])]
    if args.cs_name:
        guide = guide[guide["cs_name"].str.strip().isin([s.strip() for s in args.cs_name])]
    if not len(guide):
        sys.exit("No cross-section selected from the guide.")

    # Look-up tables: test name -> coordinates, and test name -> CPT / borehole file
    coord_index = load_coordinate_index(args.coords_dir)
    cpt_index = index_files(args.cpt_dir, {".gef", ".xml"})
    borehole_index = index_files(args.borehole_dir, {".xml"})

    for row in guide.itertuples():
        print(f"\n=== cs_id {row.cs_id} '{row.cs_name}' ===")

        names = split_names(row.cpts_in_cs if isinstance(row.cpts_in_cs, str) else "")
        if not names:
            print("No tests listed in the guide; skipped.")
            continue

        # 1. Ground profile: the line that all tests are projected onto (straight A-B, or the path if curved)
        profile_path = find_profile(args.profiles_dir, row.cs_profile)
        line = read_profile_line(profile_path)
        if line.polyline is not None:
            print(f"Curved profile (up to {line.max_deviation_m:.0f} m from the chord A-B): tests are projected onto the path, "
                  f"distances run along it ({line.length_m:.1f} m)")
        elif line.max_deviation_m > STRAIGHTNESS_WARNING_M:
            print(f"WARNING: profile points deviate up to {line.max_deviation_m:.1f} m from the straight line A-B")

        # 2. Place every listed test on the line and build its Ic profile (CPT: measured, borehole: synthetic)
        tests, ic_profiles = collect_cross_section(names, line, coord_index, cpt_index, borehole_index)
        stem = profile_path.stem[: -len("_profile")] if profile_path.stem.endswith("_profile") else profile_path.stem

        # 3. One section, or overlapping windows when the guide / command line sets window_size and there are more tests
        windows = _windows(args, guide, row, line, tests)
        for i, window in enumerate(windows, start=1):
            label = window_label(i, len(windows)) if window else ""
            _write_section(args, guide, row, line, tests, ic_profiles, profile_path, stem, label, window)
        # 4. TabPFN inputs: always the whole line, on a metre grid
        _write_grid_inputs(args, guide, row, line, tests, ic_profiles, profile_path, stem)


if __name__ == "__main__":
    main()
