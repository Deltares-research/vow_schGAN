"""Soil layers and a D-Stability model from the filled cross-sections (uses d_series_parser.schemagan_layers).

Input (per section / window, in <cs-folder>), for a run = <method>_<variant> (e.g. tabpfn_noaug_full):
    1_input\\<stem>_frame_<variant>.json   frame and name of the ground profile csv
    1_input\\<profile csv>                 ground profile named in the frame
    2_fill\\<run>\\<stem>_<run>_output_masked.csv   filled, masked Ic matrix
Output in <cs-folder>\\3_layers:
    <stem>_<run>_layer_statistics.csv   one row per soil layer
    <stem>_<run>_layers.stix            D-Stability model (and ..._calculated.stix when calculate=True)
"""

from pathlib import Path

import pandas as pd
from d_series_parser.schemagan_layers import Settings, ic_to_layers, read_section, write_dstability

from modules.cross_section.cs_mask import ground_at_columns, read_frame, surface_mask, write_matrix
from modules.cross_section.cs_vertical import full_to_rows


def make_layers(cs_folder, method, variant, part=None, calculate=False, console=None):
    """Layers + D-Stability model for every filled section (window) of one run of one cross-section folder.

    Inputs: cs_folder (res\\cross_sections\\<stem>), method ('schemagan' or 'tabpfn'), variant (e.g. 'aug_64px'),
    part (e.g. '1of2' or None), calculate (run the D-Stability Console), console (path to the console exe, None =
    package default).
    Returns a list of (section stem, number of layers, factor of safety or None, error text or None)."""
    cs_folder = Path(cs_folder)
    out_dir = cs_folder / "3_layers"
    out_dir.mkdir(exist_ok=True)
    run = f"{method}_{variant}"

    # One result per filled section; a window of a split cross-section is its own section
    masked_files = sorted((cs_folder / "2_fill" / run).glob(f"*_{run}_output_masked.csv"))
    results = []
    for ic_csv in masked_files:
        stem = ic_csv.name[: -len(f"_{run}_output_masked.csv")]
        if part and not stem.endswith(f"_{part}"):
            continue
        frame_json = cs_folder / "1_input" / f"{stem}_frame_{variant}.json"
        profile_csv = cs_folder / "1_input" / read_frame(frame_json)["profile_csv"]
        try:
            if variant.endswith("_full"):
                # The layer method cannot handle the many tiny regions of a full-resolution matrix ("face still has a
                # hole"): layer the result resampled to the 64px rows of the same input instead
                frame_64 = cs_folder / "1_input" / f"{stem}_frame_{variant.replace('_full', '_64px')}.json"
                full = pd.read_csv(ic_csv, header=None).to_numpy()  # empty fields (masked cells) load as NaN
                frame = read_frame(frame_64)
                keep = surface_mask(frame, ground_at_columns(profile_csv, frame))
                ic_csv = out_dir / f"{stem}_{run}_64px_ic.csv"
                write_matrix(full_to_rows(full, read_frame(frame_json), frame, keep), ic_csv)
                frame_json = frame_64
            # Ic matrix -> layer polygons -> statistics and D-Stability model
            section = read_section(ic_csv=ic_csv, frame_json=frame_json, profile_csv=profile_csv)
            # the method's pixel sizes are tuned for 32 rows: scale the vertical smoothing and the region areas
            # (barrier_px, min_px) by the row factor, so 64px and full give layers of the same size in metres
            factor = read_frame(frame_json)["n_rows"] / 32
            defaults = Settings()
            settings = Settings(sigma_z=defaults.sigma_z * factor,
                                barrier_px=round(defaults.barrier_px * factor),
                                min_px=round(defaults.min_px * factor))
            layers = ic_to_layers(section, settings=settings)
            layers.statistics_table().to_csv(out_dir / f"{stem}_{run}_layer_statistics.csv", index=False)
            out = write_dstability(layers, out_dir / f"{stem}_{run}_layers.stix", calculate=calculate, console=console)
            fos = out.factor_of_safety if calculate else None
            results.append((stem, len(layers.polygons), fos, None))
        except Exception as error:  # one failing window must not stop the others
            results.append((stem, None, None, f"{type(error).__name__}: {error}"))
    return results
