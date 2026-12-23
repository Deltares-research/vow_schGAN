"""Map every DAM surface line to the parallel cross-sections and to nearby CPTs / boreholes.

For each DAM line (Oost: BPO2 crosses Of_paral and Ob_paral, West: BPW2 crosses Wf_paral and Wb_paral):
  - find where it crosses the front and the back parallel line (flag it if the number of crossings is not 1);
  - take the Ic column of the 2025-method SchemaGAN mosaic of that parallel line at the crossing;
  - list the CPTs / boreholes within 50 m of the DAM line.
Outputs (res/dam):
  dam_guide.csv                     one row per DAM line (crossings, mosaic columns, nearby tests)
  columns/<dike>_<location>_<front|back>.csv   elevation (m NAP) and Ic of the extracted mosaic column
  maps/<dike>_<location>.png        overview map + the two columns of every DAM line
  maps/overview_<dike>.png          all lines of one dike

Mosaic geometry (rebuilt from the 2025 outputs): the mosaic x axis is the distance along the polyline through the
CPT / borehole positions (cpt_coords_with_distances.csv). Column j is at xmin + j * dx, with xmin and dx taken
from the section manifest in the same way as core/create_mosaic.py. Row i is at y_top + i/63 * (y_bottom - y_top).

Run: .venv\\Scripts\\python.exe src\\dam\\dam_anchors.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from modules.visualization import create_ic_class_colormap  # noqa: E402  (2026 soil-class colours)
DAM_ROOT = REPO_ROOT / "data" / "DAM"
OUT_DIR = REPO_ROOT / "res" / "dam"
CS_DIR = REPO_ROOT / "res" / "benchmark" / "cross_sections"
PROJECTS = {"Oost": "DAM BPO2", "West": "DAM BPW2"}
PARALLELS = {"Oost": {"front": "of_paral", "back": "ob_paral"}, "West": {"front": "wf_paral", "back": "wb_paral"}}
N_COLS_SECTION = 512  # columns of one SchemaGAN window
NEAR_M = 50  # radius around the DAM line for CPTs / boreholes


def read_surfacelines(path):
    """Return {location id: (n x 3 array of x, y, z)} from a DAM surfacelines.csv."""
    lines = {}
    for text in path.read_text().splitlines()[1:]:
        values = [v for v in text.split(";") if v != ""]
        lines[values[0]] = np.array(values[1:], dtype=float).reshape(-1, 3)
    return lines


def load_parallel(name):
    """Load one parallel line: profile line, CPT polyline and the 2025 mosaic with its metre / elevation axes."""
    exp = CS_DIR / f"cs_{name}" / "2_fill" / "schemagan_2025ver"
    profile = pd.read_csv(REPO_ROOT / "data" / "profiles" / f"cs_{name}_profile.csv")
    coords = pd.read_csv(exp / "3_sections" / "cpt_coords_with_distances.csv")
    manifest = pd.read_csv(exp / "3_sections" / "manifest_sections.csv")
    depth = pd.read_json(exp / "depth_range.json", typ="series")
    mosaic = pd.read_csv(exp / f"cs_{name}_mosaic_2025ver.csv").values

    # Same placement as create_mosaic.compute_section_placement: x0 of each section includes its left padding
    total_span = manifest["span_m"] + manifest["left_pad_m"] + manifest["right_pad_m"]
    dx_section = total_span / (N_COLS_SECTION - 1)
    x0 = coords.loc[manifest["start_idx"], "cum_along_m"].values - manifest["left_pad_m"].values
    xmin, dx = x0.min(), float(np.median(dx_section))

    n_rows = mosaic.shape[0]
    elevation = depth["y_top_m"] + np.arange(n_rows) / (n_rows - 1) * (depth["y_bottom_m"] - depth["y_top_m"])
    return {
        "name": name, "profile": profile, "profile_line": LineString(profile[["x", "y"]].values),
        "cpt_line": LineString(coords[["x", "y"]].values), "cpt_names": set(coords["name"]),
        "xmin": xmin, "dx": dx, "mosaic": mosaic, "elevation": elevation,
    }


def cross(dam_line, par):
    """Crossing of a DAM line with a parallel line: number of crossings, first point and its position / angle."""
    inter = dam_line.intersection(par["profile_line"])
    points = [] if inter.is_empty else (list(inter.geoms) if hasattr(inter, "geoms") else [inter])
    points = [p for p in points if p.geom_type == "Point"]
    out = {"n_cross": len(points)}
    if not points:
        return out, None
    p = points[0]
    par_dist = par["profile_line"].project(p)
    a = np.array(dam_line.interpolate(dam_line.project(p) + 1).coords[0]) - np.array(dam_line.interpolate(max(dam_line.project(p) - 1, 0)).coords[0])
    b = np.array(par["profile_line"].interpolate(par_dist + 1).coords[0]) - np.array(par["profile_line"].interpolate(max(par_dist - 1, 0)).coords[0])
    # Ground level of the parallel line at the crossing; linear interpolation over gaps (NaN) in the profile elevation
    valid = par["profile"].dropna(subset=["elev_NAP"])
    out.update({
        "x": round(p.x, 1), "y": round(p.y, 1),
        "dam_dist_m": round(dam_line.project(p), 1),
        "par_dist_m": round(par_dist, 1),
        "par_ground_nap": round(float(np.interp(par_dist, valid["dist"], valid["elev_NAP"])), 2),
        "angle_deg": round(float(np.degrees(np.arccos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)))), 1),
    })
    return out, p


def mosaic_column(par, p):
    """Mosaic column at point p: project p on the CPT polyline (the mosaic x axis), then pick the nearest pixel."""
    s = par["cpt_line"].project(p)
    j = int(round((s - par["xmin"]) / par["dx"]))
    return j, s, par["cpt_line"].distance(p)


# ---- Inputs ----
parallels = {name: load_parallel(name) for d in PARALLELS.values() for name in d.values()}
tests = pd.read_csv(REPO_ROOT / "data" / "raw" / "coordinates.csv")
test_points = [Point(x, y) for x, y in zip(tests["x"], tests["y"])]
guide = pd.read_csv(REPO_ROOT / "data" / "cs_guide.csv")
# tests already used to build one of the parallel lines
used_in_parallel = set()
for text in guide[guide["cs_name"].str.contains("_paral")]["cpts_in_cs"]:
    used_in_parallel |= {t.strip() for t in text.split(",")}

(OUT_DIR / "columns").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "maps").mkdir(parents=True, exist_ok=True)

# ---- Per DAM line ----
rows, results = [], {}
for dike, folder in PROJECTS.items():
    for location, coords in read_surfacelines(DAM_ROOT / folder / "csv" / "surfacelines.csv").items():
        line = LineString(coords[:, :2])
        row = {"dike": dike, "location": location, "line_length_m": round(line.length, 1)}
        found = {}

        for side, name in PARALLELS[dike].items():
            par = parallels[name]
            info, p = cross(line, par)
            row.update({f"{side}_{k}": v for k, v in info.items()})
            row[f"{side}_parallel"] = name
            if p is None:
                continue
            j, s, offset = mosaic_column(par, p)
            inside = 0 <= j < par["mosaic"].shape[1]
            row[f"{side}_mosaic_col"] = j
            row[f"{side}_cpt_polyline_offset_m"] = round(offset, 1)
            # Large offset = crossing beyond the first / last CPT or borehole (column clamped to that end) or far from the polyline
            row[f"{side}_offset_gt_20m"] = bool(offset > 20)
            row[f"{side}_in_mosaic"] = inside
            if inside:
                column = pd.DataFrame({"elevation_m_nap": par["elevation"], "ic": par["mosaic"][:, j]})
                # Ground mask: no soil above the ground level of the parallel line at the crossing
                column.loc[column["elevation_m_nap"] > info["par_ground_nap"], "ic"] = np.nan
                path = OUT_DIR / "columns" / f"{dike}_{location.replace(',', '_')}_{side}.csv"
                column.to_csv(path, index=False)
                row[f"{side}_column_csv"] = str(path.relative_to(REPO_ROOT))
                found[side] = (p, column)

        # CPTs / boreholes within 50 m of the DAM line
        distances = np.array([line.distance(pt) for pt in test_points])
        near = np.where(distances <= NEAR_M)[0]
        near = near[np.argsort(distances[near])]
        row["n_tests_50m"] = len(near)
        row["tests_50m"] = "; ".join(
            f"{tests['name'].iloc[i]} ({distances[i]:.0f} m, at {line.project(test_points[i]):.0f} m)" for i in near)
        row["n_cpt_50m"] = int(sum(tests["name"].iloc[i].startswith("CPT") for i in near))
        row["n_bhr_50m"] = int(sum(tests["name"].iloc[i].startswith("BHR") for i in near))
        row["tests_50m_not_in_parallel"] = "; ".join(
            tests["name"].iloc[i] for i in near if tests["name"].iloc[i] not in used_in_parallel)
        rows.append(row)
        results[(dike, location)] = {"line": line, "found": found, "near": near, "coords": coords}

table = pd.DataFrame(rows)
table.to_csv(OUT_DIR / "dam_guide.csv", index=False)

# ---- Maps ----
parallel_colors = {"of_paral": "tab:blue", "ob_paral": "tab:cyan", "wf_paral": "tab:orange", "wb_paral": "tab:brown"}


ic_cmap, ic_vmin, ic_vmax = create_ic_class_colormap()  # the six soil classes used in the mosaics


def draw_parallels(ax, names):
    """Draw the parallel lines in the given list of names."""
    for name in names:
        ax.plot(*parallels[name]["profile_line"].xy, lw=1.5, color=parallel_colors[name], label=name)


for (dike, location), res in results.items():
    line, found, near = res["line"], res["found"], res["near"]
    fig = plt.figure(figsize=(21, 6.5))
    grid = fig.add_gridspec(1, 3, width_ratios=[2, 1, 2.2])
    ax, ax_col, ax_sec = fig.add_subplot(grid[0]), fig.add_subplot(grid[1]), fig.add_subplot(grid[2])
    row_ground = {side: table.loc[(table["dike"] == dike) & (table["location"] == location), f"{side}_par_ground_nap"].iloc[0]
                  for side in found}

    # Map: window around the DAM line plus a margin so the crossings and the parallel lines are visible
    xmin_, ymin_, xmax_, ymax_ = line.bounds
    margin = 400
    ax.set_xlim(xmin_ - margin, xmax_ + margin)
    ax.set_ylim(ymin_ - margin, ymax_ + margin)
    draw_parallels(ax, PARALLELS[dike].values())
    ax.plot(*line.xy, color="red", lw=2, label=f"DAM {dike} {location}")
    inside = tests[(tests["x"].between(xmin_ - margin, xmax_ + margin)) & (tests["y"].between(ymin_ - margin, ymax_ + margin))]
    ax.plot(inside["x"], inside["y"], ".", ms=4, color="lightgrey", label="other CPT / borehole")
    for i in near:
        is_cpt = tests["name"].iloc[i].startswith("CPT")
        ax.plot(tests["x"].iloc[i], tests["y"].iloc[i], "^" if is_cpt else "s", color="green", ms=8, mec="k",
                label=f"{'CPT' if is_cpt else 'borehole'} within {NEAR_M} m")
    for side, (p, _) in found.items():
        ax.plot(p.x, p.y, "o", color="gold", mec="k", ms=10, label=f"crossing {side}")
    ax.set_aspect("equal")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))  # one legend entry per label
    ax.legend(unique.values(), unique.keys(), fontsize=7, loc="best")
    ax.set_title(f"{dike} {location}: {len(near)} tests within {NEAR_M} m")

    # Extracted Ic columns (front and back) against elevation
    for side, (p, column) in found.items():
        ax_col.step(column["ic"], column["elevation_m_nap"], where="mid", label=side)
    for boundary in [2.05, 2.6, 2.95, 3.3, 3.6]:
        ax_col.axvline(boundary, color="lightgrey", lw=0.6)
    ax_col.set_xlabel("Ic (-)")
    ax_col.set_ylabel("Elevation (m NAP)")
    ax_col.set_title("Mosaic column at the crossings")
    ax_col.legend()

    # 2D section along the DAM line: ground of the DAM line, the Ic columns at the crossings as coloured strips,
    # ground level of the parallel lines at the crossings and the CPTs / boreholes within 50 m
    coords = res["coords"]
    dam_dist = [line.project(Point(x, y)) for x, y in coords[:, :2]]
    ax_sec.plot(dam_dist, coords[:, 2], color="red", lw=2, label="DAM ground")
    strip_width = 0.04 * line.length
    for side, (p, column) in found.items():
        d = line.project(p)
        z = column["elevation_m_nap"].values
        z_edges = np.concatenate([[z[0] + (z[0] - z[1]) / 2], (z[:-1] + z[1:]) / 2, [z[-1] + (z[-1] - z[-2]) / 2]])
        ax_sec.pcolormesh([d - strip_width / 2, d + strip_width / 2], z_edges, column["ic"].values[:, None],
                          cmap=ic_cmap, vmin=ic_vmin, vmax=ic_vmax)
        ax_sec.plot(d, row_ground[side], "k_", ms=14)
        ax_sec.text(d, z.max() + 0.5, side, ha="center", fontsize=9)
    for k, i in enumerate(near):
        ax_sec.axvline(line.project(test_points[i]), color="green", ls="--", lw=1,
                       label=f"CPT / borehole within {NEAR_M} m" if k == 0 else None)
    ax_sec.set_xlabel("Distance along the DAM line (m)")
    ax_sec.set_ylabel("Elevation (m NAP)")
    ax_sec.set_title("Section: DAM ground and Ic columns (colour = soil class; black bar = parallel ground)")
    ax_sec.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "maps" / f"{dike}_{location.replace(',', '_')}.png", dpi=100)
    plt.close(fig)

# Overview per dike: parallel lines, all DAM lines, crossings and tests within 50 m
for dike in PROJECTS:
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.plot(tests["x"], tests["y"], ".", ms=2, color="lightgrey", label="CPT / borehole")
    draw_parallels(ax, PARALLELS[dike].values())
    near_all = set()
    for (d, location), res in results.items():
        if d != dike:
            continue
        ax.plot(*res["line"].xy, color="red", lw=0.8)
        near_all |= set(res["near"])
        for side, (p, _) in res["found"].items():
            ax.plot(p.x, p.y, "o", color="gold", mec="k", ms=3)
    ax.plot(tests["x"].iloc[list(near_all)], tests["y"].iloc[list(near_all)], ".", ms=5, color="green",
            label=f"within {NEAR_M} m of a DAM line")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title(f"{dike}: DAM lines (red), parallel lines, crossings (yellow)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "maps" / f"overview_{dike}.png", dpi=130)
    plt.close(fig)

# ---- Console summary and checks ----
for side in ["front", "back"]:
    print(f"\n{side}: crossings per line:", table.groupby(["dike", f"{side}_n_cross"]).size().to_dict())
    print(f"{side}: crossing outside the mosaic:", int((table[f"{side}_in_mosaic"] == False).sum() + table[f"{side}_in_mosaic"].isna().sum()))
    print(table.groupby("dike")[f"{side}_cpt_polyline_offset_m"].describe().round(1).to_string())
print("\nlines with >= 1 test within 50 m:", table[table["n_tests_50m"] > 0].groupby("dike").size().to_dict())
print("written:", OUT_DIR / "dam_guide.csv")
