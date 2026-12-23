"""Data coverage of the DAM surface lines: where does each line cross the parallel cross-sections, and which CPTs / boreholes are near it.

For every DAM surface line (Oost: BPO2, West: BPW2) this finds
  - the crossing with the back-parallel profile lines (ob_paral, wb_paral): position along the DAM line, along the
    parallel line, ground level of the parallel line there, crossing angle;
  - the number of CPTs / boreholes within 50, 100 and 250 m of the DAM line and the distance to the nearest one.
Writes res/dam/coverage.csv and a map res/dam/coverage_map.png.

Run: .venv\\Scripts\\python.exe src\\dam_coverage.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import LineString, Point

REPO_ROOT = Path(__file__).resolve().parents[2]
DAM_ROOT = REPO_ROOT / "data" / "DAM"
OUT_DIR = REPO_ROOT / "res" / "dam"
PROJECTS = {"Oost": "DAM BPO2", "West": "DAM BPW2"}
PARALLELS = {"ob_paral": "cs_ob_paral_profile.csv", "wb_paral": "cs_wb_paral_profile.csv"}
# back-parallel of each dike: Oost lines cross ob_paral, West lines cross wb_paral
DIKE_PARALLEL = {"Oost": "ob_paral", "West": "wb_paral"}


def read_surfacelines(path):
    """Return {location id: (n x 3 array of x, y, z)} from a DAM surfacelines.csv."""
    lines = {}
    for text in path.read_text().splitlines()[1:]:
        values = [v for v in text.split(";") if v != ""]
        coords = np.array(values[1:], dtype=float).reshape(-1, 3)
        lines[values[0]] = coords
    return lines


# Parallel profile lines (RD x, y and ground level) and the CPT / borehole positions
parallel = {name: pd.read_csv(REPO_ROOT / "data" / "profiles" / file) for name, file in PARALLELS.items()}
parallel_lines = {name: LineString(df[["x", "y"]].values) for name, df in parallel.items()}
tests = pd.read_csv(REPO_ROOT / "data" / "raw" / "coordinates.csv")
test_points = [Point(x, y) for x, y in zip(tests["x"], tests["y"])]

rows = []
for dike, folder in PROJECTS.items():
    for location, coords in read_surfacelines(DAM_ROOT / folder / "csv" / "surfacelines.csv").items():
        line = LineString(coords[:, :2])
        row = {"dike": dike, "location": location, "line_length_m": round(line.length, 1)}

        # Crossings with each parallel line (first crossing point only; the number of crossings is kept as a check)
        for name, par_line in parallel_lines.items():
            crossing = line.intersection(par_line)
            points = [] if crossing.is_empty else (list(crossing.geoms) if hasattr(crossing, "geoms") else [crossing])
            points = [p for p in points if p.geom_type == "Point"]
            row[f"{name}_n_cross"] = len(points)
            if points:
                p = points[0]
                par_dist = par_line.project(p)
                df = parallel[name]
                # direction vectors of both lines at the crossing, to get the crossing angle
                a = np.array(line.interpolate(line.project(p) + 1).coords[0]) - np.array(line.interpolate(max(line.project(p) - 1, 0)).coords[0])
                b = np.array(par_line.interpolate(par_dist + 1).coords[0]) - np.array(par_line.interpolate(max(par_dist - 1, 0)).coords[0])
                angle = np.degrees(np.arccos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)))
                row[f"{name}_x"] = round(p.x, 1)
                row[f"{name}_y"] = round(p.y, 1)
                row[f"{name}_dam_dist_m"] = round(line.project(p), 1)
                row[f"{name}_par_dist_m"] = round(par_dist, 1)
                row[f"{name}_par_ground_nap"] = round(float(np.interp(par_dist, df["dist"], df["elev_NAP"])), 2)
                row[f"{name}_angle_deg"] = round(angle, 1)

        # CPTs / boreholes near the DAM line
        distances = np.array([line.distance(p) for p in test_points])
        row["nearest_test_m"] = round(distances.min(), 1)
        row["nearest_test"] = tests["name"].iloc[distances.argmin()]
        for radius in (50, 100, 250):
            row[f"tests_within_{radius}m"] = int((distances <= radius).sum())
        rows.append(row)

table = pd.DataFrame(rows)
OUT_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT_DIR / "coverage.csv", index=False)

# Console overview
print(table.groupby("dike").size().rename("n_lines").to_string())
for name in PARALLELS:
    print(f"\n{name}: crossings per line:", table.groupby(["dike", f"{name}_n_cross"]).size().to_dict())
    print(table.groupby("dike")[f"{name}_angle_deg"].describe().round(1).to_string())
print("\nTests near the DAM lines (number of lines):")
print(table.groupby("dike")[["nearest_test_m"]].describe().round(0).to_string())
for radius in (50, 100, 250):
    print(f"lines with >=1 test within {radius} m:", table[table[f"tests_within_{radius}m"] > 0].groupby("dike").size().to_dict())

# Map: parallel lines, DAM lines, CPTs and boreholes
fig, ax = plt.subplots(figsize=(12, 9))
ax.plot(tests["x"], tests["y"], ".", ms=3, color="grey", label="CPT / borehole")
for name, par_line in parallel_lines.items():
    ax.plot(*par_line.xy, lw=1.5, label=name)
for dike, folder in PROJECTS.items():
    for i, coords in enumerate(read_surfacelines(DAM_ROOT / folder / "csv" / "surfacelines.csv").values()):
        ax.plot(coords[:, 0], coords[:, 1], lw=0.6, color="tab:red" if dike == "Oost" else "tab:green",
                label=f"DAM {dike}" if i == 0 else None)
ax.set_aspect("equal")
ax.legend()
ax.set_title("DAM surface lines, back-parallel lines and CPTs / boreholes (RD)")
fig.tight_layout()
fig.savefig(OUT_DIR / "coverage_map.png", dpi=150)
print("\nwritten:", OUT_DIR / "coverage.csv", OUT_DIR / "coverage_map.png")
