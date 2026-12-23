"""Plan the SchemaGAN input of every DAM line: crop window and 6 data columns (real anchors + augmented copies).

Reads res/dam/dam_guide.csv and res/dam/columns/ (made by dam_anchors.py). No SchemaGAN run, only the plan and a
profile figure per line.

Rules (decisions of 2026-12-23, see report/METHODS_LOG.md):
  - Skipped line: no single front/back crossing, a crossing that is > 20 m from the CPT / borehole polyline of its
    parallel line, or a crossing outside the mosaic. They are listed in the plan csv (status, reason).
  - Window: outer toe - 15 m to inner toe + 60 m (the canal side before it is cropped), widened so that both anchors
    are at least 20 m from the window edge, clipped to the line.
  - Exactly 6 columns: the front anchor F (about the crest) and the back anchor B are real; one copy 10 m inside each
    window edge; two more copies, each placed in the middle of the currently largest gap between columns.
    Every copy takes the Ic of its nearest anchor (NAP elevations kept) and is masked above the local ground.
  - A CPT / borehole within 50 m of the line (same position counted once, inside the window, max. 2 nearest to the
    crest) is a real column and takes the place of one interior copy. Its Ic is not loaded here.

Outputs (res/dam/augment): plan.csv, maps/<dike>_<location>.png
Run: .venv\\Scripts\\python.exe src\\dam\\dam_augment.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from shapely.geometry import LineString, Point

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
from modules.visualization import create_ic_class_colormap  # noqa: E402

DAM_ROOT = REPO_ROOT / "data" / "DAM"
OUT_DIR = REPO_ROOT / "res" / "dam" / "augment"
PROJECTS = {"Oost": "DAM BPO2", "West": "DAM BPW2"}
NEAR_M = 50  # tests within this distance of the line
MAX_OFFSET_M = 20  # crossing to CPT / borehole polyline of the parallel line
OUTSIDE_M, INSIDE_M, MARGIN_M, END_COL_M = 15, 60, 20, 10  # window around the dike body; anchor margin; edge copies
N_COLUMNS = 6
MIN_SEP_M = 8  # minimum distance between a real test and any other real column
STRIP_M = 4  # drawn width of a column

cmap, vmin, vmax = create_ic_class_colormap()
(OUT_DIR / "maps").mkdir(parents=True, exist_ok=True)

guide = pd.read_csv(REPO_ROOT / "res" / "dam" / "dam_guide.csv", dtype={"location": str})
tests = pd.read_csv(REPO_ROOT / "data" / "raw" / "coordinates.csv")


def read_surfacelines(path):
    """Return {location id: (n x 3 array of x, y, z)} from a DAM surfacelines.csv."""
    lines = {}
    for text in path.read_text().splitlines()[1:]:
        values = [v for v in text.split(";") if v != ""]
        lines[values[0]] = np.array(values[1:], dtype=float).reshape(-1, 3)
    return lines


def skip_reason(row):
    """Why a line cannot be used (empty text = usable)."""
    reasons = []
    for side in ["front", "back"]:
        if row[f"{side}_n_cross"] != 1:
            reasons.append(f"{side}: {int(row[f'{side}_n_cross'])} crossings")
        elif not row[f"{side}_in_mosaic"]:
            reasons.append(f"{side}: outside the mosaic")
        elif row[f"{side}_cpt_polyline_offset_m"] > MAX_OFFSET_M:
            reasons.append(f"{side}: {row[f'{side}_cpt_polyline_offset_m']:.0f} m from the test polyline")
    return "; ".join(reasons)


# ---- Plan per line ----
plans, drawing = [], {}
for dike, folder in PROJECTS.items():
    surface = read_surfacelines(DAM_ROOT / folder / "csv" / "surfacelines.csv")
    chars = pd.read_csv(DAM_ROOT / folder / "csv" / "characteristicpoints.csv", sep=";", dtype={"LOCATIONID": str})
    chars = chars.set_index("LOCATIONID")
    for _, row in guide[guide["dike"] == dike].iterrows():
        loc = row["location"]
        coords = surface[loc]
        line = LineString(coords[:, :2])
        dist = np.array([line.project(Point(x, y)) for x, y in coords[:, :2]])  # distance of each surface point

        def along(name):
            """Distance along the line of a characteristic point."""
            return line.project(Point(chars.loc[loc, f"X_{name}"], chars.loc[loc, f"Y_{name}"]))

        out_toe, in_toe, crest = along("Teen dijk buitenwaarts"), along("Teen dijk binnenwaarts"), along("Kruin buitentalud")
        plan = {"dike": dike, "location": loc, "line_length_m": round(line.length, 1), "outer_toe_m": round(out_toe, 1),
                "crest_m": round(crest, 1), "inner_toe_m": round(in_toe, 1)}
        reason = skip_reason(row)
        plan["status"] = "skipped" if reason else "ok"
        plan["reason"] = reason
        if reason:
            plans.append(plan)
            continue

        f, b = row["front_dam_dist_m"], row["back_dam_dist_m"]

        # Window around the dike body, widened so that both anchors are at least MARGIN_M from the window edge
        start = max(0.0, min(out_toe - OUTSIDE_M, f - MARGIN_M))
        end = min(line.length, max(in_toe + INSIDE_M, b + MARGIN_M))

        # Real tests within 50 m: one per position, not on top of an anchor, beside the line itself and inside the window
        d = np.array([line.distance(Point(x, y)) for x, y in zip(tests["x"], tests["y"])])
        near = tests[d <= NEAR_M].copy()
        near["pos"] = [line.project(Point(x, y)) for x, y in zip(near["x"], near["y"])]
        near["xy"] = list(zip(near["x"].round(0), near["y"].round(0)))
        near = near.drop_duplicates("xy")
        near = near[(near["pos"] - f).abs().gt(MIN_SEP_M) & (near["pos"] - b).abs().gt(MIN_SEP_M)]
        near = near[near["pos"].between(start + END_COL_M + MIN_SEP_M, end - END_COL_M - MIN_SEP_M)]
        near = near.iloc[(near["pos"] - crest).abs().argsort()]
        kept = []  # tests nearest to the crest first; a test closer than MIN_SEP_M to a kept one is dropped
        for i, pos in near["pos"].items():
            if all(abs(pos - near.loc[k, "pos"]) > MIN_SEP_M for k in kept):
                kept.append(i)
        near = near.loc[kept[:N_COLUMNS - 4]]  # 4 = anchors + 2 edge copies

        # Columns: anchors, tests and the two edge copies, then copies in the middle of the largest gap until 6
        columns = [{"pos": round(f, 1), "kind": "real", "name": ""}, {"pos": round(b, 1), "kind": "real", "name": ""}]
        columns += [{"pos": round(t.pos, 1), "kind": "test", "name": t.name} for t in near.itertuples()]
        columns += [{"pos": round(start + END_COL_M, 1), "kind": "copy", "name": ""},
                    {"pos": round(end - END_COL_M, 1), "kind": "copy", "name": ""}]
        while len(columns) < N_COLUMNS:
            columns.sort(key=lambda c: c["pos"])
            gaps = [columns[i + 1]["pos"] - columns[i]["pos"] for i in range(len(columns) - 1)]
            i = int(np.argmax(gaps))
            columns.append({"pos": round(columns[i]["pos"] + gaps[i] / 2, 1), "kind": "copy", "name": ""})
        columns.sort(key=lambda c: c["pos"])
        plan.update({
            "front_m": round(f, 1), "back_m": round(b, 1), "gap_m": round(b - f, 1),
            "window_start_m": round(start, 1), "window_end_m": round(end, 1), "window_length_m": round(end - start, 1),
            "n_columns": len(columns), "n_real_tests": len(near),
            "columns": "; ".join(f"{c['pos']:.1f}:{c['kind']}" + (f":{c['name']}" if c["name"] else "") for c in columns),
        })
        plans.append(plan)
        drawing[(dike, loc)] = {"coords": coords, "dist": dist, "columns": columns, "plan": plan, "row": row}

table = pd.DataFrame(plans)
table.to_csv(OUT_DIR / "plan.csv", index=False)

# ---- Figures: whole line (top) and window (bottom) ----
for (dike, loc), item in drawing.items():
    coords, dist, columns, plan, row = item["coords"], item["dist"], item["columns"], item["plan"], item["row"]
    anchors = {"front": pd.read_csv(REPO_ROOT / row["front_column_csv"]), "back": pd.read_csv(REPO_ROOT / row["back_column_csv"])}
    anchor_pos = {"front": plan["front_m"], "back": plan["back_m"]}
    ground = lambda x: float(np.interp(x, dist, coords[:, 2]))  # DAM ground level at distance x
    z_low = min(a["elevation_m_nap"].min() for a in anchors.values())

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    for ax, zoom in zip(axes, [False, True]):
        ax.plot(dist, coords[:, 2], color="red", lw=2, label="DAM ground", zorder=5)
        ax.axvspan(0, plan["window_start_m"], color="grey", alpha=0.3, label="cropped (canal side)")
        ax.axvspan(plan["window_end_m"], plan["line_length_m"], color="grey", alpha=0.3)
        for name, x in [("outer toe", plan["outer_toe_m"]), ("crest", plan["crest_m"]), ("inner toe", plan["inner_toe_m"])]:
            ax.plot(x, ground(x), "kv", ms=7, zorder=6)
            ax.text(x, ground(x) + 0.6, name, ha="center", fontsize=8, zorder=6)
        for c in columns:
            x = c["pos"]
            if c["kind"] == "test":
                # Real test: its Ic is not loaded in this plan, so only a placeholder strip (ground down to the back anchor depth)
                bottom = anchors["back"]["elevation_m_nap"].min()
                ax.add_patch(Rectangle((x - STRIP_M / 2, bottom), STRIP_M, ground(x) - bottom, fc="none", ec="green", lw=1.5,
                                       hatch="xx", zorder=4, label="real CPT / borehole within 50 m (Ic not shown)"))
                ax.text(x, ground(x) + 1.8, "REAL " + c["name"][-9:], ha="center", fontsize=7, color="green",
                        rotation=90 if zoom is False else 0, va="bottom", zorder=6)
                continue
            source = c["kind"] == "real"
            side = None
            if source:
                side = "front" if abs(x - plan["front_m"]) < 0.01 else "back"
            else:  # a copy takes the column of the nearest anchor
                side = "front" if abs(x - plan["front_m"]) < abs(x - plan["back_m"]) else "back"
            z = anchors[side]["elevation_m_nap"].values
            ic = anchors[side]["ic"].values.copy()
            ic[z > ground(x)] = np.nan  # no soil above the local ground
            edges = np.concatenate([[z[0] + (z[0] - z[1]) / 2], (z[:-1] + z[1:]) / 2, [z[-1] + (z[-1] - z[-2]) / 2]])
            ax.pcolormesh([x - STRIP_M / 2, x + STRIP_M / 2], edges, ic[:, None], cmap=cmap, vmin=vmin, vmax=vmax,
                          alpha=1.0 if source else 0.55, zorder=3)
            ax.add_patch(Rectangle((x - STRIP_M / 2, z.min()), STRIP_M, ground(x) - z.min(), fill=False, zorder=4,
                                   ec="black", lw=1.5 if source else 1.0, ls="-" if source else ":"))
            ax.text(x, ground(x) + 1.8, (f"REAL {side}" if source else f"copy of {side}"), ha="center", fontsize=7,
                    rotation=90 if zoom is False else 0, va="bottom", zorder=6)
        if zoom:
            ax.set_xlim(plan["window_start_m"] - 5, plan["window_end_m"] + 5)
            ax.set_title("Window used for SchemaGAN (solid = real anchor columns, dotted = augmented copies)")
        else:
            ax.set_xlim(0, plan["line_length_m"])
            ax.set_title(f"{dike} {loc}: whole line, window {plan['window_start_m']:.0f}-{plan['window_end_m']:.0f} m, "
                         f"gap {plan['gap_m']:.0f} m, {plan['n_columns']} columns")
        ax.set_ylim(z_low - 1, coords[:, 2].max() + 5)
        ax.set_xlabel("Distance along the DAM line (m)")
        ax.set_ylabel("Elevation (m NAP)")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(dict(zip(labels, handles)).values(), dict(zip(labels, handles)).keys(), fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "maps" / f"{dike}_{loc.replace(',', '_')}.png", dpi=90)
    plt.close(fig)

# ---- Summary ----
ok = table[table["status"] == "ok"]
print("usable lines:", ok.groupby("dike").size().to_dict())
skipped = table[table["status"] == "skipped"]
print("skipped lines:", skipped.groupby("dike").size().to_dict())
print(skipped[["dike", "location", "reason"]].to_string(index=False))
print(ok[["gap_m", "window_length_m", "n_columns", "n_real_tests"]].describe().round(1).to_string())
print("written:", OUT_DIR / "plan.csv")
