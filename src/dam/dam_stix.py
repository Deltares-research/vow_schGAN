"""soil_simplification_1: SchemaGAN fill of a DAM line -> soil layers -> DAM soils -> D-Stability model -> FoS.

For every line given (Dike:location, or --all):
  1. Build a SchemaGAN section from res/dam/fill/<line>/fill_masked.csv and the DAM ground line, and cut it into
     layer polygons with d_series_parser.schemagan_layers (class per polygon, 1 = sand ... 6 = peat).
  2. Map each polygon to a soil that exists in the baseline stix of that line (rules in CHAINS; a class with no
     matching soil in the section takes the next soil of its chain and is flagged). 100 % SchemaGAN polygons:
     the DAM dike body (klei, dijksmateriaal) is not copied.
  3. Copy the baseline stix (soils, phreatic line, calculation settings) and replace the layers, soil layers and
     loads with the new polygons. X is the DAM model coordinate (distance along the line minus the outer crest).
     States are emptied (all DAM soils are Mohr-Coulomb), the Spencer calculation is dropped, results are removed.
  4. With --calculate: run the D-Stability Console and write the Bishop and Uplift-Van FoS next to the baseline.

Outputs (res/dam/stix/soil_simplification_1): <dike>_<loc>.stix, <dike>_<loc>_polygons.csv, fos.csv
Run: .venv\\Scripts\\python.exe src\\dam\\dam_stix.py Oost:64.4 --calculate
"""

import argparse
import glob
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from d_series_parser.schemagan_layers import Section, ic_to_layers

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECTS = {"Oost": "BPO2", "West": "BPW2"}
SHALLOW_Z = -2.0  # m NAP: polygons whose centroid is above this are "shallow" (dike body, top layers)

# Soil chains per class (1 sand, 2 sand mix, 3 silt mix, 4 clay, 5 organic clay, 6 peat), base names of the DAM soils.
# The first soil present in the section is used; a later one is a fallback and is flagged.
SAND_DEEP = ["zand, pleistoceen"]
CHAINS = {
    1: (["zand", "zand, grof", "zand, pleistoceen"], SAND_DEEP),
    2: (["klei zandig", "zand", "klei, siltig/zandig", "zand, pleistoceen"], SAND_DEEP),
    3: (["klei, siltig/zandig", "klei zandig", "klei", "klei, siltig/humeus"],) * 2,
    4: (["klei", "klei, siltig/humeus", "klei, siltig/zandig"],) * 2,
    5: (["klei humeus", "klei, siltig/humeus", "klei"],) * 2,
    6: (["veen, kleiig", "veen", "veen, mineraalarm", "klei humeus"],) * 2,
}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("lines", nargs="*", help="lines as Dike:location, e.g. Oost:64.4")
parser.add_argument("--all", action="store_true", help="all lines that have a fill")
parser.add_argument("--calculate", action="store_true", help="run the D-Stability Console (Bishop and Uplift-Van)")
parser.add_argument("--variant", type=int, default=1, choices=[1, 2, 3],
                    help="1: 100 %% SchemaGAN; 2: DAM dike body copied; 3: as 2 with merged classes")
args = parser.parse_args()
VARIANT = f"soil_simplification_{args.variant}"
OUT = REPO_ROOT / "res" / "dam" / "stix_calc" / VARIANT
MERGE = {2: 1, 3: 4} if args.variant == 3 else {}  # variant 3: sand mixtures -> sand, silt mixtures -> clay


def base_name(name):
    """Base material of a DAM soil name: no line prefix (62.30_), no _1 suffix, no (c=phi=0), lower case."""
    name = re.sub(r"^\d+\.\d+_", "", name)
    name = re.sub(r"_\d+$", "", name)
    name = re.sub(r" ?\(c=phi=0\)", "", name)
    return name.strip().lower().replace(". ", ", ").replace(" / ", "/")


def read_surfaceline(dike, loc):
    """DAM ground line: (distance along the line, z) from surfacelines.csv."""
    path = REPO_ROOT / "data" / "DAM" / f"DAM {PROJECTS[dike]}" / "csv" / "surfacelines.csv"
    for text in path.read_text().splitlines()[1:]:
        values = [v for v in text.split(";") if v != ""]
        if values[0] == loc:
            xyz = np.array(values[1:], dtype=float).reshape(-1, 3)
            return np.r_[0, np.cumsum(np.hypot(*np.diff(xyz[:, :2], axis=0).T))], xyz[:, 2]


def section_soils(soils, soil_layers, layers):
    """Soils used in the baseline model: base name -> soil dict (largest-area variant, c = phi = 0 variants skipped)."""
    area = {}
    for layer in layers:
        soil_id = next(s["SoilId"] for s in soil_layers if s["LayerId"] == layer["Id"])
        area[soil_id] = area.get(soil_id, 0) + Polygon([(q["X"], q["Z"]) for q in layer["Points"]]).area
    chosen = {}
    for soil_id, a in sorted(area.items(), key=lambda kv: -kv[1]):
        soil = soils[soil_id]
        mc = soil["MohrCoulombClassicShearStrengthModel"] or soil["MohrCoulombAdvancedShearStrengthModel"]
        if mc["Cohesion"] == 0 and mc["FrictionAngle"] == 0:
            continue
        chosen.setdefault(base_name(soil["Name"]), soil)
    return chosen


def pick_soil(cls, z, available):
    """Soil for a polygon of class cls at centroid elevation z: first chain soil in the section, plus fallback flag."""
    chain = CHAINS[cls][0 if z > SHALLOW_Z else 1]
    for k, name in enumerate(chain):
        if name in available:
            return available[name], k > 0
    return available["zand, pleistoceen"], True


def calc_input_stix(dike, loc, method):
    """The stix DAM calculated for this line and method (ARK_*.Calc/Stability/<method>/Loc(..)_input.stix).

    Its surface is the detailed surfaceline and X is the distance along the line (no offset), unlike the generic
    template stix in *.geometries2D.0, which is a simplified profile with its own X origin."""
    folder = REPO_ROOT / "data" / "DAM" / f"DAM {PROJECTS[dike]}" / f"ARK_{PROJECTS[dike]}.Calc" / "Stability" / method
    return glob.glob(str(folder / f"Loc({loc.replace('.', '_')})_*_input.stix"))[0]


def plot_models(path, title, panels, soils, x_min, x_max):
    """Figure with one panel per model (baseline and new): layers coloured by soil, same axes."""
    names = sorted({base_name(soils[l["SoilId"]]["Name"]) for _, _, links in panels for l in links})
    colors = {n: plt.cm.tab20(i % 20) for i, n in enumerate(names)}
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 4 * len(panels)), sharex=True, sharey=True)
    for ax, (label, layers, links) in zip(axes, panels):
        soil_of = {l["LayerId"]: base_name(soils[l["SoilId"]]["Name"]) for l in links}
        for layer in layers:
            xy = np.array([[q["X"], q["Z"]] for q in layer["Points"]])
            ax.fill(xy[:, 0], xy[:, 1], color=colors[soil_of[layer["Id"]]], ec="k", lw=0.4)
        ax.set_title(f"{title}: {label}")
        ax.set_ylabel("Elevation (m NAP)")
    axes[0].set_xlim(x_min, x_max)
    axes[0].set_ylim(-15, 9)
    axes[-1].set_xlabel("X in the DAM model (m)")
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=colors[n]) for n in names], labels=names,
                   loc="lower left", fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build(dike, loc):
    """Build the stix of one line; returns (path, polygon table)."""
    fill_dir = REPO_ROOT / "res" / "dam" / "fill" / f"{dike}_{loc}"
    axes = json.loads((fill_dir / "axes.json").read_text())
    ic = pd.read_csv(fill_dir / "fill_masked.csv", header=None).values
    dist, z = read_surfaceline(dike, loc)

    # Frame so that pixel centres sit exactly on the fill columns (x) and rows (z), see dam_fill.py
    cw = (axes["x_end_m"] - axes["x_start_m"]) / (axes["n_cols"] - 1)
    rh = (axes["y_top_m"] - axes["y_bottom_m"]) / (axes["n_rows"] - 1)
    frame = {"n_rows": axes["n_rows"], "n_cols": axes["n_cols"], "col_width_m": cw, "row_height_m": rh,
             "top_m_nap": axes["y_top_m"] + rh / 2, "left_m": axes["x_start_m"] - cw / 2}
    layers = ic_to_layers(Section(f"{dike}_{loc}", ic, frame, dist, z))

    # Baseline stix of this line
    # (geometry, soils and water are the same in the Bishop and Uplift-Van inputs; the calculation settings differ)
    with zipfile.ZipFile(calc_input_stix(dike, loc, "Bishop")) as zin:
        files = {n: zin.read(n) for n in zin.namelist()}
    soils = {s["Id"]: s for s in json.loads(files["soils.json"])["Soils"]}
    soil_layers = json.loads(files["soillayers/soillayers.json"])
    geometry = json.loads(files["geometries/geometry.json"])
    available = section_soils(soils, soil_layers["SoilLayers"], geometry["Layers"])
    offset = 0  # the DAM calculation stix uses the distance along the line as X

    x_lo, x_hi = axes["x_start_m"] - cw / 2 - offset, axes["x_end_m"] + cw / 2 - offset
    model_box = shapely.box(x_lo, -100, x_hi, 100)

    # Variants 2 and 3: the DAM dike body (klei, dijksmateriaal and the sand inside it) is copied from the baseline
    body = []
    if args.variant > 1:
        dam_polys = [(Polygon([(q["X"], q["Z"]) for q in l["Points"]]), l["Id"]) for l in geometry["Layers"]]
        link_of = {s["LayerId"]: s["SoilId"] for s in soil_layers["SoilLayers"]}
        dike_polys = [p for p, i in dam_polys if base_name(soils[link_of[i]]["Name"]) == "klei, dijksmateriaal"]
        hull = unary_union(dike_polys).convex_hull
        for p, i in dam_polys:
            name = base_name(soils[link_of[i]]["Name"])
            in_body = name == "klei, dijksmateriaal" or (name.startswith("zand") and p.intersection(hull).area > 0.8 * p.area)
            if in_body:
                clipped = p.intersection(model_box)
                for piece in getattr(clipped, "geoms", [clipped]):
                    if piece.geom_type == "Polygon" and piece.area > 0.01:
                        body.append((piece, link_of[i]))
    body_union = unary_union([p for p, _ in body]) if body else None

    # New layers: one per hole-free face (variant 1). Variants 2 and 3: all face and dike-body boundaries are noded
    # together and polygonized, so neighbouring layers share vertices (D-Stability rejects T-junctions)
    pieces = []  # (ring in stix X, label, class, polygon in stix X, soil id of a copied DAM piece or None)
    moved_faces = [(shapely.affinity.translate(f["poly"], xoff=-offset), f) for f in layers.faces]
    if body_union is None:
        for (moved, face), ring in zip(moved_faces, layers.rings):
            pieces.append(([(x - offset, zz) for x, zz in ring], face["label"], face["cls"], moved, None))
    else:
        lines = [m.exterior for m, _ in moved_faces] + [p.exterior for p, _ in body]
        # Snap to a 1 mm grid before noding: near-coincident vertices (surface line vs mask staircase) otherwise
        # become spikes and zero-area slivers that D-Stability rejects
        snapped = shapely.union_all(lines, grid_size=0.001)
        for poly in shapely.polygonize(list(shapely.get_parts(snapped))).geoms:
            point = poly.representative_point()
            body_hit = [sid for p, sid in body if p.buffer(1e-6).contains(point)]
            face_hit = [f for m, f in moved_faces if m.buffer(1e-6).contains(point)]
            if not body_hit and not face_hit:
                continue
            # Rings that pinch at a vertex are invalid in D-Stability: split them into simple parts, drop zero-area ones
            for part in getattr(shapely.make_valid(Polygon(poly.exterior)), "geoms", [shapely.make_valid(Polygon(poly.exterior))]):
                if part.geom_type != "Polygon" or part.area < 1e-4:
                    continue
                ring = list(shapely.geometry.polygon.orient(Polygon(part.exterior), -1).exterior.coords)[:-1]
                if body_hit:
                    pieces.append((ring, "DAM", 0, part, body_hit[0]))
                else:
                    pieces.append((ring, face_hit[0]["label"], face_hit[0]["cls"], part, None))
    new_layers, new_links, rows = [], [], []
    for k, (ring, label, cls, poly, dam_soil_id) in enumerate(pieces):
        layer_id = str(1001 + k)
        if dam_soil_id:
            soil, fallback = soils[dam_soil_id], False
        else:
            soil, fallback = pick_soil(MERGE.get(cls, cls), poly.centroid.y, available)
        new_layers.append({"Id": layer_id, "Label": f"L{label}", "Notes": "",
                           "Points": [{"X": round(x, 4), "Z": round(zz, 4)} for x, zz in ring]})
        new_links.append({"LayerId": layer_id, "SoilId": soil["Id"]})
        rows.append({"layer": layer_id, "label": label, "class": cls, "soil": soil["Name"],
                     "fallback": fallback, "area_m2": round(poly.area, 1), "centroid_z": round(poly.centroid.y, 2)})
    old_layers, old_links = geometry["Layers"], soil_layers["SoilLayers"]

    # One stix per method: the DAM calculation input of that method with the new layers, the water lines clipped to
    # the model width and the DAM calculation settings (search areas, X is the same as in the DAM model) unchanged
    paths = {}
    for method in ["Bishop", "UpliftVan"]:
        with zipfile.ZipFile(calc_input_stix(dike, loc, method)) as zin:
            mfiles = {n: zin.read(n) for n in zin.namelist()}
        mgeometry = json.loads(mfiles["geometries/geometry.json"])
        msoil_layers = json.loads(mfiles["soillayers/soillayers.json"])
        mgeometry["Layers"] = new_layers
        msoil_layers["SoilLayers"] = new_links
        waternet = json.loads(mfiles["waternets/waternets.json"])
        for line in waternet["HeadLines"] + waternet["ReferenceLines"]:
            pts = np.array([[q["X"], q["Z"]] for q in line["Points"]])
            inside = pts[(pts[:, 0] > x_lo) & (pts[:, 0] < x_hi)]
            pts = np.r_[[[x_lo, np.interp(x_lo, *pts.T)]], inside, [[x_hi, np.interp(x_hi, *pts.T)]]]
            line["Points"] = [{"X": round(x, 3), "Z": round(zz, 3)} for x, zz in pts]
        mfiles["geometries/geometry.json"] = json.dumps(mgeometry).encode()
        mfiles["soillayers/soillayers.json"] = json.dumps(msoil_layers).encode()
        mfiles["waternets/waternets.json"] = json.dumps(waternet).encode()
        # GEOLib cannot read Mohr-Coulomb Advanced; Classic gives the same limit-equilibrium result (dilatancy is unused)
        msoils = json.loads(mfiles["soils.json"])
        for soil in msoils["Soils"]:
            adv = soil["MohrCoulombAdvancedShearStrengthModel"]
            if adv is not None:
                param = {"IsProbabilistic": False, "Mean": 1.0, "StandardDeviation": 0.0}
                soil["MohrCoulombClassicShearStrengthModel"] = {
                    "Cohesion": adv["Cohesion"], "CohesionStochasticParameter": param,
                    "FrictionAngle": adv["FrictionAngle"], "FrictionAngleStochasticParameter": param,
                    "CohesionAndFrictionAngleCorrelated": False}
            fill_stochastic(soil)  # GEOLib wants an object wherever the DAM file has null
            for key in ["ShearStrengthModelTypeAbovePhreaticLevel", "ShearStrengthModelTypeBelowPhreaticLevel"]:
                if soil[key] == "MohrCoulombAdvanced":
                    soil[key] = "MohrCoulombClassic"
        mfiles["soils.json"] = json.dumps(msoils).encode()
        # GEOLib requires these (empty) files, which the DAM calculation input does not have; ids 901+ do not clash
        # with the ids in that input
        template = glob.glob(str(REPO_ROOT / "data" / "DAM" / f"DAM {PROJECTS[dike]}" /
                                 f"ARK_{PROJECTS[dike]}.geometries2D.0" / f"{loc}_*.stix"))[0]
        with zipfile.ZipFile(template) as zt:
            creator = json.loads(zt.read("waternetcreatorsettings/waternetcreatorsettings.json"))
        creator["Id"] = "905"  # generic settings (unused with WaterLines), only needed for the GEOLib link check
        for name, content in {
                "soilcorrelations.json": '{"SoilCorrelations":[],"ContentVersion":"2"}',
                "soilvisualizations.json": '{"SoilVisualizations":[],"ContentVersion":"2"}',
                "nailpropertiesforsoils.json": '{"NailPropertiesForSoils":[],"ContentVersion":"2"}',
                "decorations/decorations.json": '{"Id":"901","Excavations":[],"Elevations":[],"ContentVersion":"2"}',
                "reinforcements/reinforcements.json":
                    '{"Id":"902","ForbiddenLines":[],"Geotextiles":[],"Nails":[],"ContentVersion":"2"}',
                "states/states.json": '{"Id":"903","StatePoints":[],"StateLines":[],"ContentVersion":"2"}',
                "statecorrelations/statecorrelations.json":
                    '{"Id":"904","StateCorrelations":[],"ContentVersion":"2"}',
                "waternetcreatorsettings/waternetcreatorsettings.json": json.dumps(creator)}.items():
            mfiles.setdefault(name, content.encode())
        # The DAM stage leaves these ids null, GEOLib needs them linked to the (empty) files above
        scenario = json.loads(mfiles["scenarios/scenario.json"])
        scenario["Stages"][0].update(DecorationsId="901", ReinforcementsId="902", StateId="903",
                                     StateCorrelationsId="904", WaternetCreatorSettingsId="905")
        mfiles["scenarios/scenario.json"] = json.dumps(scenario).encode()
        paths[method] = OUT / f"{dike}_{loc}_{method}.stix"
        with zipfile.ZipFile(paths[method], "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in mfiles.items():
                if name != "checksum":
                    zout.writestr(name, data)
    table = pd.DataFrame(rows)
    plot_models(OUT / f"{dike}_{loc}_models.png", f"{dike} {loc}", [
        ("DAM baseline", old_layers, old_links), (f"{VARIANT}", new_layers, new_links)], soils, x_lo, x_hi)
    table.to_csv(OUT / f"{dike}_{loc}_polygons.csv", index=False)
    return paths, table


def fill_stochastic(node):
    """Replace every null *StochasticParameter in a nested dict/list by a non-probabilistic parameter (in place)."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else []
    for key, value in list(items):
        if isinstance(key, str) and key.endswith("StochasticParameter") and value is None:
            node[key] = {"IsProbabilistic": False, "Mean": 1.0, "StandardDeviation": 0.0}
        else:
            fill_stochastic(value)


def calculate(path):
    """Run the D-Stability Console on the stix with GEOLib; returns {calculation label: FoS}."""
    from geolib.models import DStabilityModel
    model = DStabilityModel()
    model.parse(path)
    model.set_meta_property("dstability_console_path", Path(
        r"C:\Program Files\Deltares\D-GEO Suite\D-Stability 2025.01\bin\D-Stability Console.exe"))
    model.filename = path.with_name(path.stem + "_calculated.stix")
    model.filename.unlink(missing_ok=True)  # GEOLib only serializes when the file does not exist
    model.execute(timeout_in_seconds=900)
    fos = {}
    for k, calc in enumerate(model.datastructure.scenarios[0].Calculations):
        fos[calc.Label] = model.get_result(0, k).FactorOfSafety
    return fos


OUT.mkdir(parents=True, exist_ok=True)
fill_root = REPO_ROOT / "res" / "dam" / "fill"
if args.all:
    wanted = [tuple(p.name.split("_", 1)) for p in sorted(fill_root.iterdir())]
else:
    wanted = [tuple(a.split(":")) for a in args.lines]
baseline_fos = pd.read_csv(REPO_ROOT / "res" / "dam" / "baseline_fos.csv", dtype={"location": str})

results = []
for dike, loc in wanted:
    row = {"dike": dike, "location": loc}
    for method in ["Bishop", "UpliftVan"]:
        b = baseline_fos[(baseline_fos["dike"] == dike) & (baseline_fos["location"] == loc) &
                         (baseline_fos["method"] == method)]
        row[f"baseline_{method}"] = float(b["fos"].iloc[0]) if len(b) else np.nan
    try:
        paths, table = build(dike, loc)
        row.update(n_layers=len(table), n_fallback=int(table["fallback"].sum()))
        print(f"{dike} {loc}: {len(table)} layers, {row['n_fallback']} with a fallback soil")
        if args.calculate:
            for method, path in paths.items():
                row[f"fos_{method}"] = list(calculate(path).values())[0]  # one calculation per DAM input stix
            print("  FoS:", row.get("fos_Bishop"), row.get("fos_UpliftVan"), " baseline:",
                  row["baseline_Bishop"], row["baseline_UpliftVan"])
    except Exception as exc:  # one failing line must not stop a long run; the error is kept in fos.csv
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        print(f"{dike} {loc}: ERROR {row['error']}")
    results.append(row)
    pd.DataFrame(results).to_csv(OUT / "fos.csv", index=False)  # saved after every line
