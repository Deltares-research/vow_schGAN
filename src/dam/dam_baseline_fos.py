"""Collect the baseline factors of safety (FoS) of the DAM calculations (Bishop and Uplift-Van, all locations).

Reads the D-Stability output file (*.out.xml) of every location in
data/DAM/DAM BPO2/ARK_BPO2.Calc/Stability/{Bishop,UpliftVan} and the same for BPW2 (Oost / West dike).
Writes res/dam/baseline_fos.csv (one row per location and method) and res/dam/baseline_fos.png (FoS against km).

Run: .venv\\Scripts\\python.exe src\\dam_baseline_fos.py
"""

import re
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
DAM_ROOT = REPO_ROOT / "data" / "DAM"
OUT_DIR = REPO_ROOT / "res" / "dam"
PROJECTS = {"Oost": "DAM BPO2\\ARK_BPO2.Calc", "West": "DAM BPW2\\ARK_BPW2.Calc"}
METHODS = ["Bishop", "UpliftVan"]

rows = []
for dike, calc_dir in PROJECTS.items():
    for method in METHODS:
        for xml_file in sorted((DAM_ROOT / calc_dir / "Stability" / method).glob("*.out.xml")):
            # file name: Loc(62_6)_Sce(1)_Pro(<stix name>).out.xml
            name = xml_file.name
            location = re.match(r"Loc\((.+?)\)_Sce\((.+?)\)_Pro\((.+)\)\.out\.xml", name)
            # first StabilityOutput element only (the file also holds all slices, so do not load the whole tree)
            for _, element in ET.iterparse(xml_file, events=["start"]):
                if element.tag == "StabilityOutput":
                    stability = element.attrib
                    break
            rows.append({
                "dike": dike,
                "location": location.group(1).replace("_", "."),
                "scenario": location.group(2),
                "stix": location.group(3),
                "method": method,
                "model_option": stability["ModelOption"],
                "succeeded": stability["Succeeded"],
                "fos": float(stability["SafetyFactor"]),
            })

table = pd.DataFrame(rows)
table["km"] = table["location"].astype(float)
OUT_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT_DIR / "baseline_fos.csv", index=False)

# Overview printed to the console, to see at a glance what is in the data
print(table.groupby(["dike", "method"])["fos"].describe().round(3))
print("not succeeded:", (table["succeeded"] != "true").sum())
print("model options:", table.groupby(["method", "model_option"]).size().to_dict())
print("locations without both methods:", table.groupby(["dike", "location"])["method"].nunique().lt(2).sum())

# FoS against km, one panel per dike, Bishop and Uplift-Van next to each other
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharey=True)
for ax, dike in zip(axes, PROJECTS):
    for method, colour in zip(METHODS, ["tab:blue", "tab:orange"]):
        part = table[(table["dike"] == dike) & (table["method"] == method)].sort_values("km")
        ax.plot(part["km"], part["fos"], "o", ms=3, color=colour, label=method)
    ax.axhline(1.0, color="k", lw=0.5)
    ax.set_title(f"Baseline FoS, {dike}")
    ax.set_xlabel("km")
    ax.set_ylabel("FoS")
    ax.legend()
fig.tight_layout()
fig.savefig(OUT_DIR / "baseline_fos.png", dpi=150)
print("written:", OUT_DIR / "baseline_fos.csv", OUT_DIR / "baseline_fos.png")
