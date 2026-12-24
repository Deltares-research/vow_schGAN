"""Compare the FoS of soil_simplification_1, 2 and 3 with the DAM baseline FoS.

Inputs: res/dam/stix_calc/soil_simplification_N/fos.csv (N = 1, 2, 3), written by dam_stix.py --all --calculate.
Outputs (res/dam/stix_calc): compare_variants.csv (one row per line), compare_summary.csv (per variant and method),
compare_variants.png (variant FoS against baseline FoS).
Run: .venv\\Scripts\\python.exe src\\dam\\dam_compare_variants.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / "res" / "dam" / "stix_calc"
methods = ["Bishop", "UpliftVan"]

# One table with the FoS of every variant next to the baseline
table = None
for v in [1, 2, 3]:
    df = pd.read_csv(root / f"soil_simplification_{v}" / "fos.csv", dtype={"location": str})
    keep = ["dike", "location", "n_layers"] + [f"fos_{m}" for m in methods if f"fos_{m}" in df]
    part = df[keep].rename(columns={f"fos_{m}": f"v{v}_{m}" for m in methods} | {"n_layers": f"v{v}_n_layers"})
    if table is None:
        table = df[["dike", "location"] + [f"baseline_{m}" for m in methods]].merge(
            part, on=["dike", "location"], how="left")
    else:
        table = table.merge(part, on=["dike", "location"], how="left")
table.to_csv(root / "compare_variants.csv", index=False)

# Summary per variant and method (all lines, then per dike): difference with the baseline
rows = []
for group, sub in [("all", table)] + list(table.groupby("dike")):
    for m in methods:
        for v in [1, 2, 3]:
            ok = sub[[f"baseline_{m}", f"v{v}_{m}"]].dropna()
            if len(ok) == 0:
                continue
            diff = ok[f"v{v}_{m}"] - ok[f"baseline_{m}"]
            rows.append({"group": group, "method": m, "variant": v, "n_lines": len(ok),
                         "mean_diff": diff.mean(), "mean_abs_diff": diff.abs().mean(),
                         "median_ratio": (ok[f"v{v}_{m}"] / ok[f"baseline_{m}"]).median(),
                         "correlation": ok[f"v{v}_{m}"].corr(ok[f"baseline_{m}"]),
                         "n_unsafe_flip": int(((ok[f"baseline_{m}"] >= 1.0) != (ok[f"v{v}_{m}"] >= 1.0)).sum())})
summary = pd.DataFrame(rows).round(3)
summary.to_csv(root / "compare_summary.csv", index=False)
print(summary.to_string(index=False))

# Scatter (dots): one figure per variant, variant FoS against baseline FoS, one panel per method, Oost and West coloured
for v in [1, 2, 3]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, m in zip(axes, methods):
        for dike, color in zip(["Oost", "West"], ["tab:blue", "tab:orange"]):
            sub = table[table["dike"] == dike]
            ax.scatter(sub[f"baseline_{m}"], sub[f"v{v}_{m}"], c=color, s=25, label=dike)
        top = np.nanmax(table[[f"baseline_{m}", f"v{v}_{m}"]].values) * 1.05
        ax.plot([0, top], [0, top], "k--", lw=0.8)
        ax.set_xlabel(f"Baseline FoS ({m})")
        ax.set_ylabel(f"soil_simplification_{v} FoS ({m})")
        ax.set_title(f"soil_simplification_{v}, {m}")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(root / f"compare_soil_simplification_{v}.png", dpi=120)
    plt.close(fig)
