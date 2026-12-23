# Copilot Instructions for VOW_SCHGAN

## Project purpose
Build subsurface schematisations of dike cross-sections with SchemaGAN (VOW project, Deltares):
1. **Borehole → Ic**: BRO borehole XMLs (NEN 5104 soil names) are converted into synthetic Ic profiles via
   digitised NEN 5104 triangles (`src/modules/NEN_graph/`, `src/modules/borehole_ic/`).
2. **Cross-section → SchemaGAN**: CPTs and boreholes along a profile line go into a 32 × 512 input matrix.
   SchemaGAN fills it, and the result is masked at the ground surface (`src/modules/cross_section/`).

## Entry points (in `src/`, all argparse with `--help`)
- `run_example.py`: bundled example (`example/`, cross-section cs_O62,7) → `res/example/`
- `run_cross_section_plot.py`: step 1; cross-section plot and SchemaGAN input, written next to the profile CSV
- `run_schemagan_generation.py`: step 2; SchemaGAN, mask and class figures (`--seed` for reproducibility)
- `tools/`: `run_borehole_to_ic_profile.py`, `run_ensemble_borehole_to_ic_profile.py`, `run_batch_boreholes_to_ic.py`,
  `run_pair_evaluation.py`, `extract_bro_xml_coords.py`, `find_cpt_borehole_pairs.py`
- `dam/`: `dam_baseline_fos.py`, `dam_coverage.py` (DAM comparison)
- `legacy_2025/run_2025_mosaic.py`: 2025-method SchemaGAN mosaic for a `cs_guide.csv` line
- `download_schemagan_model.py`: downloads `data/models/schemaGAN.h5` from Zenodo

## Key conventions
- Python 3.10 only (TensorFlow 2.15 / Keras 2). Install with `pip install -r requirements.txt`.
- GEOLib-Plus comes from a pinned commit of `Deltares/GEOLib-Plus` branch `feature/vow-schgan-lengkeek`
  (Lengkeek 2024 interpretation). Do not switch to PyPI `d-geolib-plus`.
- `data/`, `res/` and `models/` are local and gitignored. `example/` is tracked and mirrors the `data/` layout.
- SchemaGAN matrices: 32 rows × 512 columns, Ic values, 0 = no data. Ic is normalised 0–4.3 → −1…1 for the model.
- Fixed design decisions for cross-sections are listed in `src/modules/cross_section/README.md` §5.
- No pytest suite. Validation scripts print `[PASS]/[FAIL]`: `src/modules/NEN_graph/verify_*.py`.
- `src/legacy_2025/` is the 2025 CPT pipeline (own `config.py`, `core/`, `modules/`); run it in its own process
  (its `modules` package name clashes with `src/modules`). `src/archive/` holds old scripts with machine-specific paths.

## Docs
`README.md`, `src/modules/cross_section/README.md`, `src/modules/NEN_graph/README.md`, `handover_nen_to_ic/HANDOVER.md`.
