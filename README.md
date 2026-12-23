# VOW SchemaGAN

Tools from the VOW project (Deltares) to build subsurface schematisations of dike
cross-sections with [SchemaGAN](https://zenodo.org/records/13143431):

1. **Borehole → Ic.** BRO borehole descriptions (NEN 5104 soil names) are converted into
   synthetic CPT-like soil behaviour index (Ic) profiles, using digitised NEN 5104
   classification triangles.
2. **Cross-section → SchemaGAN.** CPTs and boreholes along a profile line are placed in a
   32 or 64 rows × 512 SchemaGAN input matrix (or a whole-line metre grid for TabPFN). SchemaGAN, or TabPFN as an alternative, fills the gaps.
   The result is masked at the ground surface and plotted in soil classes.

```
BRO borehole XML ──► synthetic Ic ─┐
                                   ├─► SchemaGAN input (32/64×512) ──► SchemaGAN / TabPFN ──► masked Ic + soil-class plots
CPT (.gef / BRO XML) ──► Ic ───────┘        (one per cross-section)
```

---

## 1. Installation

Requirements: **Windows, Python 3.10** (TensorFlow 2.15 / Keras 2, needed to load `schemaGAN.h5`) and git.

```powershell
git clone https://github.com/Deltares-research/vow_schGAN.git
cd vow_schGAN
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs GEOLib-Plus from a pinned commit on the
[`feature/vow-schgan-lengkeek`](https://github.com/Deltares/GEOLib-Plus/tree/feature/vow-schgan-lengkeek)
branch. That build adds the Lengkeek 2024 CPT interpretation and fixes that the PyPI release
(`d-geolib-plus` 0.4.1) lacks. Do not replace it with the PyPI version.

The soil layers and D-Stability step (`3_layers`) uses the `schemagan_layers` module of
[`d_series_parser`](https://github.com/DataFusionTools/d_series_parser/tree/feature/schemagan-clustering)
(branch `feature/schemagan-clustering`). It declares Python >= 3.12 but runs on 3.10, so install it
from the pinned commit without dependencies and without the Python check (this keeps pip from
changing the packages above). Steps 1 and 2 work without it.

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --ignore-requires-python "git+https://github.com/DataFusionTools/d_series_parser@d661077"
```

`requirements.txt` also installs TabPFN with torch 2.14.1, the last torch release for Python 3.10.
On Windows this is the CPU-only build: one TabPFN cross-section takes a few minutes (about 5 min on a
24-core machine, against about 30 s on a GPU). TabPFN uses an NVIDIA GPU automatically when torch can
see one, and the CPU otherwise. With an NVIDIA GPU, replace the CPU build with the CUDA build
(driver with CUDA 13 support; use `cu126` for older drivers):

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 --force-reinstall --no-deps
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"   # should print True
```

### SchemaGAN model

The trained model (`schemaGAN.h5`, 268 MB, MIT licence) is on Zenodo and is not stored in git.
Download it once; the script verifies the checksum:

```powershell
.\.venv\Scripts\python.exe src\download_schemagan_model.py
```

It is saved to `data\models\schemaGAN.h5`, the default location used by all scripts.

### TabPFN model

Only needed for `--run tabpfn`. TabPFN downloads its weights on first use and caches them in
`%USERPROFILE%\.cache\tabpfn`. Before that download, you accept the TabPFN licence once:

- In an interactive terminal, the first run opens a browser to log in (or register) at
  [Prior Labs](https://ux.priorlabs.ai) and accept the licence.
- Without a browser or terminal (e.g. a scheduled job): log in at https://ux.priorlabs.ai, accept the
  licence on the Licenses tab, copy your API key from the Account page, and set it before running:
  `$env:TABPFN_TOKEN = "<your-api-key>"`.

The data itself stays on your machine. After the download, TabPFN works offline.

---

## 2. Run the example

`example\` contains a complete small case: cross-section **cs_O62,7**, with one CPT, three
boreholes and the profile line. All data is public BRO data; see [example/README.md](example/README.md).

```powershell
.\.venv\Scripts\python.exe src\run_example.py
```

This takes about a minute. It runs:

| Step | Script | Output in `res\example\` |
|---|---|---|
| A | `run_borehole_to_ic_profile.py`: nearest borehole → synthetic Ic, compared with the CPT | `borehole_ic\BHR000000397320_CPT000000061801\` |
| 1 | `run_cross_section_plot.py`: tests along the line, SchemaGAN input | `cross_sections\cs_O62,7\1_input\*_input_aug_32px_512px.csv/png`, `*_input_noaug_32px_512px.csv/png`, … |
| 2 | `run_schemagan_generation.py`: SchemaGAN, ground-surface mask, class plot | `cross_sections\cs_O62,7\2_fill\schemagan_aug_64px_512px\*_output*.png/csv`, `*_classes_output.png` |

- Use `--skip-schemagan` to run without the model or TensorFlow.
- Without the model, step 2 is skipped with a message.
- `res\` is not tracked by git.

What to expect:

- Step 1 prints:
  - `occupied columns 6`;
  - `dropped (same column): BHR000000397320` (it shares a column with the CPT, and the CPT is preferred).
- Step 2 prints `Output Ic range: 1.568 - 3.956` and `mean |output - input| = 0.016`.

**About randomness:** the SchemaGAN generator keeps Dropout active during prediction, so every run
gives a slightly different realization. The example uses `--seed 42`, so its result is
reproducible. Without `--seed`, `run_schemagan_generation.py` gives a new realization each run.

---

## 3. Your own data

Follow the step-by-step guide in
[src/modules/cross_section/README.md](src/modules/cross_section/README.md).

Inputs go under `data\` (never written to by the scripts), outputs appear under `res\`
(both local only, not tracked by git):

```
data\                              INPUT
  cs_guide.csv                     one row per cross-section: id, name, profile file, tests
  profiles\<name>_profile.csv      profile line (dist, x, y, elev_NAP)
  raw\coordinates.csv              name, x, y of every CPT / borehole
  raw\cpts\                        CPT .gef or BRO .xml
  raw\boreholes\                   BRO borehole .xml (BHR...)
  models\schemaGAN.h5              downloaded model
res\benchmark\cross_sections\<name>\  OUTPUT
  1_input\  2_fill\<method>_<variant>\  3_layers\
```

Then run:

```powershell
.\.venv\Scripts\python.exe src\run_cross_section_plot.py --cs-id 1
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O62,7"
```

The example folder has exactly the input layout, so you can use it as a template
(`--data-root example --out-root res\example`).

### TabPFN instead of, or next to, SchemaGAN

`run_schemagan_generation.py --run` selects how the gaps are filled (`method` or `method:variant`). Give several runs to run
them one after the other on the same input:

```powershell
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O62,7" --run tabpfn
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O62,7" --run schemagan tabpfn:aug_64px_grid tabpfn --seed 42
```

Each run writes to its own folder (`2_fill\schemagan_aug_64px_512px\`, `2_fill\tabpfn_noaug_64px_grid\`, ...) with the same file names, prefixed
with the run. SchemaGAN works on 512-column inputs (`..._512px`, split into windows on long sections); TabPFN works on one
whole-line input on a metre grid (`..._grid`, no windows). How TabPFN fills the matrix:

- TabPFN is used as a regressor. The features are each cell's position in metres (distance along the line, m NAP), and the
  target is Ic.
- It is trained on the known cells (Ic ≠ 0) and predicts the empty cells (Ic = 0). The known cells
  keep their input value.
- All known cells are training data, including the augmented copies of tests and the top-fill rows.
- `--seed` is passed to TabPFN as `random_state`, so a run with the same seed is reproducible.

### Everything from one script: `src\run_all.py`

Edit the settings block at the top of `src\run_all.py` (sections, steps, methods, seed, D-Stability), then run
`.venv\Scripts\python.exe src\run_all.py`. It runs the input step, the SchemaGAN / TabPFN fill and the
soil layers + D-Stability model (`3_layers`, needs the `d_series_parser` package, see its repo) for every
chosen cross-section, and ends with a summary. A section that fails does not stop the others.

### Other entry points (all in `src\`, all with `--help`)

| Script | Purpose |
|---|---|
| `run_cross_section_plot.py` | cross-section plot and SchemaGAN input for the rows of a cross-section guide |
| `run_schemagan_generation.py` | SchemaGAN and/or TabPFN + mask + class figure for one cross-section output folder (`--run`, `--seed`, `--classes-plot-only`) |
| `run_borehole_to_ic_profile.py` | one borehole → synthetic Ic, compared with a CPT |
| `run_ensemble_borehole_to_ic_profile.py` | N-realization ensemble for a borehole/CPT pair |
| `run_batch_boreholes_to_ic.py` | every borehole XML in a folder → Ic profiles |
| `extract_bro_xml_coords.py` | coordinates of BRO XMLs → CSV |
| `find_cpt_borehole_pairs.py` | nearby CPT–borehole pairs from coordinate CSVs |
| `run_pair_evaluation.py` | synthetic Ic vs measured CPT for a list of pairs |
| `download_schemagan_model.py` | download and verify `schemaGAN.h5` |
| `run_example.py` | the bundled example |

---

## 4. Documentation

- [src/modules/cross_section/README.md](src/modules/cross_section/README.md): cross-section → SchemaGAN / TabPFN.
  Covers the guide format, outputs, fixed design decisions (frame, augmentation, top fill,
  mask, soil classes, TabPFN features) and troubleshooting.
- [src/modules/NEN_graph/README.md](src/modules/NEN_graph/README.md): NEN 5104 triangles,
  composition → Ic mapping, borehole → Ic workflow, and verification scripts
  (`verify_geometry.py`, `verify_peat_geometry.py`, `verify_peat_ic.py`).
- [handover_nen_to_ic/HANDOVER.md](handover_nen_to_ic/HANDOVER.md): background and method
  of the NEN → Ic translation.

---

## 5. Repository layout

```
requirements.txt                pinned environment (Python 3.10)
example\                        bundled example inputs (public BRO data)
src\
  run_*.py, *.py                entry points (see table above)
  modules\
    cross_section\              cross-section frame, augmentation, matrix, mask
    borehole_ic\                BRO XML reading, NEN composition sampling, Ic profiles
    NEN_graph\                  NEN 5104 triangle geometry, Ic mapping, plots
    visualization.py            Ic soil-class colours (IC_SOIL_CLASSES)
  tools\                        borehole / CPT helper scripts (borehole -> Ic, pairs, BRO coordinates)
  dam\                          DAM comparison scripts (baseline FoS, coverage)
  legacy_2025\                  2025 CPT pipeline (own config.py, core\, modules\)
  archive\                      old standalone scripts (hard-coded paths, not maintained)
handover_nen_to_ic\             handover notes of the NEN → Ic work
```

### 2025 pipeline (`src\legacy_2025`)

`main_processing.py` with `config.py` is the 2025 CPT pipeline:
- sections of N CPTs at 64 px;
- mosaic with vertical and horizontal overlap;
- boundary enhancement;
- uncertainty and leave-out validation.

The 2025-method SchemaGAN mosaic of a line in `data\cs_guide.csv`, drawn with the six current soil classes,
is made with:

```
.venv\Scripts\python.exe src\legacy_2025\run_2025_mosaic.py Of_paral Wf_paral Ob_paral Wb_paral
```

Output: `res\benchmark\cross_sections\cs_x\2_fill\schemagan_2025ver\cs_x_mosaic_2025ver.png/.csv`.
The other legacy entry points (`main_processing.py`, `structural_uncertainty.py`) still use the author's
machine paths in `config.py`. Run the legacy code in its own process, because its `modules` package has the
same name as `src\modules`.

---

## Contact

Fabian Campos Montero, Deltares (fabian.campos@deltares.nl). Project: VOW.
