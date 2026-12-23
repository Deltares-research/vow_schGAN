# Cross-sections → SchemaGAN: step-by-step guide

How to turn a cross-section (a profile line + nearby CPTs and boreholes) into a
SchemaGAN input matrix, fill it with SchemaGAN (or TabPFN), and mask the result at the ground surface.
This reproduces exactly what was done for `cs_O62,7`. All design decisions are
fixed in the code, so every cross-section is processed the same way.

All commands are run in PowerShell from the repository root (the cloned `vow_schGAN` folder).
For a worked example with real data see `example\` and `src\run_example.py`.

---

## 1. Folder layout (one-time)

Inputs live under `data\` (local, **never written to** by the scripts, not tracked by git).
All outputs go to `res\` (regenerable, safe to delete). The bundled `example\` has the same
layout as `data\` and writes to `res\example\`.

```
vow_schGAN\
  data\                               INPUT (read-only for the scripts)
    cs_guide.csv                      master list of cross-sections (one row each)
    profiles\                         one profile line per cross-section: <name>_profile.csv
    raw\
      coordinates.csv                 name, x, y of all tests (any other CSV with those columns in raw\ is also read)
      cpts\                           CPT files (.gef or BRO .xml), subfolders allowed
      boreholes\                      borehole BRO .xml files (BHR...)
    models\
      schemaGAN.h5                    the trained SchemaGAN model (src\download_schemagan_model.py)
    reference\                        files kept for comparison (e.g. old D-Stability models)
    _archive\                         superseded input, safe to delete
  res\                                OUTPUT
    cross_sections\<stem>\
      1_input\                        step 1: plots, tests, Ic profiles, SchemaGAN input, frame json, profile copy
      2_fill\<method>_<variant>\      step 2, one folder per run (schemagan_aug_64px_512px, tabpfn_noaug_64px_grid, ...): raw and masked output, figures
      3_layers\                       soil-layer polygons / D-Stability model (d_series_parser, optional)
    borehole_ic\, NEN_graph\          other scripts
```

To override the roots: `--data-root` / `--out-root` of `run_cross_section_plot.py`.

---

## 2. Add a new cross-section

### 2a. Profile CSV

Put the profile in `data\profiles\`, e.g. `data\profiles\cs_O63,5_profile.csv`.

```
dist,x,y,elev_NAP
0,153579.7,440358.0175,3.026
0.589,153580.0104,440358.5183,3.019
...
```

- `x`, `y`: RD coordinates (required). The first point is **A**, the last point is **B**;
  tests are projected onto the straight line A–B. A warning is printed if the
  profile deviates more than 1 m from that straight line.
- `elev_NAP`: ground level in m NAP (required for the ground line and the mask).
  Empty values are allowed: gaps are filled by straight-line interpolation.
- `dist`: distance along the line (optional; computed from x/y if missing).
- The file name must be unique within `data\profiles\` (it is found by name).
- Column names are not case-sensitive; `,` or `;` as separator both work.

### 2b. Row in `cs_guide.csv`

```
cs_id,cs_name,cs_profile,cpts_in_cs,augment_left_m,augment_right_m
1,"62,7","cs_O62,7_profile.csv","BHR000000397320, CPT000000061801_IMBRO_A, BHR000000397307, BHR000000397319",5,10;50
2,"63,5","cs_O63,5_profile.csv","CPT..., BHR..., ...",2;5;8,
```

- `augment_left_m` / `augment_right_m` (optional): distances in m of the augmented copies, from the
  start A and back from the end B. Separate several with `;` (`2;5;8` = three copies). An empty cell
  means no augmentation on that side. If the columns are missing, the defaults (5 / 10;50) apply.
  The command line (`--augment-left`, `--augment-right`, `--no-augment`) overrides the guide.
  A warning is printed when a copy lies beyond the real data (it extrapolates) or outside the profile (skipped).

- `window_size`, `window_overlap`, `window_margin_m` (optional): split a long section into overlapping
  windows of `window_size` tests (empty = no split). `window_overlap` = tests shared by neighbouring windows
  (default 2); `window_margin_m` = extra profile beyond the first/last test (default half the median test
  spacing). Windows are spread evenly, first and last test always included (10 tests, size 6 -> tests 1-6 and
  5-10). Per window the profile is cropped, despiked and thinned to ~5 m; augmentation is off. All windows
  share one folder per section, files suffixed `_1of2`, `_2of2`. Step 2 processes all windows
  (`--part 1of2` for one). Flags: `--window-size`, `--window-overlap`, `--window-margin-m`.
  Windows are for SchemaGAN only: TabPFN always runs on the whole line (§4b).
- Frame top = highest test ground or the 95th percentile of the ground profile inside the frame, whichever is
  higher (a peak such as a ramp does not stretch the rows; ground above the top is cut off).
- Each window keeps its own frame (own top and cell size) for maximum resolution. When step 2 has run for all
  windows it also writes `<stem>_mosaic_masked.csv`, `_mosaic_frame.json` and `_mosaic.png` in `2_fill\schemagan_<variant>`:
  all windows resampled on one grid in real coordinates (finest cell size; in overlaps the window whose centre is
  nearest is used, so the switch is halfway). NaN = empty.
- Profiles must be in RD (EPSG:28992); other coordinates are rejected. Curved lines (deviation > 1 m from the
  chord) are projected on the polyline and distances run along the path.

- `cs_profile`: file name of the profile CSV (just the name, not the path).
- `cpts_in_cs`: the tests, comma-separated **inside quotes**.
  - Names starting with `BHR` are boreholes (converted to Ic, see §4).
  - All other names are CPTs (`.gef` or `.xml` in `data\raw\cpts\`).
  - A name may be the full file name without extension (`CPT000000061801_IMBRO_A`)
    or just the BRO id (`CPT000000061801`).

### 2c. Coordinates and files

Every test name must be:
- in `data\raw\coordinates.csv` (columns `name, x, y`; any other CSV in `data\raw\` with
  those columns is read too), and
- present as a file in `data\raw\cpts\` (CPT) or `data\raw\boreholes\` (borehole).

Missing ones are not fatal: they are reported (see §6) and left out of the cross-section.

---

## 3. Step 1 – cross-section plot and SchemaGAN input (runs anywhere)

```powershell
.\.venv\Scripts\python.exe src\run_cross_section_plot.py --cs-id 2
```

- Without `--cs-id` every row of `cs_guide.csv` is processed.
- `--cs-id` / `--cs-name` can be repeated to select several rows.
- Takes about half a minute per cross-section.

Step 1 writes eight inputs, `<v>` = `<aug|noaug>_<32px|64px>_512px` (SchemaGAN, 512 columns per section or window) and `<aug|noaug>_<64px|full>_grid` (TabPFN, whole line, columns in metres, §4b): `aug` = tests copied at the guide distances (§5), `noaug` = tests only; `32px` / `64px` = 32 / 64 rows over the same depth, `full` = native 0.02 m rows (e.g. 608 rows; the frame JSON gives `row_height_m`). Windows are never augmented, so both are identical there. The cross-section figure, `tests_<aug>.csv` and `ic_profiles_<aug>.csv` exist per `aug|noaug`.

Outputs, written to `res\benchmark\cross_sections\<stem>\1_input\` (`<stem>` = profile file name without `_profile`):

| File | Content |
|---|---|
| `<stem>_profile.csv` | copy of the input profile (keeps the output folder self-contained) |
| `<stem>_cross_section_<v>.png` | tests along the line, distance vs m NAP, ground line, design bottom, SchemaGAN frame, augmented copies |
| `<stem>_tests_<v>.csv` | one row per test incl. copies: position, offset, ground level, `status` |
| `<stem>_ic_profiles_<v>.csv` | all Ic values per test (incl. copies) |
| `<stem>_profile_filled.csv` | profile with gaps interpolated (only if it had gaps) |
| `<stem>_input_<v>.csv` | **the model input**: one line per row (32 or 64, or more for `full`), 512 values (SchemaGAN) or one per grid column (TabPFN), no header; Ic or 0 |
| `<stem>_input_<v>_info.txt` | frame, rules, which test fills which column, row elevations |
| `<stem>_input_<v>.png` | picture of the input matrix |
| `<stem>_frame_<v>.json` | frame data used by step 2 |

**Check before step 2:**
1. Open `<stem>_cross_section_aug.png`: are the tests where you expect them, is the ground line right?
2. Open `<stem>_tests_aug.csv`: every real test should have `status = ok`.
3. The terminal prints `occupied columns` (should be about 6) and which test was dropped
   because it shared a column with another one.

---

## 4. Step 2 – fill the matrix (SchemaGAN or TabPFN) and mask

```powershell
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O63,5"
```

`--cs-folder` is the cross-section output folder; the script reads its `1_input\` and
writes `2_fill\<method>_<variant>\`. Always run
step 1 first (step 2 reads the frame file step 1 writes).

`--run METHOD[:VARIANT]` chooses how the empty cells are filled and on which input (default `schemagan`):

| `--run` | What it does | Output folder |
|---|---|---|
| `schemagan` | SchemaGAN prediction (§4a) on the `aug_64px_512px` input: three 32-row windows (stride 16) blended with triangular weights, seed + window number | `2_fill\schemagan_aug_64px_512px\` |
| `tabpfn` | TabPFN regression on cell position in metres (§4b) on the whole line, `noaug_64px_grid` input (no windows, no mosaic) | `2_fill\tabpfn_noaug_64px_grid\` |
| `tabpfn:aug_64px_grid` | TabPFN on another variant (`aug` / `noaug`, `64px` / `full`, always `_grid`; SchemaGAN refuses `*_grid` and TabPFN refuses `*_512px`) | `2_fill\tabpfn_aug_64px_grid\` |
| `schemagan:aug_32px_512px schemagan:aug_64px_512px` | several runs, one after the other, same `--seed` | one folder each |

Outputs in `2_fill\<method>_<variant>\` (overwritten on every run), `<run>` = `<method>_<variant>`:
|---|---|
| `<stem>_<run>_output_raw.csv` | Ic straight from the method, same shape as the input |
| `<stem>_<run>_output_masked.csv` | same, cells above the ground surface empty |
| `<stem>_<run>_output.png` | input / raw / masked / masked in m NAP (viridis colours) |
| `<stem>_<run>_classes_output.png` | raw and masked result in the six soil classes |

The terminal prints, per method, the output Ic range, the number of masked cells and how well the
output reproduces the input at the test columns.

### 4a. SchemaGAN

The model takes 32 rows. A 64px input is cut into three overlapping 32-row windows (stride 16); each is predicted with its own seed (seed + window) and the rows are blended with weights that fall toward the window edges (cs_vertical.py). The real data are pasted back afterwards.

The SchemaGAN generator keeps its Dropout layers active during prediction, so each run
gives a slightly different realization. Add `--seed 42` (any integer) to get a
reproducible result.

The generator does not reproduce its input exactly, so the real data are pasted back over the generated cells: the mean difference at the test columns is 0.
The three `WARNING:tensorflow: ... is deprecated` lines are harmless.

### 4b. TabPFN

TabPFN has no fixed matrix size, so it gets its own inputs (`<aug|noaug>_<64px|full>_grid`) that cover the **whole line** in one matrix: no horizontal windows and no mosaic.

- **Columns:** their width in metres is `max(x_spacing, length × n_rows / TABPFN_MAX_CELLS)`. `x_spacing` is yours to set: `X_SPACING_M` in `run_all.py`, or `--x-spacing` in `run_cross_section_plot.py` (default 0.25 m). `TABPFN_MAX_CELLS` (600,000 cells) is in `cs_data.py`. A short section keeps `x_spacing` columns (e.g. 126 m = 503 columns); a long line gets wider columns so the matrix stays at 600,000 cells (e.g. 8.8 km at 64 rows: 0.94 m). The frame JSON gives `n_cols` and `col_width_m`.
- **Rows:** `64px` = 64 rows over the depth; `full` = native 0.02 m rows (e.g. 608 rows), which on a long line means much wider columns.
- **Features:** the cell centre in metres (distance along the line, m NAP), so the method does not depend on the number of rows or columns. Cells are predicted in chunks to fit the GPU memory; a section takes a few minutes, a long line about 7 minutes.
- **Layers and D-Stability:** a `full` result is resampled to the 64 rows of the `64px_grid` input first (the layer method fails on the many tiny regions of a full matrix). The pixel-based layer settings are scaled with the number of rows and with the column width (reference 0.25 m), so layers have a similar size in metres.
- **Limit:** a test closer to another than one column is dropped as "same column" (step 1 prints it); on a long `full` grid that is within about 8 m.

```powershell
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O63,5" --run tabpfn
```

- Each cell is described by its position in metres; the target is its Ic.
- TabPFN is fitted on the known cells (Ic ≠ 0) and predicts the empty cells (Ic = 0).
- The known cells keep their input value, so the mean difference at the test columns is 0.
- All known cells are training data, including the augmented copies and the top-fill rows (§5).
- `--seed` is passed to TabPFN as `random_state`; the same seed gives the same result.

The first run downloads the TabPFN weights after a one-time licence acceptance; see
"TabPFN model" in the [main README](../../../README.md). On a CPU, one cross-section takes a
few minutes (about 5 min on a 24-core machine); on a GPU about 30 s.

### All cross-sections at once

```powershell
.\.venv\Scripts\python.exe src\run_cross_section_plot.py
Get-ChildItem res\benchmark\cross_sections -Recurse -Filter *_input_aug_32px_512px.csv | ForEach-Object {
    .\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder $_.Directory.Parent.FullName
}
```

Add `--run tabpfn` or `--run schemagan tabpfn:aug_64px_grid` to the second command to use TabPFN.

### Redraw only the class figure (no model needed)

```powershell
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O63,5" --classes-plot-only
.\.venv\Scripts\python.exe src\run_schemagan_generation.py --cs-folder "res\benchmark\cross_sections\cs_O63,5" --classes-plot-only --run schemagan tabpfn
```

This reads the existing output CSVs of each given run (default `schemagan`).

---

## 5. Fixed design decisions (and where to change them)

| Step | Decision | Where |
|---|---|---|
| Line | Straight line from first to last profile point; tests projected perpendicular, all kept | `cs_data.py` |
| Ground | Gaps in `elev_NAP` interpolated linearly (flat beyond the ends) | `cs_data.fill_elevation_gaps` |
| Real CPT Ic | geolib_plus Ic (Lengkeek 2024 interpretation, default groundwater) | `borehole_ic/lengkeek_reference.py` |
| Borehole Ic | Synthetic Ic from the NEN 5104 triangles, one realization, seed 42; unknown names use a generic class (`Zand*`, `Veen*`, …) | `borehole_ic/` |
| Unclassifiable layers | Layers with no recognisable soil name (e.g. `grondNietGespecificeerd`): Ic interpolated linearly between the layers above and below (nearest value at the top/bottom), plus correlated jitter as large as the neighbours' spread; labelled `~` in plots, flagged `is_interpolated` | `borehole_ic/profile_builder.fill_unsupported_gaps` |
| Frame top | Highest ground level of the tests | `cs_data.schemagan_frame` |
| Frame bottom | −5 m NAP | `cs_data.DESIGN_BOTTOM_M_NAP` |
| Frame size | SchemaGAN: 512 columns (start to end of the line or window) × 32 or 64 rows; TabPFN: whole line, column width in metres (§4b) | `cs_data.SCHEMAGAN_N_COLS / _ROWS` |
| Augmentation | Copies of the nearest test at distances from the start / end set per section in the guide (§2b) or on the command line; defaults 5 m from the start and 10 m and 50 m from the end; real CPT preferred only when in the same column; copies keep the NAP elevations | `cs_augment.AUGMENT_LEFT_FROM_START_M`, `AUGMENT_RIGHT_FROM_END_M` |
| Column | `floor(distance / column width)`; one test per column: real CPT > borehole > copy; ties (e.g. two CPTs) go to the test filling more rows, then more measurements, then nearest the column centre | `cs_matrix.build_matrix` |
| Row value | Median of the Ic samples in the row, only if the test covers ≥ 50 % of the row; else 0 | `cs_matrix.MIN_ROW_COVERAGE`, `column_values` |
| Top fill | Rows above a column's first value get that first value (prevents SchemaGAN edge effect) | `cs_matrix.build_matrix` |
| Normalisation (SchemaGAN) | Ic 0–4.3 → −1…1 before the model, back after | `run_schemagan_generation.IC_NORMALISATION_MAX` |
| TabPFN features | Cell centre in metres (distance along the line, m NAP); target Ic; whole-line `_grid` input (§4b) | `run_schemagan_generation.generate_tabpfn` |
| TabPFN training cells | All cells with Ic ≠ 0, including augmented copies and top fill; these cells keep their input value | `run_schemagan_generation.generate_tabpfn` |
| Mask | Keep a cell if its centre is at or below the ground at the column centre | `cs_mask.surface_mask` |
| Soil classes | 6 sand (< 2.05), 5 sand mixtures (2.05–2.60), 4 silt mixtures (2.60–2.95), 3a clay (2.95–3.30), 3b organic clay (3.30–3.60), 2 peat (≥ 3.60) | `modules/visualization.py`, `IC_SOIL_CLASSES` |

All files are in `src\modules\cross_section\` unless another path is given.

---

## 6. Troubleshooting

| Message / symptom | Meaning | What to do |
|---|---|---|
| `status = no_coordinates` in `_tests.csv` | name not found in `data\raw\coordinates.csv` | add it there or fix the spelling in the guide |
| `status = file_not_found` | no matching `.gef`/`.xml` in `data\raw\cpts` / `data\raw\boreholes` | copy the file there |
| `status = error` | the test could not be read; the reason is in the `note` column | check the file |
| `profile file ... not found` / `found more than once` | `cs_profile` name wrong, or the same file name exists in two folders | fix the name / make it unique |
| `WARNING: profile points deviate up to ... m` | the profile is not a straight line | check the profile; tests are still projected on A–B |
| `could not write ...png ... is it open in another program?` | the PNG is open in a viewer | close it and rerun |
| `Expected exactly one '*_input_aug_32px_512px.csv'` in step 2 | step 1 was not run for that folder | run step 1 first |
| `PermissionError ... .keras\keras.json` | TensorFlow cannot write to `C:\Users\<you>\.keras` (e.g. run inside a sandboxed tool) | run it in a normal terminal |
| `Model not found` | `data\models\schemaGAN.h5` missing (checked whenever `schemagan` is in `--run`, before any method runs) | run `src\download_schemagan_model.py` or pass `--model` |
| `TabPFN requires a one-time license acceptance` | the TabPFN licence was not accepted yet, or no browser could be opened | accept it as described under "TabPFN model" in the [main README](../../../README.md), or set `TABPFN_TOKEN` |
| Many `WARNING:root:Key ... is not defined in the gef file` | normal geolib_plus messages for GEF files | ignore |
