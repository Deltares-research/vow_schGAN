# Example: cross-section cs_O62,7

A small, complete input set for the workflow. Run it from the repository root:

```powershell
.\.venv\Scripts\python.exe src\run_example.py
```

| Path | Content |
|---|---|
| `cs_guide.csv` | one cross-section (`cs_id` 1, name `62,7`) with its 4 tests |
| `profiles\cs_O62,7_profile.csv` | profile line: distance, RD x/y, ground level (m NAP); has gaps that are interpolated |
| `raw\coordinates.csv` | RD coordinates (`name, x, y`) of the 4 tests |
| `raw\cpts\CPT000000061801_IMBRO_A.gef` | CPT used in the cross-section |
| `raw\cpt_xml\CPT000000061801.xml` | the same CPT as BRO XML (reference for the borehole → Ic comparison) |
| `raw\boreholes\BHR000000397307.xml`, `BHR000000397319.xml`, `BHR000000397320.xml` | BRO borehole descriptions |

The CPT and boreholes are open data from the Dutch Key Register of the Subsurface
([BRO](https://www.broloket.nl)). The profile line was prepared in the VOW project.

The example has the same layout as `data\` (see "Data layout" in the main `README.md`), so you can
copy it as a template for your own cross-sections. `run_example.py` reads it with `--data-root example`
and writes everything to `res\example\`, so the files here are never modified.
