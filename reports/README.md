# Typesetting the spatial recovery supplements

The [study reports](../results/25-source-possessions/#reports-by-setting) use a single-column LaTeX layout. Each PDF has page bookmarks. The [comparison](../results/25-source-possessions/25_source_possession_simulation_comparison.pdf) summarizes the four settings. The individual reports keep the same page numbers for scoring (3) and the map atlas (6–13).

## Build from the repository root

Use Python 3.12 and Tectonic on the executable path. The first LaTeX build may need internet access to cache the standard packages and fonts. These instructions use a separate environment for typesetting so the analysis environment can stay unchanged.

```sh
python -m pip install -r reports/requirements.txt
python scripts/verify_results.py
python reports/build.py
```

The builder writes to `tmp/supplements/` by default. Each `tex-*` directory contains a standalone LaTeX project. Use `--tex-only` to prepare those projects without compiling. Run `tectonic --keep-logs main.tex` inside one to build it separately.

## Inputs and checks

- [supplement.tex](supplement.tex) defines the typography, full-width tables and page navigation. [metrics.tex](metrics.tex) contains the common notation and worked example. The design is for supplementary material. It carries no journal branding.
- [build.py](build.py) reads the [published tables](../results/25-source-possessions/#tables-and-provenance) and produces the page text and tables. The narrative and failure classifications describe this specific experiment. Review them before reusing the template with new results.
- `atlas-maps.npz` holds the four planted targets and 320 original, unscaled bootstrap median maps from the selected repetitions. It contains numeric arrays only. Target keys are profile names. A key such as `100_1000_reference_Balanced_50_022_qut` identifies tracking samples, draws, profile, scheme, percentile, repetition ID and estimator. Each array has shape (20, 10), indexed by horizontal and vertical sector.
- The builder checks each selected map against the stored cosine and leakage, verifies membership in the common sample, checks the LaTeX logs and tests PDF page counts, bookmarks and extracted text. Inspect rendered equations, legends and table widths before replacing the five PDFs under `results/25-source-possessions/`.
- The [two earlier ten-game figures](../results/qut-vs-spline-profile-recovery/) use the separate [Matplotlib exporter](../scripts/plot_qut_vs_splines.py) and its original local simulation streams. The exporter writes matching PNG and PDF versions.

The sources reproduce the supplement from saved measurements. Generating new model fits is covered in the [reproduction guide](../docs/reproduction.md).
