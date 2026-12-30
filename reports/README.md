# Typesetting the spatial recovery supplements

The [study reports](../results/25-source-possessions/#reports-by-setting) use a single-column LaTeX layout. Each PDF has page bookmarks. The [comparison](../results/25-source-possessions/25_source_possession_simulation_comparison.pdf) summarizes the four settings. All five reports open with the balanced reference profile at median recovery. The comparison uses 100 samples and 1,000 draws for this example and covers all settings on pages 10–17. Each setting report presents the score on page 3, recovery percentiles on pages 6–13 and paired maps on pages 14–21.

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
- [recovery-quantiles.csv](../results/25-source-possessions/recovery-quantiles.csv) identifies 320 fitted maps from 32 groups, two methods and five percentiles (5, 25, 50, 75 and 95). The builder uses linear interpolation on scores from `attempts.csv` among paired completions within each group. It checks all five percentiles against the map index and the three middle percentiles against `group-recovery.csv`. It selects the nearest score independently for each method. Distances within 10⁻¹² of the minimum tie, with the lowest repetition ID selected. The same median examples appear in the setting reports and the comparison.
- `recovery-quantiles.npz` stores those original 20 × 10 bootstrap medians. For example, `100_1000_reference_Balanced_015_qut` identifies samples, draws, profile, scheme, repetition and method. Each value comes from `logit_med` in the successful checkpoint’s `actual/results.npz` under the [indexed run](../results/25-source-possessions/source-runs.csv). The builder centers the coefficients, checks cosine and leakage against the attempt, then normalizes each panel for display.
- `atlas-maps.npz` holds the four planted targets and 320 original, unscaled bootstrap median maps from the paired examples ranked by mean cosine. It contains numeric arrays only. Target keys are profile names. A key such as `100_1000_reference_Balanced_50_022_qut` identifies tracking samples, draws, profile, scheme, percentile, repetition ID and estimator. Each array has shape (20, 10), indexed by horizontal and vertical sector.
- The builder checks each selected map against the stored cosine and leakage, verifies membership in the common sample, checks the LaTeX logs and tests PDF page counts, bookmarks and extracted text. Inspect rendered equations, legends and table widths before replacing the five PDFs under `results/25-source-possessions/`.
- The [two earlier ten-game figures](../results/qut-vs-spline-profile-recovery/) use the separate [Matplotlib exporter](../scripts/plot_qut_vs_splines.py) and its original local simulation streams. The exporter writes matching PNG and PDF versions.

The sources reproduce the supplement from saved measurements. Generating new model fits is covered in the [reproduction guide](../docs/reproduction.md).
