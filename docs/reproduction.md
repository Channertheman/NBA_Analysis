# Reproducing the study

[Research timeline](../README.md) · [Cohort definitions](methods.md) · [25-possession results](../results/25-source-possessions/)

The fastest check uses the published tables. To refit the 25-possession models, use the tracked sustained-crossing export. Raw tracking files are needed only for the earlier reconstruction steps.

## Set up

Run commands from the repository root in an isolated Python 3.12 environment. The [requirements](../requirements.txt) record direct package versions from the environment used to check this branch. They do not lock transitive dependencies or the original environment of every notebook.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/verify_results.py
```

The tests exercise sampling, estimator inputs, numerical feasibility and checkpoint handling. The verification script counts possessions once per game, checks the plan against the published groups and recomputes paired scores and threshold exceedances from the [attempt records](../results/25-source-possessions/attempts.csv). Neither command runs the full study.

[Research checks](../.github/workflows/research-checks.yml) runs the tests and table checks on pushes to the publication branch and on pull requests targeting that branch or main. A separate job uses the [report environment](../reports/) to run `python reports/build.py --tex-only`, `python reports/sign_recovery.py --tex-only` and `python reports/check_pdfs.py`. It verifies the atlas inputs, recalculates the exploratory sign counts for 2,687 matched pairs and checks all eight published PDFs for missing pages, damaged text and mismatched supplement headings or bookmarks. To catch visual problems such as clipping, rebuild and inspect the rendered pages before release.

Spline fits also require R with `mgcv`. The example was checked with R 4.5.1 and mgcv 1.9-3. Put `Rscript` on the executable path or pass its location with `--rscript`.

## 1. Reconstruct and explore

Run `jupyter lab`. The [archived single-game notebook](../archive/NBA_Analysis.ipynb) expects the repository root as the kernel working directory. If Jupyter starts in `archive/`, run `%cd ..` once. Use the [single-game possession file](../Data/0021500009_possessions.csv), `court.jpg` and the extracted SportVU file `0021500009.json` in the root. The [data sources](methods.md#data-lineage-and-limitations) describe the tracking archive and parser. Raw JSON is excluded from Git.

## 2. Inspect the first QUT fits

The [early QUT notebook](../archive/QUT_Boostrap.ipynb) also expects the root as its working directory. Its first demonstration reads a local `Data/bootstrapped_analysis_ready.csv` that is absent from a fresh clone. The later resampling analysis reads the [filtered single-game input](../Data/analysis_ready_half_court_filtered.csv). Treat the saved outputs as the record of the historical implementation. The shared model helpers have since changed.

To extract the nine saved figures without fitting, run `python scripts/export_foundational_figures.py`.

## 3. Rebuild the ten-game cohorts

Run the [cleaning notebook](../multi_game_data/multi_game_analysis.ipynb) **inside** `multi_game_data/`. Place one extracted SportVU JSON in that directory per `*_possessions.csv` file, replacing the suffix with `.json`. The notebook reads the [season play-by-play](../nbastats_2015.csv) from the root. Running the export cells rewrites the [corrected tables](../multi_game_data/). The historical half-court export is preserved separately.

## 4. Compare feasibility methods

Run [projections.ipynb](../projections.ipynb) from the root. The two games use the historical filtered single-game and multi-game files. To extract both saved comparisons without refitting, run `python scripts/export_projection_figures.py`.

## 5. Reproduce a planted-map comparison

The [simulation notebook](../Simulation_construction.ipynb) defines four planted maps. Its execution switch defaults to off. The [96-row plan](../Simulation_construction_plan.csv) also covers larger samples. The reported study uses the 32 rows where `sampled_possessions = 25`, under both sampling schemes. The [run index](../results/25-source-possessions/source-runs.csv) lists **one-based data row numbers**, excluding the header, in QUT and spline order.

### Check sampling without fitting

```sh
python scripts/preflight_threat_sampling.py --workspace . --output tmp/reference-audit
```

This checks the uniform and balanced reference samples for 100 repetition IDs. Give each run a new output directory.

### Fit one matched pair

These commands use the reference profile, uniform sampling, 50 tracking positions per draw and 500 possession draws per bootstrap. Each command fits 1,000 bootstrap maps for each of two outcome conditions. Allow several minutes per method. A short checkout path helps on Windows.

```sh
python scripts/run_parallel_simulations.py --plan-row 1 --workers 1 --simulations 1 --skip-simulation-plots --output-root tmp/qut-example
python scripts/run_parallel_simulations.py --plan-row 2 --workers 1 --simulations 1 --skip-simulation-plots --output-root tmp/spline-example
```

Inspect `run_status.json` first. Successful runs save median maps in `results.npz` beneath `simulations/`. The folder named `actual` holds simulated outcomes from the planted map. The folder named `null` uses a constant probability. The [scoring code](../scripts/plot_qut_vs_splines.py) compares each median map with the planted target. For repetition 1, the recorded planted recovery scores round to **0.2128 for QUT** and **0.0154 for splines**. Numerical solvers can vary by platform.

### Expand to the full design

Use 100 repetitions for each row in the run index. Set `--sampling-scheme uniform` or `--sampling-scheme balanced_threat_time` as appropriate. Use a distinct output directory for each row and scheme. Keep the default 1,000 calibration draws. The [queue runner](../scripts/run_simulation_queue.py) and [resume script](../scripts/resume_simulation_queue.py) support longer batches. The [sampling comparison](../scripts/compare_sampling_runs.py) reads completed uniform and balanced queues for one setting.

The repository includes attempt-level metrics and summaries. Full fitted arrays, logs and checkpoint directories stay local. The run index records the original directory names for provenance. The [four setting reports and cross-setting comparison](../results/25-source-possessions/#reports-by-setting) can be rebuilt from the [LaTeX sources and saved maps](../reports/) without fitting the models again.

### Earlier simulation studies

[profile_sims.ipynb](../profile_sims.ipynb) uses the historical 758-possession pool. Its [rankings](../profile_sim_results/) use the moderate score. The [figure exporter](../scripts/export_public_results.py) requires local historical plot manifests and image collections, and updates the two study galleries. The [published galleries](../results/qut-profile-recovery/) can be read directly.
