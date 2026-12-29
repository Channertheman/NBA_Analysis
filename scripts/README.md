# Analysis scripts

[Reproduction commands](../docs/reproduction.md) · [Reported settings](../results/25-source-possessions/source-runs.csv) · [Results](../results/)

| Stage | Entry point | Purpose |
|---|---|---|
| 1–2 | [Foundational figures](export_foundational_figures.py) | Extract the saved movement, scoring and bootstrap maps |
| 3 | [Cleaning notebook](../multi_game_data/multi_game_analysis.ipynb) | Regenerate the ten-game cohorts |
| 4 | [Feasibility figures](export_projection_figures.py) | Extract the two slack and projection comparisons |
| 5 | [Sampling audit](preflight_threat_sampling.py) | Check source sampling and simulated probabilities without fitting |
| 5 | [Single plan row](run_parallel_simulations.py) | Freeze the input code and run one estimator and setting |
| 5 | [Python model fitting](simulation_factorial.py) and [R spline fitting](simulation_factorial_splines.R) | Fit the two conditions with matching bootstrap inputs |
| 5 | [Queue](run_simulation_queue.py) and [resume](resume_simulation_queue.py) | Manage batches and recover saved repetitions |
| 5 | [Sampling comparison](compare_sampling_runs.py) | Compare successful uniform and balanced repetitions |
| 5 | [Verify results](verify_results.py) | Recalculate the published study totals and matched scores |

For the earlier eight- and ten-game work, see [gallery export](export_public_results.py), [spline inputs](prepare_spline_profile_inputs.py), [R fitting](run_profile_splines.R), [method comparison](compare_qut_splines.py) and [scoring and plots](plot_qut_vs_splines.py).
