# 25-source-possession profile recovery

QUT had the higher median paired moderate recovery score in all 32 profile, sampling and budget groups. On 2,687 repetitions where both methods completed, QUT won 2,346, splines won 271 and 70 tied. The median paired QUT advantage was 0.208 on the moderate score and 35.6 percentage points in lower leakage.

- [Cross-setting comparison (PDF)](25_source_possession_simulation_comparison.pdf) covers completion, matched recovery, runtime, sampling effects and null diagnostics across all four settings.
- [Final-batch report and spatial atlas (PDF)](Tracking_100_Bootstrap_1000_simulation_results.pdf) covers 100 tracking samples and 1,000 possession draws per bootstrap, with example court maps for each profile and sampling scheme.

## Completion by setting

| Tracking samples per drawn possession | Possession draws per bootstrap | QUT completed | Splines completed | Spline failures |
|---:|---:|---:|---:|---:|
| 50 | 500 | 800 / 800 | 741 / 800 | 59 |
| 50 | 1,000 | 800 / 800 | 706 / 800 | 94 |
| 100 | 500 | 800 / 800 | 656 / 800 | 144 |
| 100 | 1,000 | 800 / 800 | 584 / 800 | 216 |

All 6,400 attempts reached a terminal result. The QUT threshold was exceeded in 3,200 of 3,200 planted and 3,200 of 3,200 null runs.

## Tables and provenance

| Table | Contents |
|---|---|
| [Group recovery](group-recovery.csv) | Completion, matched sample sizes, median-map recovery, leakage, time and threshold diagnostics by method and condition. |
| [Budget contrasts](budget-contrasts.csv) | Median paired changes and interquartile ranges for IDs that completed across all four settings, by method. |
| [Sampling contrasts](sampling-contrasts.csv) | Median balanced-minus-uniform change among IDs where both methods completed under both schemes. |
| [Scoring probabilities](scoring-probabilities.csv) | Mean scoring probability, share of probabilities equal to one and observed outcomes by profile and scheme. |
| [Source runs](source-runs.csv) | Checkpoint paths relative to the local parallel-run directory and one-based study plan row numbers. |

Each repetition used 25 source possessions, with 100 repetition IDs per profile, scheme and setting. The analysis used the [820-possession sustained-crossing sensitivity cohort](../../multi_game_data/multi_game_data_sustained_crossing_sensitivity.csv) and included resumed checkpoints once per repetition. [Methods and cohort audit](../../docs/methods.md) describe the estimators and data lineage.
