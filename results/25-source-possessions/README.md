# 25-source-possession profile recovery

[Research timeline](../../README.md) · [Study design](../../docs/methods.md#25-source-possession-simulation-design) · [Reproduction guide](../../docs/reproduction.md#5-reproduce-a-planted-map-comparison)

**How well can two methods recover a planted map from 25 trajectories?** Each repetition uses real ball movement and simulated scoring outcomes. The recovery score rewards agreement with the planted pattern and penalizes fitted variation outside that pattern. Higher is better.

The median paired difference favored QUT in all 32 groups. In the 2,687 matched completions, QUT scored higher 2,346 times, splines scored higher 271 times and 70 tied within 10⁻¹². The median within-pair score difference was +0.208 for QUT. Its median within-pair difference in off-target energy was −35.6 percentage points.

**Scope.** These contrasts condition on both methods completing. The comparison omits 513 spline failures, and the same repetition IDs recur across settings. The QUT statistic exceeded the threshold in all 3,200 planted and all 3,200 null runs. Exceedance did not distinguish the two conditions.

- [Cross-setting comparison (PDF)](25_source_possession_simulation_comparison.pdf) covers completion, matched recovery, runtime, sampling effects and null diagnostics across all four settings.
- [Final-batch report and spatial atlas (PDF)](Tracking_100_Bootstrap_1000_simulation_results.pdf) covers 100 tracking samples and 1,000 possession draws per bootstrap, with example court maps for each profile and sampling scheme.

## Completion by setting

| Tracking samples per drawn possession | Possession draws per bootstrap | QUT completed | Splines completed | Spline failures |
|---:|---:|---:|---:|---:|
| 50 | 500 | 800 / 800 | 741 / 800 | 59 |
| 50 | 1,000 | 800 / 800 | 706 / 800 | 94 |
| 100 | 500 | 800 / 800 | 656 / 800 | 144 |
| 100 | 1,000 | 800 / 800 | 584 / 800 | 216 |

Each setting includes four profiles × two sampling schemes × 100 repetitions per method. Each attempt covers both outcome conditions. The number of bootstraps is fixed at 1,000 throughout.

## Which repetitions enter each comparison?

- **Methods** use the same successful repetition IDs within each profile, sampling scheme and setting. The median of paired differences can differ from the difference of the two medians.
- **Resampling settings** use IDs that completed at all four settings for each method (800 for QUT and 402 for splines). Increasing possession draws from 500 to 1,000 changed the median paired QUT score by −0.026 at 50 tracking samples and −0.023 at 100. Changing tracking samples alone shifted it by less than 0.001 in magnitude.
- **Sampling schemes** use IDs where both methods completed under both schemes at a given setting and profile. Balanced and uniform draws can select different trajectories. This stricter filter explains why the atlas reports fewer common IDs than the completion table above.

## Tables and provenance

| Table | Contents |
|---|---|
| [Attempt records](attempts.csv) | One row per scheduled method attempt. Includes failures, planted and null score components, and QUT thresholds. |
| [Group recovery](group-recovery.csv) | Completion, matched sample sizes, median-map recovery, leakage, time and threshold diagnostics by method and condition. |
| [Budget contrasts](budget-contrasts.csv) | Median paired changes and interquartile ranges for IDs that completed across all four settings, by method. |
| [Sampling contrasts](sampling-contrasts.csv) | Median balanced-minus-uniform change among IDs where both methods completed under both schemes. |
| [Scoring probabilities](scoring-probabilities.csv) | Mean scoring probability, share of probabilities equal to one and observed outcomes by profile and scheme. |
| [Source runs](source-runs.csv) | Checkpoint paths relative to the local parallel-run directory and one-based study plan row numbers. |

The attempt records join the saved status and timing log to the median-map measurements by setting, profile, scheme, method and repetition ID. Missing fit metrics indicate failure. Lambda columns apply only to QUT. Each method row in the group table repeats the same paired win and tie counts, so sum them once per group. [Verify the scores and denominators](../../scripts/verify_results.py).
