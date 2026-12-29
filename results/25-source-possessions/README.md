# 25-source-possession profile recovery

[Research timeline](../../README.md) · [Study design](../../docs/methods.md#25-source-possession-simulation-design) · [Reproduction guide](../../docs/reproduction.md#5-reproduce-a-planted-map-comparison)

**How well can two methods recover a planted map from 25 trajectories?** Each repetition uses real ball movement and simulated scoring outcomes. The recovery score rewards agreement with the planted pattern and penalizes fitted variation outside that pattern. Higher is better.

The median paired difference favored QUT in all 32 groups. In the 2,687 matched completions, QUT scored higher 2,346 times, splines scored higher 271 times and 70 tied within 10⁻¹². The median within-pair score difference was +0.208 for QUT. Its median within-pair difference in off-target energy was −35.6 percentage points.

**Scope.** These contrasts condition on both methods completing. The comparison omits 513 spline failures, and the same repetition IDs recur across settings. The QUT statistic exceeded the threshold in all 3,200 planted and all 3,200 null runs. Exceedance did not distinguish the two conditions.

## Reports by setting

The [cross-setting comparison (PDF)](25_source_possession_simulation_comparison.pdf) summarizes all four settings. Open a report below for its methods, recovery scores, runtime and null diagnostics. Pages 6–13 of each report show five examples for each of the four planted profiles under uniform and balanced sampling.

| Tracking samples per draw | Possession draws per bootstrap | Report and spatial atlas | QUT completed | Splines completed | Spline failures |
|---:|---:|---|---:|---:|---:|
| 50 | 500 | [50 × 500 PDF](Tracking_50_Bootstrap_500_simulation_results.pdf) | 800 / 800 | 741 / 800 | 59 |
| 50 | 1,000 | [50 × 1,000 PDF](Tracking_50_Bootstrap_1000_simulation_results.pdf) | 800 / 800 | 706 / 800 | 94 |
| 100 | 500 | [100 × 500 PDF](Tracking_100_Bootstrap_500_simulation_results.pdf) | 800 / 800 | 656 / 800 | 144 |
| 100 | 1,000 | [100 × 1,000 PDF](Tracking_100_Bootstrap_1000_simulation_results.pdf) | 800 / 800 | 584 / 800 | 216 |

Each setting uses 25 distinct source possessions per repetition and **1,000 bootstrap replicates per condition**. The 500 or 1,000 in the filenames counts possession draws within each bootstrap. Each method has 800 attempts across four profiles, two sampling schemes and 100 repetitions. Each attempt covers both outcome conditions.

Page 3 of each supplement defines the recovery score and works through an example. The [run index](source-runs.csv) maps all four settings to the simulation plan. The [LaTeX template and build instructions](../../reports/) explain how to regenerate the reports from saved results.

## Which repetitions enter each comparison?

- **Methods** use the same successful repetition IDs within each profile, sampling scheme and setting. The median of paired differences can differ from the difference of the two medians.
- **Resampling settings** use IDs that completed at all four settings for each method (800 for QUT and 402 for splines). Increasing possession draws from 500 to 1,000 changed the median paired QUT score by −0.026 at 50 tracking samples and −0.023 at 100. Changing tracking samples alone shifted it by less than 0.001 in magnitude.
- **Sampling schemes** use IDs where both methods completed under both schemes at a given setting and profile. Balanced and uniform draws can select different trajectories. This stricter filter explains why each atlas uses fewer common IDs than the number of successful fits shown above.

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
