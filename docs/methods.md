# Methods and data

[Research timeline](../README.md) · [Reproduction guide](reproduction.md) · [Earlier results](earlier-findings.md) · [25-possession results](../results/25-source-possessions/)

## From tracking frames to a scoring model

In the [single-game reconstruction](../archive/NBA_Analysis.ipynb), we join the ball's location to the team in possession and the scoring outcome. We align attacking direction, divide the court into a 20 × 10 grid and count a sector once per visiting possession. A goal of the exploratory maps is to find areas with enough visits to interpret a scoring rate. The quarter maps require at least three visits from distinct possessions.

The [first QUT fits](../archive/QUT_Boostrap.ipynb) model whether a possession scores any points. Each design row records which sectors appear in a sampled trajectory. The coefficients act on the log-odds scale. Total variation sums the absolute differences between adjacent coefficients along the two grid axes. The Quantile Universal Threshold (QUT) sets the penalty from a simulated null distribution.

The bootstrap resamples possessions, then tracking positions within each draw. A large number of draws can reuse the same possession many times. Pointwise intervals describe each sector separately. They do not provide simultaneous coverage of the whole court.

## Data cleaning and the analysis cohort

[`multi_game_data/multi_game_analysis.ipynb`](../multi_game_data/multi_game_analysis.ipynb)
is the canonical multi-game cleaning notebook. Its current saved run covers ten
Raptors games and performs the following checks:

- shifts each segment start to the preceding full-game segment end and merges
  only 13 confirmed, one-point stopped-clock free-throw continuations;
- preserves original/source possession identifiers and their mapping to the
  corrected identifiers;
- corrects two opponent technical free throws that had been attributed to
  Toronto, reconciling the possession total from 1,001 to 999 points;
- joins physical tracking moments with the half-open clock rule
  `possession_end < clock <= possession_start`, collapses exact physical
  timestamp duplicates, and keeps one row per displayed game clock;
- rotates possessions to a common left-to-right attacking direction;
- retains long possessions while flagging them for review; and
- replaces the old automatic half-court-crossing exclusion with a primary
  all-represented cohort plus sustained-crossing and legacy-rule sensitivity
  cohorts.

### Cleaning audit

| Stage | Possessions | Points | Notes |
|---|---:|---:|---|
| Source Raptors segments | 915 | 1,001 | Before continuation merging and outcome reconciliation |
| Corrected possession metadata | 902 | 999 | 13 continuations merged; 2 scoring labels corrected |
| Spatially eligible | 894 | 986 | 8 stopped-clock possessions remain in metadata but have no spatial interval |
| Primary represented cohort | 882 | 968 | 12 eligible possessions have no matching tracking coverage |

The primary export contains **355,487 tracking rows**. Crossing behavior is a
diagnostic, not an exclusion criterion in the main analysis:

| Cohort | Possessions | Points | Scoring rate |
|---|---:|---:|---:|
| Primary: all represented | 882 | 968 | 51.5% |
| Sustained-crossing sensitivity | 820 | 939 | 53.9% |
| Legacy crossing-rule sensitivity | 760 | 903 | 55.9% |

The scoring-rate shift makes the selection effect visible instead of silently
building it into the primary sample. The notebook writes the primary and both
sensitivity datasets as separately named CSV files in
[`multi_game_data/`](../multi_game_data/).

The scoring rate is the share of distinct possessions with at least one point. The numerators are 454, 442 and 425 in table order. The [file guide](../multi_game_data/) distinguishes these exports from the earlier 758-possession input.

## Feasibility of the QUT calculation

The [two-game comparison](../projections.ipynb) asks whether the null gradient `g` can be written as `Dᵀw`, where `D` takes differences across neighboring sectors. Bounded slack permits each component of the residual to be at most 10⁻⁷ in magnitude. The projection matrix `Dᵀ(Dᵀ)⁺`, using a Moore–Penrose pseudoinverse, replaces the gradient with its closest representable value.

Each game uses the same bootstrap samples for both approaches. The reduced grid applies coverage and feasibility checks, starting with sectors having fewer than ten observations. The [reported estimates](earlier-findings.md#qut-feasibility-comparison) agree to the displayed precision within each grid. Agreement in these games does not establish equivalence for other designs.

## 25-source-possession simulation design

The [earlier experiments](earlier-findings.md#profile-recovery-simulations) varied the number of simulated games. The subsequent experiment holds the source sample at **25 distinct possessions** drawn without replacement from the 820-possession sustained-crossing cohort.

1. **Choose a profile and sample trajectories.** The four maps are reference, high-y side, low-y side and perimeter. Uniform sampling uses the full pool. Balanced sampling splits possessions by whether at least 20% of recorded frames lie in positive-effect sectors. The high and low groups contribute 13 and 12 possessions on odd repetition IDs and 12 and 13 on even IDs.
2. **Generate outcomes.** Each distinct positive sector visited adds 0.04 to a baseline probability of 0.30. Negative perimeter sectors subtract 0.05 each. Probabilities are clipped to [0, 1]. The null condition fixes the probability at 0.30. Both conditions use the same uniform random draw per source possession. Its binary labels stay fixed across bootstraps.
3. **Resample.** For each profile and scheme, 100 repetition IDs recur at four settings. Each of 1,000 bootstraps draws 500 or 1,000 possessions and 50 or 100 tracking positions per drawn possession, with replacement at both levels. The same repetition under different schemes can use different trajectories.
4. **Fit both estimators.** Within a setting, both methods receive the same bootstrap design and outcomes. QUT uses 1,000 internal null draws on the first bootstrap of each condition at nominal α = 0.05. Subsequent fits reuse the penalty. The spline model uses a thin-plate basis with 20 basis functions, GCV.Cp smoothing and no separate intercept.
5. **Score the median map.** Subtract the median coefficient outside the planted region. Let `C` be the cosine similarity of that centered map to the target over all 200 sectors, and `L` the fraction of centered squared energy outside sectors with nonzero planted effects. The moderate recovery score is `max(0, C) × (1 − L)`. Larger scores indicate closer agreement. The target is known only in simulation.

[Profile definitions](../Simulation_construction.ipynb) · [Python fitting](../scripts/simulation_factorial.py) · [R spline model](../scripts/simulation_factorial_splines.R) · [Score implementation](../scripts/plot_qut_vs_splines.py)

### Interpreting the null comparison

The simulated null generates one outcome per source possession. Resampling the same 25 labels creates dependence among bootstrap draws. The [internal calibration](../funcs.py) generates fresh responses for the rows of the resampled design using a fitted model with a common coefficient across sectors. Its fitted probability can vary with the number of sectors visited. These are different reference distributions. The saved threshold was exceeded under both conditions in every QUT attempt. The experiment supports a descriptive comparison of recovery conditional on completion. It cannot support a claim of calibrated detection at the nominal level.

## Data lineage and limitations

- The primary analysis cohort has 882 possessions. The two-game feasibility comparison and earlier eight- and ten-game simulations used the historical half-court-filtered inputs. The 25-source-possession simulations used the 820-possession sustained-crossing sensitivity cohort.
- The earlier ten-game simulation sampled 920 trajectories from a 758-possession legacy pool and reused source trajectories. Its eight-game counterpart used 736 trajectories without replacement.
- Tracking coverage, possession construction, bin resolution and finite Monte Carlo budgets limit interpretation.

### Sources and methodological references

- [SportVU tracking archive](https://github.com/linouk23/NBA-Player-Movements) and [play-by-play parsing code adapted from Ryan Davis](https://github.com/rd11490/NBA_Tutorials/tree/master/analyze_play_by_play). The [season play-by-play file](../nbastats_2015.csv) and possession tables are included in the repository.
- Giacobino, C., Sardy, S., Diaz-Rodriguez, J., & Hengartner, N. (2017). [Quantile universal threshold](https://doi.org/10.1214/17-EJS1366). *Electronic Journal of Statistics, 11*(2), 4701–4722. [Free preprint](https://arxiv.org/abs/1511.05433). This paper describes how to select a regularization threshold under the null model.
- Diaz-Rodriguez, J., Gomez, J. P., Orange, J. P., Burkett-Cadena, N. D., Wisely, S. M., Blackburn, J. K., & Sardy, S. (2025). [Tomographic reconstruction of disease transmission landscapes from GPS-recorded random paths](https://doi.org/10.1214/25-AOAS2091). *The Annals of Applied Statistics, 19*(4), 3244–3260. [Free preprint](https://arxiv.org/abs/2404.04455). This study motivated our use of trajectories and binary outcomes to reconstruct a spatial pattern.
