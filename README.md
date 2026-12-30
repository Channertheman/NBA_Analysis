# Spatial reconstruction of NBA games

**Can the path of the ball tell us where a possession becomes more likely to end in a score?** We reconstruct Toronto Raptors possessions from SportVU tracking and play-by-play, then estimate how visiting each court sector relates to scoring. In simulations we keep the real trajectories and assign outcomes from a known probability map. This lets us check whether the fitted map recovers the pattern we planted.

[Research timeline](#research-timeline) · [Methods and data](docs/methods.md) · [Simulation results](results/25-source-possessions/) · [Reproduction guide](docs/reproduction.md)

## Research timeline

### 1. Reconstruct one game and build spatial features

The first case study follows Indiana at Toronto on October 28, 2015. We match tracking frames to possession clocks, orient attacks toward the same basket and record which of 200 court sectors the ball visits. In the quarter maps, each colored sector shows the fraction of visiting possessions that scored. A possession can visit several sectors.

[Data sources](docs/methods.md#data-lineage-and-limitations) · [Reconstruction notebook](archive/NBA_Analysis.ipynb) · [Movement and scoring maps](results/foundational-single-game/#exploratory-movement-and-scoring-maps)

<img src="results/foundational-single-game/game-0021500009__conditional-scoring-probability__minimum-sector-visits-3__quarters-1-to-4.png" width="680" alt="Quarter-by-quarter scoring rates in sectors visited by at least three Toronto possessions in game 0021500009.">

### 2. Fit the first spatial model and bootstrap possessions

A logistic model links sector visits to the chance of scoring. A total variation penalty encourages neighboring sectors to have similar coefficients. The **Quantile Universal Threshold (QUT)** sets the penalty using simulated null outcomes. Resampling possessions and tracking positions shows how much the fitted map varies.

[First QUT notebook](archive/QUT_Boostrap.ipynb) · [Bootstrap maps](results/foundational-single-game/#initial-qut-outputs) · [Single-game estimates](docs/earlier-findings.md#first-qut-observations)

### 3. Reconcile ten games and examine exclusions

The [first half-court filter](docs/earlier-findings.md#movement-and-conditional-probability-observations) removed seven non-scoring possessions and two scoring possessions in the opening game. That imbalance prompted a closer look at who gets counted. Across ten games, we corrected possession boundaries and scoring labels, then compared the **882 possessions with tracking coverage** with two more restrictive cohorts.

[Cleaning notebook](multi_game_data/multi_game_analysis.ipynb) · [Cohort audit](docs/methods.md#cleaning-audit) · [Which CSV to use](multi_game_data/)

### 4. Compare bounded slack and projection

The QUT calculation requires solving a system of linear equations. We compared allowing a small residual with projecting the gradient onto the space the system can represent. In two games, the methods agreed to the reported precision on each grid. The reduced grid omits sectors marked with an X.

[Feasibility notebook](projections.ipynb) · [Numerical comparison](docs/earlier-findings.md#qut-feasibility-comparison) · [Both games](results/qut-method-comparison/)

<img src="results/qut-method-comparison/game-0021500390__full-and-reduced-grid__bounded-slack-vs-moore-penrose-projection.png" width="680" alt="Game 0021500390. Slack and projection give similar coefficient maps within both the full and reduced grid.">

### 5. Test recovery of planted scoring patterns

The [eight- and ten-game experiments](results/qut-profile-recovery/) explored how resampling choices affect recovery. The [matched spline comparison](results/qut-vs-spline-profile-recovery/) used five settings selected by QUT performance. The subsequent study drew **25 distinct possessions** per repetition from the 820-possession sustained-crossing cohort and compared four planted patterns, two sampling schemes and four resampling settings.

<img src="results/25-source-possessions/final-batch-reference-map-preview.png" width="680" alt="Planted reference pattern alongside peak-scaled QUT and spline estimates for balanced repetition 022, with 100 tracking samples and 1,000 possession draws.">

*Balanced repetition 022, selected at the median of mean whole-grid cosine. Each map uses its own peak for display. In this example the spline scored 0.318 and QUT scored 0.235. The comparison below uses all matched completions.*

[Median recovery maps across all settings](results/25-source-possessions/25_source_possession_simulation_comparison.pdf) appear on pages 10–17. The [individual reports](results/25-source-possessions/#reports-by-setting) show the nearest fits to each method’s 5th, 25th, 50th, 75th and 95th recovery percentiles on pages 6–13.

**Recovery.** The median paired difference in recovery score favored QUT in all 32 groups. Of 3,200 attempts per method, QUT completed 3,200 and splines completed 2,687. The paired comparison excludes the 513 spline failures. Repetition IDs recur across settings.

**Detection.** The QUT statistic exceeded its threshold in all 3,200 planted runs and all 3,200 constant-probability runs. In this design, threshold exceedance did not distinguish a planted pattern from the null. The recovery scores describe spatial agreement with a known target. Observed-game associations alone cannot establish a causal effect of ball movement.

[Study design](Simulation_construction.ipynb) · [Results and tables](results/25-source-possessions/) · [Comparison PDF](results/25-source-possessions/25_source_possession_simulation_comparison.pdf) · [All four spatial atlases](results/25-source-possessions/#reports-by-setting)

## Explore further

- [Supplementary sign recovery](results/25-source-possessions/#supplementary-analysis) examines the direction of estimated effects and sensitivity to small coefficients.
- [Results by research stage](results/) links the figures, rankings and reports.
- [Reproduce the analysis](docs/reproduction.md) explains which checks run from a clone and which require external data or local checkpoints.
- [Player tracking](archive/player_eda.ipynb) and [defensive movement](defense_testing.ipynb) explore related questions outside the five-stage study.
