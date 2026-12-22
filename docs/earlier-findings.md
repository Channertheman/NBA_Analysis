# Earlier findings

This page presents the single-game, feasibility and eight- and ten-game recovery studies that preceded the [25-source-possession experiments](../results/25-source-possessions/).

## Foundational single-game analysis

The extended project began with Pacers at Raptors on October 28, 2015 (game
`0021500009`). These results are useful as the origin of the research
questions, but they describe one game and should not be generalized to other
games or teams.

### Movement and conditional-probability observations

[`NBA_Analysis.ipynb`](../archive/NBA_Analysis.ipynb) established the possession
reconstruction and 20-by-10 court representation used by the later notebooks.
Its current audit retains 103 Toronto possession records and 106 points. Three
stopped-clock records, containing five points, have no defensible movement
interval; the spatial analysis therefore contains 100 possessions, 101 points,
and 38,172 canonical tracking rows.

The exploratory plots motivated several later design choices:

- direct path plots were most useful for identifying tracking noise and
  implausible movement, rather than for drawing basketball conclusions;
- non-scoring possession heatmaps appeared more spatially dispersed than
  scoring-possession heatmaps;
- the quarter maps suggested weaker first-half scoring, stronger second-half
  activity around the basket, and more perimeter activity in quarter 4;
- conditional scoring maps were restricted to sectors visited by at least
  three possessions, but remained descriptive and sensitive to small counts;
  and
- the original two-crossing half-court rule removed 9 of 100 tracked
  possessions: 7 non-scoring and 2 scoring. That outcome imbalance motivated
  the explicit selection-bias audit and sensitivity cohorts in the updated
  multi-game cleaning.

The figure below shows the single-game conditional scoring rates after
left-to-right orientation. A colored sector was visited by at least three
possessions; the values are not adjusted estimates.

<img src="../results/foundational-single-game/game-0021500009__conditional-scoring-probability__minimum-sector-visits-3__quarters-1-to-4.png" alt="Four court heatmaps showing the exploratory conditional probability of scoring by quarter for Raptors game 0021500009, after left-to-right orientation and requiring at least three possession visits per displayed sector." width="100%">

### First QUT observations

[`QUT_Boostrap.ipynb`](../archive/QUT_Boostrap.ipynb) applied the first
total-variation QUT model to the legacy filtered version of the same game. Each
bootstrap sampled 1,000 possessions and 100 tracking positions per possession
with replacement. The initial full-game demonstration used 500 null
simulations and 500 bootstrap datasets:

| Scope | `lambda_qut` | Observed `lambda_max` | Bootstrap 95% interval | Null exceedances |
|---|---:|---:|---:|---:|
| Full game | 14.9718 | 32.4136 | [30.8450, 45.2627] | 0 / 500 |
| Quarter 1 | 17.0537 | 45.7185 | [36.9907, 50.9662] | 0 / 250 |
| Quarter 2 | 15.6475 | 51.2211 | [42.1968, 58.3238] | 0 / 250 |
| Quarter 3 | 14.0648 | 80.9860 | [78.6891, 93.7642] | 0 / 250 |
| Quarter 4 | 16.1653 | 72.7193 | [68.3480, 84.6769] | 0 / 250 |

The observed statistic exceeded the null threshold in the full-game and all
four quarter runs. Quarter 3 had the largest observed `lambda_max`, followed
by quarter 4, supporting the earlier visual impression of stronger
second-half spatial structure. These are finite single-game resampling results,
not evidence that the same quarter pattern holds generally.

The pointwise bootstrap maps showed that non-constant spatial structure
remained after applying the QUT penalty. This first implementation relied on
projecting the null gradient onto the total-variation column space to resolve
infeasibility. That methodological caveat became the subject of
`projections.ipynb`.

<img src="../results/foundational-single-game/game-0021500009__qut-pointwise-coefficient-intervals__full-game__bootstraps-500.png" alt="Three full-game court maps showing lower, median, and upper pointwise bootstrap coefficient estimates at the QUT penalty for game 0021500009 using 500 bootstraps." width="100%">

All nine plainly named foundational figures are available in
[`results/foundational-single-game/`](../results/foundational-single-game/).

## QUT feasibility comparison

[`projections.ipynb`](../projections.ipynb) compares four implementations of the
same QUT analysis:

- full grid with bounded slack;
- full grid with Moore-Penrose projection;
- low-visit/feasibility sector removal with bounded slack; and
- the same reduced grid with Moore-Penrose projection.

The projection removes the non-representable component of the null gradient;
bounded slack instead permits a tightly limited numerical residual. Both games
use shared bootstrap datasets within each comparison: 500 bootstraps, 1,000
possessions per bootstrap, 100 samples per possession, and a 20-by-10 grid.

| Game | Grid | `lambda_qut` | Observed `lambda_max` | Bootstrap 95% interval | Null exceedances |
|---|---|---:|---:|---:|---:|
| 0021500009 | Full | 14.9304 | 37.2142 | [30.5178, 43.9298] | 0 / 500 |
| 0021500009 | Reduced | 15.0654 | 38.4809 | [30.5260, 44.9336] | 0 / 500 |
| 0021500390 | Full | 15.7173 | 59.8711 | [47.4160, 62.4680] | 0 / 500 |
| 0021500390 | Reduced | 15.8729 | 59.8417 | [47.4086, 62.4109] | 0 / 500 |

For these two saved runs, bounded slack and projection match to the displayed
precision within each grid treatment. A zero empirical exceedance count means
none of the 500 simulated null statistics exceeded the observation; it does
not mean the population probability is exactly zero.

The shared color scale below makes the near-equivalence of bounded slack and
projection visible for game 0021500390. An `X` marks a sector omitted from the
reduced-grid models.

<img src="../results/qut-method-comparison/game-0021500390__full-and-reduced-grid__bounded-slack-vs-moore-penrose-projection.png" alt="Four court coefficient maps for game 0021500390 comparing bounded slack and Moore-Penrose projection on the full grid and after low-coverage sector removal." width="100%">

## Profile-recovery simulations

[`profile_sims.ipynb`](../profile_sims.ipynb) tests whether the analysis can
recover four known scoring profiles from real, left-to-right-oriented ball
trajectories: a reference pattern, high-y-side and low-y-side concentrations,
and a stepped perimeter pattern. Each synthetic game has 92 possessions and is
evaluated as a full game and as quarters 1 through 4.

The experiment uses deterministic seeds and nested bootstrap prefixes so that
smaller bootstrap counts are directly comparable with the matching prefix of a
larger run. Before comparison, each recovered median coefficient map is
background-adjusted by subtracting its median value outside the planted
support; the planted map is not centered. Recovery is then summarized with:

- **whole-grid signed cosine** (`C_G`): cosine similarity across every court
  sector. The planted map is zero outside its support, so off-profile recovered
  structure adds no numerator credit but increases the recovered norm;
- **outside-energy fraction** (`L`): the fraction of background-adjusted
  recovered squared energy outside the planted support;
- **lightly penalized whole-grid cosine:**
  `max(0, C_G) * sqrt(1 - L)`;
- **moderately penalized whole-grid cosine:**
  `max(0, C_G) * (1 - L)`, the primary ranking metric; and
- **support-only signed cosine:** a diagnostic for directional agreement inside
  the planted region.

The earlier `penalized_profile_cosine` was algebraically `max(0, C_G)`. The two
current composite scores therefore apply an additional, explicit leakage
penalty, with the moderate version determining the primary ordering.

### Best completed settings under the current ranking

Each row aggregates four profiles across five scopes. Cosine and composite
values are better when closer to 1; outside-energy fraction is better when
lower.

| Simulated games | Bootstraps | Possessions per bootstrap | Samples per possession | Mean moderate score | Mean light score | Mean whole-grid cosine | Mean support cosine | Mean outside energy | QUT rejections |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 100 | 1,000 | 250 | 0.8001 | 0.8478 | 0.9011 | 0.9610 | 12.02% | 20 / 20 |
| 10 | 50 | 2,500 | 250 | 0.8395 | 0.8741 | 0.9114 | 0.9517 | 8.26% | 20 / 20 |

These rows are the top completed configuration within each study under the
mean moderate score, not evidence that one game count or sampling budget is
universally optimal. The current complete rankings are available for the
[`8-game`](../profile_sim_results/tables/8_games/ranking_overall.csv) and
[`10-game`](../profile_sim_results/tables/10_games/ranking_overall.csv) studies;
selected maps and a searchable plot index remain available in the
[`results/qut-profile-recovery/`](../results/qut-profile-recovery/) browser.

### QUT versus thin-plate splines

The five highest-ranked ten-game QUT settings were also evaluated with a
thin-plate spline basis (`k=20`) and `GCV.Cp` smoothing on the same
deterministic bootstrap inputs. Across the resulting 100 matched configuration,
profile, and scope comparisons, QUT had the higher moderate score in all 100
cases and the lower outside-energy fraction in all 100 cases. Mean moderate
score was 0.838 for QUT versus 0.320 for splines; mean outside energy was 8.4%
versus 52.3%.

The spatial plate below holds the top-ranked setting and full-game scope fixed
while varying the four planted profiles. Recovered maps receive the same
off-support-median adjustment used by the metric and are unit-normalized only
for display, so color compares spatial shape rather than coefficient magnitude.
The black outline marks the planted support; the annotations use the
unnormalized maps.

<img src="../results/qut-vs-spline-profile-recovery/qut_vs_spline_spatial__b050_p02500_s250__full_game.png" alt="Twelve half-court heatmaps arranged as four planted-profile rows and planted, QUT, and thin-plate spline columns for the top-ranked ten-game setting. Black outlines mark planted support. QUT maps remain concentrated near the planted regions, while spline maps show broader off-support structure." width="100%">

The paired plots summarize all 100 comparisons. With QUT on the horizontal
axis and splines on the vertical axis, every primary-score point falls below
the equality line, while every outside-energy point falls above it.

<img src="../results/qut-vs-spline-profile-recovery/qut_vs_spline_paired_metrics__all100.png" alt="Two paired scatter plots for 100 matched QUT and thin-plate spline profile-recovery cases. Every spline moderate score is below its QUT counterpart, and every spline outside-support energy fraction is above its QUT counterpart. Color identifies the planted profile and marker shape identifies evaluation scope." width="100%">

These are descriptive comparisons of the frozen settings, not independent
model-selection trials: the five settings were selected from the ten-game QUT
ranking. High-resolution PNG and PDF versions, plus figure provenance, are in
[`results/qut-vs-spline-profile-recovery/`](../results/qut-vs-spline-profile-recovery/).

### Representative recovery map

The left panel is the planted reference effect. The remaining panels are the
median QUT coefficient maps for the full game and each quarter in the top-ranked
ten-game configuration.

<img src="../results/qut-profile-recovery/simulated-games-10__possessions-per-game-92/heatmaps/reference/bootstrap-count-0050/possessions-per-bootstrap-02500__samples-per-possession-0250.png" alt="Six court heatmaps comparing the planted reference scoring effect with recovered full-game and quarter-one-through-four coefficient maps for 10 simulated games, 50 bootstraps, 2,500 possessions per bootstrap, and 250 samples per possession." width="100%">

### Whole-grid sensitivity to simulation settings

This previously exported overview shows `max(0, C_G)` for every completed
reference-profile configuration. Its filename and in-figure label use the
earlier `penalized profile similarity` name; it is not the current moderate
primary score. Gray cells are combinations that were not run.

<img src="../results/qut-profile-recovery/simulated-games-10__possessions-per-game-92/heatmaps/reference/overview/penalized-profile-similarity.png" alt="Grid of heatmaps showing the nonnegative whole-grid cosine for the reference profile by full-game or quarter scope, bootstrap count, possessions per bootstrap, and samples per possession; this legacy export is not the current moderate score, and gray cells indicate configurations not run." width="100%">
