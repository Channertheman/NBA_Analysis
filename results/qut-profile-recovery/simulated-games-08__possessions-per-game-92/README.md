# QUT profile recovery: 8 simulated games

[All studies](../) · [Overall ranking](../../../profile_sim_results/tables/8_games/ranking_overall.csv) · [Ranking by profile](../../../profile_sim_results/tables/8_games/ranking_by_profile.csv) · [Heatmap index](heatmap-index.csv)

The table ranks settings by mean moderate recovery score. The original overview
plots labeled `penalized-profile-similarity` show the nonnegative whole-grid
cosine before the additional leakage penalty. [Score definitions](../../../docs/earlier-findings.md#profile-recovery-simulations)

## Run summary

- Source games: 10
- Simulated games: 8
- Possessions per simulated game: 92
- Baseline scoring probability: 10%
- Court grid: 20 by 10
- Profiles: reference, high-y-side, low-y-side, and perimeter
- Evaluation scopes: full game and quarters 1 through 4

All six detailed configurations are included because this study is already a selected validation: five settings from the ten-game ranking plus the 500-bootstrap comparison.
Gray `NA` cells in overview plots denote configurations that were not run.

## Published detailed configurations

| Overall rank | Bootstraps | Possessions per bootstrap | Samples per possession | Selection reason |
|---:|---:|---:|---:|---|
| 1 | 100 | 1,000 | 250 | ten-game top-five validation |
| 2 | 100 | 1,000 | 200 | ten-game top-five validation |
| 3 | 50 | 1,000 | 250 | ten-game top-five validation |
| 4 | 500 | 1,000 | 100 | 500-bootstrap comparison |
| 5 | 50 | 2,500 | 250 | ten-game top-five validation |
| 6 | 100 | 2,500 | 250 | ten-game top-five validation |

## Directory guide

- `heatmaps/`: plots grouped first by spatial profile and then bootstrap count.
- `heatmap-index.csv`: searchable index of every published PNG.

A detailed filename such as
`possessions-per-bootstrap-01000__samples-per-possession-0250.png` describes
the remaining two simulation counts. Its parent directory supplies the
bootstrap count, and this directory supplies the simulated-game count and
possessions per game.
