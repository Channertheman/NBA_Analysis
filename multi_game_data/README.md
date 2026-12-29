# Ten-game data guide

[Stage 3](../README.md#3-reconcile-ten-games-and-examine-exclusions) · [Cleaning notebook](multi_game_analysis.ipynb) · [Cohort audit](../docs/methods.md#cleaning-audit)

The ten `*_possessions.csv` files contain the source segments. Each export below has **one row per tracking observation**. Count distinct pairs of `game_id` and `possession_number` to count possessions. Keep game IDs as strings to preserve leading zeros. Take `points_scored` and the binary `scored` indicator once per possession.

| File | Possessions | Tracking rows | Purpose |
|---|---:|---:|---|
| [Primary cohort](multi_game_data_analysis_cohort.csv) | 882 | 355,487 | All represented possessions with crossing flags |
| [Binned movement](multi_game_data.csv) | 882 | 355,487 | Sector coordinates for the same population, including the defensive analysis |
| [Sustained-crossing sensitivity](multi_game_data_sustained_crossing_sensitivity.csv) | 820 | 315,756 | Source pool for the [25-possession simulations](../results/25-source-possessions/) |
| [Legacy-rule sensitivity](multi_game_data_legacy_rule_sensitivity.csv) | 760 | 285,462 | Earlier crossing rule applied to the corrected data |
| [Historical half-court export](multi_game_data_half_court_filtered.csv) | 758 | 283,972 | Frozen input for the earlier profile simulations and the second feasibility game |

The legacy-rule sensitivity export and the historical export differ by two possessions. Keep the historical file when reproducing the earlier results. The first feasibility game uses the [single-game filtered export](../Data/analysis_ready_half_court_filtered.csv).

The sustained rule excludes possessions with at least two stable side changes, using a two-foot dead band and a minimum dwell of half a second. The primary cohort retains flagged possessions. See the [reproduction guide](../docs/reproduction.md) before rebuilding these files.
