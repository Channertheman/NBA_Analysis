# Ten-game comparison with thin-plate splines

[Stage 5](../../README.md#5-test-recovery-of-planted-scoring-patterns) · [Earlier findings](../../docs/earlier-findings.md#qut-versus-thin-plate-splines) · [Subsequent 25-possession study](../25-source-possessions/)

The five highest-ranked [ten-game QUT settings](../../profile_sim_results/tables/10_games/ranking_overall.csv) were evaluated for four planted patterns over five scopes (full game and four quarters). These 100 matched cases describe performance at settings selected using QUT.

| Measure across matched cases | QUT mean | Spline mean |
|---|---:|---:|
| Recovery score, higher is better | 0.838 | 0.320 |
| Energy outside the planted sectors, lower is better | 8.4% | 52.3% |

![Paired recovery and leakage in 100 cases. The dashed equality lines separate the two methods.](qut_vs_spline_paired_metrics__all100.png)

[Paired plots PDF](qut_vs_spline_paired_metrics__all100.pdf) · [Full-game maps PDF](qut_vs_spline_spatial__b050_p02500_s250__full_game.pdf) · [Figure provenance](visual_manifest.csv)
