# QUT profile-recovery results

[Research timeline](../../README.md) · [Score definitions](../../docs/earlier-findings.md#profile-recovery-simulations) · [Matched spline comparison](../qut-vs-spline-profile-recovery/) · [25-possession study](../25-source-possessions/)

The earlier simulations drew trajectories from a historical pool of 758 possessions.
Eight games used 736 trajectories without replacement. Ten games used 920
trajectories and reused some possessions. Both studies used a 10% baseline scoring probability.

| Study | Possessions per game | Detailed heatmaps | Overview heatmaps |
|---|---:|---:|---:|
| [8 simulated games](./simulated-games-08__possessions-per-game-92/) | 92 | 24 | 12 |
| [10 simulated games](./simulated-games-10__possessions-per-game-92/) | 92 | 24 | 12 |

Each study links to its [current rankings](../../profile_sim_results/), ordered
by mean moderate recovery score. The archived maps retain the original labels.
For eight games, the added leakage penalty changes the top setting from 50
to 100 bootstraps at 1,000 draws and 250 tracking samples.

## Profile names

- `reference`: the original spatial scoring profile.
- `high-y-side`: the shifted profile on the higher-y side of the court.
- `low-y-side`: the shifted profile on the lower-y side of the court.
- `perimeter`: the perimeter-focused spatial profile.

## Overview metrics

- `support-region-similarity`: similarity within the intended profile region.
- `penalized-profile-similarity`: nonnegative whole-grid cosine, before the additional leakage penalty.
- `off-profile-energy`: the recovered fraction outside the intended profile.
