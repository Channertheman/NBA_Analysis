# Spatial Reconstruction of NBA Games

This project reconstructs Toronto Raptors possessions from SportVU ball tracking and play-by-play. It estimates spatial associations between ball movement and scoring, then checks recovery against known scoring profiles in simulations.

## Findings

- **25-source-possession simulations.** QUT had the higher median paired recovery score in all 32 profile, sampling and bootstrap groups. It completed 3,200 of 3,200 attempts. Thin-plate splines completed 2,687 of 3,200.
- **Bootstrap budget.** Doubling possession draws from 500 to 1,000 lowered median paired QUT recovery at both tracking resolutions. Doubling tracking samples from 50 to 100 made little difference to the pooled paired score.
- **Signal detection.** The saved QUT threshold was exceeded in all 3,200 planted runs and all 3,200 constant-probability null runs. The study compares how well the estimators recover a known spatial pattern. Threshold exceedance did not distinguish the two conditions.

[Read the 25-source-possession comparison and final-batch atlas](results/25-source-possessions/)

## Results timeline

### Foundational single-game analysis

<img src="results/foundational-single-game/game-0021500009__conditional-scoring-probability__minimum-sector-visits-3__quarters-1-to-4.png" alt="Four court heatmaps show conditional scoring probability by quarter for one Raptors game." width="640">

Quarter-by-quarter scoring probability maps from reconstructed Raptors possessions.

[Single-game movement maps and early QUT results](results/foundational-single-game/)

### QUT feasibility on observed games

<img src="results/qut-method-comparison/game-0021500390__full-and-reduced-grid__bounded-slack-vs-moore-penrose-projection.png" alt="Four coefficient maps compare bounded slack and Moore–Penrose projection on full and reduced grids." width="640">

Bounded-slack and projection fits on the full court grid and after low-coverage sectors were removed.

[Two-game feasibility comparison](results/qut-method-comparison/)

### Eight- and ten-game simulated recovery

<img src="results/qut-vs-spline-profile-recovery/qut_vs_spline_paired_metrics__all100.png" alt="Paired scatterplots show that QUT had higher recovery scores and lower off-target energy in 100 matched cases." width="640">

Paired recovery scores and off-target energy for QUT and thin-plate splines in the ten-game study.

[Profile maps and rankings](results/qut-profile-recovery/) · [Matched estimator comparison](results/qut-vs-spline-profile-recovery/)

### 25-source-possession simulations

<img src="results/25-source-possessions/final-batch-reference-map-preview.png" alt="The planted reference pattern and peak-scaled QUT and spline median maps for balanced simulation 022." width="640">

The planted reference pattern and recovered maps for the middle-ranked balanced example in the final batch.

[Comparison across settings, final-batch atlas and summary tables](results/25-source-possessions/)

## Methods

The workflow reconstructs and audits possessions, bins the half-court into a 20 × 10 grid and fits a total-variation logistic model at the Quantile Universal Threshold (QUT). Planted-profile experiments measure spatial alignment and how much fitted map energy falls outside the planted sectors.

- [Methods, cohort audit and reproduction guide](docs/methods.md)
- [Earlier findings and supporting figures](docs/earlier-findings.md)
- [Archived notebooks and superseded export](archive/)
