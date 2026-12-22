# Spatial Reconstruction of NBA Games

This project reconstructs Toronto Raptors possessions from SportVU ball tracking and play-by-play. It estimates spatial associations between ball movement and scoring, then checks recovery against known scoring profiles in simulations.

## Findings

- **25-source-possession simulations.** QUT had the higher median paired recovery score in all 32 profile, sampling and bootstrap groups. It completed 3,200 of 3,200 attempts. Thin-plate splines completed 2,687 of 3,200.
- **Bootstrap budget.** Doubling possession draws from 500 to 1,000 lowered median paired QUT recovery at both tracking resolutions. Doubling tracking samples from 50 to 100 made little difference to the pooled paired score.
- **Signal detection.** The saved QUT threshold was exceeded in all 3,200 planted runs and all 3,200 constant-probability null runs. The study compares how well the estimators recover a known spatial pattern. Threshold exceedance did not distinguish the two conditions.

[Read the 25-source-possession comparison and final-batch atlas](results/25-source-possessions/)

## Results

| Study | Results |
|---|---|
| 25-source-possession recovery | [Comparison, final-batch atlas and summary tables](results/25-source-possessions/) |
| Earlier eight- and ten-game simulated recovery | [Profile maps and rankings](results/qut-profile-recovery/) and [matched QUT versus spline figures](results/qut-vs-spline-profile-recovery/) |
| QUT feasibility on two observed games | [Bounded-slack and projection maps](results/qut-method-comparison/) |
| Foundational single-game analysis | [Movement, scoring probability and first QUT figures](results/foundational-single-game/) |

## Methods

The workflow reconstructs and audits possessions, bins the half-court into a 20 × 10 grid and fits a total-variation logistic model at the Quantile Universal Threshold (QUT). Planted-profile experiments measure spatial alignment and how much fitted map energy falls outside the planted sectors.

- [Methods, cohort audit and reproduction guide](docs/methods.md)
- [Earlier findings and supporting figures](docs/earlier-findings.md)
- [Archived notebooks and superseded export](archive/)
