# Methods and reproduction

## Research workflow

1. [Reconstruct and audit possessions](../multi_game_data/multi_game_analysis.ipynb). Correct possession clocks, reconcile outcomes with play-by-play, join tracking moments to corrected intervals and normalize attacking direction.
2. [Estimate spatial associations](../projections.ipynb). Bin the half-court into a 20 × 10 grid and fit total-variation logistic models at the Quantile Universal Threshold (QUT). The feasibility comparison uses bounded slack and Moore-Penrose projection on both the full grid and a reduced grid.
3. [Validate recovery under known spatial effects](../results/25-source-possessions/). The latest study draws 25 source possessions per repetition, plants scoring profiles and compares QUT with thin-plate splines across two sampling schemes and four bootstrap settings. The [earlier simulation notebook](../profile_sims.ipynb) covers the eight- and ten-game studies.
4. [Explore defensive movement](../defense_testing.ipynb). The six-game analysis uses the [defense analysis module](../defense_analysis.py) and corrected possession mapping.

The logit maps measure exploratory spatial associations. Recovery experiments use known simulated effects to evaluate spatial alignment and leakage outside the planted sectors.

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


## 25-source-possession simulation design

The experiment uses the sustained-crossing sensitivity cohort of 820 Raptors possessions. It holds source labels fixed within a repetition, runs 1,000 bootstraps per repetition, and crosses two tracking resolutions (50 and 100 samples) with two numbers of possession draws per bootstrap (500 and 1,000). It repeats each profile and sampling scheme 100 times per setting. Balanced sampling alternates 13/12 and 12/13 allocations across possessions above and below a 20% time threshold in the planted positive sectors.

The estimators are total-variation logistic fitting at QUT (alpha 0.05) and thin-plate splines (mgcv, k = 20, GCV.Cp). Recovery is evaluated on the median coefficient map after centering it on the off-support median. The primary score multiplies the nonnegative whole-grid cosine by one minus the share of squared map energy outside the planted support. [Matched estimates, completion and null diagnostics](../results/25-source-possessions/).

## Running the notebooks

Start Jupyter from the repository root. The active notebooks use the project files in the root and the multi-game directory. Use the repository root as the kernel working directory for the archived notebooks. Until the environment is pinned in a lock file, the principal
Python dependencies are Jupyter, NumPy, pandas, SciPy, scikit-learn,
Matplotlib, seaborn, CVXPY, tqdm, and Pillow. A typical setup is:

```powershell
python -m pip install jupyter numpy pandas scipy scikit-learn matplotlib seaborn cvxpy clarabel ecos scs tqdm pillow
jupyter lab
```

For the updated path through the project, read or run the multi-game cleaning
notebook first, then the projection comparison, and finally the profile
simulations. The projection and simulation cells are computationally
expensive; their saved notebook outputs and published CSV/PNG results can be
inspected without rerunning them.

After simulation artifacts exist locally, rebuild the audience-facing result
tree with:

```powershell
python scripts/export_public_results.py
```

The saved projection-comparison figures can be re-extracted without rerunning
the expensive model fits:

```powershell
python scripts/export_projection_figures.py
```

The foundational single-game figures use the same lightweight extraction
approach:

```powershell
python scripts/export_foundational_figures.py
```

Raw SportVU JSON files are intentionally ignored by Git. Place the single-game
file at the repository root and the ten multi-game files in
`multi_game_data/`, using the game-ID filenames expected by the notebooks.
The tracked possession CSVs document those IDs.


## Data lineage and limitations

- The primary analysis cohort has 882 possessions. The two-game feasibility comparison and earlier eight- and ten-game simulations used the historical half-court-filtered inputs. The 25-source-possession simulations used the 820-possession sustained-crossing sensitivity cohort.
- The earlier ten-game simulation sampled 920 trajectories from a 758-possession legacy pool and reused source trajectories. Its eight-game counterpart used 736 trajectories without replacement.
- Tracking coverage, possession construction, bin resolution and finite Monte Carlo budgets limit interpretation.

The original tracking files are available through the community
[SportVU Logs archive](https://github.com/linouk23/NBA-Player-Movements/tree/master). Possession
parsing was adapted from
[Ryan Davis's NBA play-by-play parser](https://github.com/rd11490/NBA_Tutorials/tree/master/analyze_play_by_play).
The reconstruction and QUT methodology were inspired by the
[tomographic reconstruction paper](https://arxiv.org/pdf/2404.04455).
