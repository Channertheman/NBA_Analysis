"""Check the published cohorts and paired study from CSVs without model fitting."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "25-source-possessions"
GROUP = ["samples", "draws", "profile", "scheme"]
METHODS = ["qut", "splines"]


def check_cohorts():
    expected = {
        "analysis_cohort": (355487, 882, 968, 454),
        "sustained_crossing_sensitivity": (315756, 820, 939, 442),
        "legacy_rule_sensitivity": (285462, 760, 903, 425),
        "half_court_filtered": (283972, 758, 901, 424),
    }
    keys = ["game_id", "possession_number"]
    for name, counts in expected.items():
        data = pd.read_csv(
            ROOT / "multi_game_data" / f"multi_game_data_{name}.csv",
            usecols=keys + ["points_scored", "scored"], dtype={"game_id": str},
        )
        possessions = data.drop_duplicates()
        if possessions.duplicated(keys).any() or possessions.isna().any().any():
            raise ValueError(f"{name}: missing or inconsistent possession outcomes")
        found = (len(data), len(possessions), possessions.points_scored.sum(),
                 possessions.scored.sum())
        if found != counts or possessions.game_id.nunique() != 10:
            raise ValueError(f"{name}: unexpected cohort totals {found}")
        print(f"{name}: {len(possessions)} possessions, {found[2]} points")


def check_plan(attempts):
    plan = pd.read_csv(ROOT / "Simulation_construction_plan.csv")
    runs = pd.read_csv(RESULTS / "source-runs.csv").set_index(GROUP, verify_integrity=True)
    if len(runs) != 32 or set(runs.index) != set(attempts.groupby(GROUP).groups):
        raise ValueError("Study groups differ from the published run index")
    for (samples, draws, profile, scheme), row in runs.iterrows():
        pair = plan.iloc[[int(i) - 1 for i in row.plan_rows.split()]]
        if (list(pair.method) != METHODS or not pair.profile.eq(profile).all()
                or not pair.sampled_possessions.eq(25).all()
                or not pair.samples_per_possession.eq(samples).all()
                or not pair.possessions_per_bootstrap.eq(draws).all()
                or not pair.n_simulations.eq(100).all()
                or not pair.n_bootstraps.eq(1000).all()
                or scheme not in {"Uniform", "Balanced"}):
            raise ValueError(f"Unexpected study plan rows {row.plan_rows}")


def check_recovery():
    attempts = pd.read_csv(RESULTS / "attempts.csv")
    check_plan(attempts)
    keys = GROUP + ["method"]
    published = pd.read_csv(RESULTS / "group-recovery.csv").set_index(keys, verify_integrity=True)
    ids = attempts.groupby(keys).simulation.apply(sorted)
    if (len(ids) != 64 or set(ids.index) != set(published.index)
            or any(values != list(range(1, 101)) for values in ids)):
        raise ValueError("Expected IDs 1 to 100 once per setting, scheme, profile and method")

    complete = attempts.status.eq("complete")
    if not attempts.status.isin(["complete", "failed"]).all():
        raise ValueError("Unexpected attempt status")
    for condition in ["planted", "null"]:
        cosine = attempts[f"{condition}_whole_grid_cosine"]
        leakage = attempts[f"{condition}_outside_energy_fraction"]
        if (not cosine.between(-1, 1).equals(complete)
                or not leakage.between(0, 1).equals(complete)
                or cosine[~complete].notna().any() or leakage[~complete].notna().any()):
            raise ValueError(f"Inconsistent {condition} metrics or failure records")
        attempts[condition] = cosine.clip(lower=0) * (1 - leakage)
        attempts[f"exceeds_{condition}"] = (
            attempts[f"{condition}_lambda_max"] > attempts[f"{condition}_lambda_qut"]
        )

    for key, rows in attempts.groupby(keys):
        saved = published.loc[key]
        fitted = rows[rows.status == "complete"]
        np.testing.assert_equal([len(rows), len(fitted), len(rows) - len(fitted)],
                                [saved.attempts, saved.completed, saved.failed])
        np.testing.assert_allclose(
            [fitted.planted.median(), fitted.null.median()],
            [saved.moderate_score_median, saved.moderate_score_null_median], atol=1e-8,
        )
        if key[-1] == "qut":
            for condition in ["planted", "null"]:
                np.testing.assert_equal(int(fitted[f"exceeds_{condition}"].sum()),
                                        int(saved[f"threshold_exceeds_{condition}"]))

    pairs = attempts.pivot(index=GROUP + ["simulation"], columns="method",
                           values=["planted", "planted_outside_energy_fraction"]).dropna()
    delta = pairs.xs("qut", axis=1, level=1) - pairs.xs("splines", axis=1, level=1)
    for key, rows in delta.groupby(level=GROUP):
        for method in METHODS:
            saved = published.loc[(*key, method)]
            np.testing.assert_allclose(
                [len(rows), (rows.planted > 1e-12).sum(), (rows.planted.abs() <= 1e-12).sum(),
                 rows.planted.median(), rows.planted_outside_energy_fraction.median()],
                [saved.both_completed, saved.qut_moderate_wins, saved.moderate_ties,
                 saved.median_qut_minus_spline_moderate, saved.median_qut_minus_spline_leakage],
                atol=1e-8, err_msg=str(key),
            )
    print(f"{len(attempts)} attempts, {len(pairs)} matched completions")
    print(f"Median QUT minus spline score {delta.planted.median():+.3f}, "
          f"leakage {delta.planted_outside_energy_fraction.median() * 100:+.1f} percentage points")
    qut = attempts[attempts.method == "qut"]
    print(f"QUT exceedances: {qut.exceeds_planted.sum()} planted, "
          f"{qut.exceeds_null.sum()} null, {len(qut)} each")


if __name__ == "__main__":
    check_cohorts()
    check_recovery()
