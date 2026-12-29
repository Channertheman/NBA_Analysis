"""Paired repeated-simulation study used by Simulation_construction.ipynb.

Importing this module or building a plan never loads data or fits a model.
The notebook supplies its existing trajectory/profile construction helpers.
"""
from __future__ import annotations

from contextlib import ExitStack
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import hashlib
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

N_SIMULATIONS = 100
N_BOOTSTRAPS = 1000
SOURCE_CSV = Path("multi_game_data/multi_game_data_sustained_crossing_sensitivity.csv")
MIN_SOURCE_SAMPLES = 1  # Tracking rows are resampled with replacement.
SAMPLED_POSSESSION_COUNTS = (25, 100, 200)
SAMPLES_PER_POSSESSION = (50, 100)
POSSESSIONS_PER_BOOTSTRAP = (500, 1000)
METHODS = ("qut", "splines")
CONDITIONS = ("null", "actual")
CONFIG_COLUMNS = ["profile", "sampled_possessions", "samples_per_possession",
                  "possessions_per_bootstrap"]
GROUP_COLUMNS = CONFIG_COLUMNS + ["method"]


def supports_balanced_sampling(setting):
    return (int(setting["sampled_possessions"]) in SAMPLED_POSSESSION_COUNTS
            and int(setting["samples_per_possession"]) in SAMPLES_PER_POSSESSION
            and int(setting["possessions_per_bootstrap"]) in POSSESSIONS_PER_BOOTSTRAP)


def load_simulation_source(workspace):
    """Load the cleaned sustained-crossing sensitivity cohort, with provenance."""
    path = (Path(workspace) / SOURCE_CSV).resolve()
    data = pd.read_csv(path)
    required = {"game_id", "possession_number", "scored", "x", "y", "sustained_half_court_flag"}
    if required.difference(data.columns):
        raise ValueError(f"Cleaned cohort missing columns: {sorted(required.difference(data.columns))}")
    if not data.sustained_half_court_flag.eq(False).all():
        raise ValueError("Sensitivity cohort contains invalid or flagged sustained_half_court_flag values.")
    data.attrs["source_csv"] = str(path)
    data.attrs["source_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def build_experiment_plan(profiles):
    """One row per profile/method/configuration; repetitions are an inner loop."""
    rows = []
    for profile, count, samples, possessions, method in product(
        profiles, SAMPLED_POSSESSION_COUNTS, SAMPLES_PER_POSSESSION,
        POSSESSIONS_PER_BOOTSTRAP, METHODS,
    ):
        rows.append(dict(profile=profile, sampled_possessions=count,
                         samples_per_possession=samples,
                         possessions_per_bootstrap=possessions, method=method,
                         n_simulations=N_SIMULATIONS, n_bootstraps=N_BOOTSTRAPS))
    return pd.DataFrame(rows)


def study_seed(seed, *parts):
    return int(np.random.SeedSequence([seed, *parts]).generate_state(1)[0])


def threat_catalog(binned, effects, threshold=.20):
    """Observed-time strata; each recorded frame represents 0.04 seconds."""
    if not 0 < threshold < 1:
        raise ValueError("Threat threshold must be between zero and one.")
    data = binned[["game_id", "possession_number", "x_bin", "y_bin"]].copy()
    data["positive"] = np.asarray(effects)[data.x_bin.to_numpy(), data.y_bin.to_numpy()] > 0
    table = data.groupby(["game_id", "possession_number"], sort=True).positive.agg(
        tracking_frames="size", high_threat_frames="sum").reset_index()
    table["observed_seconds"] = table.tracking_frames * .04
    table["high_threat_seconds"] = table.high_threat_frames * .04
    table["threat_time_share"] = table.high_threat_frames / table.tracking_frames
    table["high_threat"] = table.threat_time_share >= threshold
    return table


def balanced_source(source, catalog, count, simulation_index, seed):
    """Select unique source keys; simulation_index is zero-based."""
    high_count = count // 2 + int(count % 2 and simulation_index % 2 == 0)
    rng = np.random.default_rng(seed)
    parts = []
    for high, needed in [(True, high_count), (False, count-high_count)]:
        group = catalog.loc[catalog.high_threat.eq(high)]
        if len(group) < needed:
            raise ValueError(f"Threat group {high} has {len(group)} possessions; needs {needed}.")
        parts.append(group.iloc[rng.choice(len(group), needed, replace=False)])
    keys = pd.concat(parts, ignore_index=True)
    keys = keys.iloc[rng.permutation(len(keys))]
    selected = keys[["game_id", "possession_number"]].merge(
        source, on=["game_id", "possession_number"], validate="one_to_many")
    return selected


def select_experiment_plan(profiles, experiment_plan=None, n_simulations=N_SIMULATIONS):
    """Validate selected method rows while keeping all 1,000 bootstraps."""
    if not isinstance(n_simulations, int) or not 1 <= n_simulations <= N_SIMULATIONS:
        raise ValueError("n_simulations must be an integer between 1 and 100.")
    full = build_experiment_plan(profiles)
    plan = full if experiment_plan is None else experiment_plan.copy()
    if plan.empty or set(full.columns).difference(plan.columns):
        raise ValueError("The selected plan must be nonempty and contain all plan columns.")
    if plan.duplicated(GROUP_COLUMNS).any():
        raise ValueError("The selected plan contains duplicate method/configuration rows.")
    valid = set(map(tuple, full[GROUP_COLUMNS].to_numpy()))
    if not set(map(tuple, plan[GROUP_COLUMNS].to_numpy())).issubset(valid):
        raise ValueError("The selected plan contains settings outside the full study.")
    if not plan.n_bootstraps.eq(N_BOOTSTRAPS).all():
        raise ValueError("Timing pilots must retain all 1,000 bootstraps.")
    return plan.assign(n_simulations=n_simulations)


def select_simulation_indices(n_simulations, simulation_indices=None):
    indices = list(range(n_simulations) if simulation_indices is None else simulation_indices)
    if (not indices or len(indices) != len(set(indices))
            or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n_simulations
                   for i in indices)):
        raise ValueError("Simulation indices must be unique integers within the requested repetitions.")
    return indices


def total_variation(maps):
    """Anisotropic grid TV, on logit coefficients, over the full 20 x 10 court."""
    maps = np.asarray(maps)
    return (np.abs(np.diff(maps, axis=-2)).sum(axis=(-2, -1))
            + np.abs(np.diff(maps, axis=-1)).sum(axis=(-2, -1)))


def distribution_summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Summary requires nonempty finite values.")
    return dict(count=len(values), min=values.min(), max=values.max(),
                range=np.ptp(values), mean=values.mean(), median=np.median(values),
                std=values.std(ddof=1) if len(values) > 1 else np.nan,
                p05=np.quantile(values, .05), p25=np.quantile(values, .25),
                p75=np.quantile(values, .75), p95=np.quantile(values, .95))


def summarize_repetitions(records):
    """Only completed repetitions enter TV and timing summaries."""
    rows = []
    for keys, group in records.groupby(GROUP_COLUMNS, sort=False):
        row = dict(zip(GROUP_COLUMNS, keys))
        row["completed_simulations"] = len(group)
        for column in ("null_tv", "actual_tv", "method_seconds",
                       "shared_preparation_seconds", "paired_simulation_seconds"):
            row.update({f"{column}_{key}": value for key, value in
                        distribution_summary(group[column]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _qut_fit(X, y, D, penalty):
    """Same likelihood, anisotropic TV penalty and bounds as funcs.py."""
    import cvxpy as cvx
    beta = cvx.Variable(200)
    logits = X @ beta
    problem = cvx.Problem(
        cvx.Minimize(cvx.sum(cvx.logistic(logits) - cvx.multiply(y, logits))
                     + penalty * cvx.norm1(D @ beta)),
        [beta >= -10, beta <= 10],
    )
    try:
        problem.solve(solver=cvx.CLARABEL)
    except cvx.error.SolverError:
        pass
    if problem.status != cvx.OPTIMAL:
        print(f"  Retrying QUT fit with SCS (CLARABEL status: {problem.status})", flush=True)
        problem.solve(solver=cvx.SCS, eps=1e-6, max_iters=100000)
    if problem.status != cvx.OPTIMAL or beta.value is None:
        raise RuntimeError(f"QUT fit did not reach optimal status: {problem.status}")
    result = np.asarray(beta.value).reshape(20, 10)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite QUT coefficient map.")
    return result


def _check_r(rscript):
    resolved = shutil.which(str(rscript))
    if resolved is None and Path(rscript).is_file():
        resolved = str(Path(rscript).resolve())
    if resolved is None:
        raise FileNotFoundError("Set RSCRIPT to the installed Rscript executable.")
    subprocess.run([resolved, "--vanilla", "-e",
                    "stopifnot(requireNamespace('mgcv', quietly=TRUE))"],
                   check=True, capture_output=True, text=True)
    return resolved


def _bootstrap_pair(data, config, bootstrap_seed, work, mc_null, calibration_seed,
                    methods=METHODS):
    """Fit QUT and export identical X/y bootstrap slots for the spline runner."""
    from funcs import grid, iter_bootstrapped_datasets, lambda_qut, solve_infinity_norm
    n_bootstraps = N_BOOTSTRAPS
    maps = {c: np.empty((n_bootstraps, 20, 10)) for c in CONDITIONS}
    stats = {c: {"lambda_max_bootstrap": np.empty(n_bootstraps)} for c in CONDITIONS}
    qut_seconds = 0.0
    preparation_seconds = 0.0
    source = data.copy()
    source["scored"] = source["actual_outcome"]
    stream = iter_bootstrapped_datasets(
        source, n_bootstraps=n_bootstraps,
        n_possessions_per_bootstrap=int(config.possessions_per_bootstrap),
        samples_per_possession=int(config.samples_per_possession),
        min_samples_required=1, seed=bootstrap_seed, show_progress=False,
    )
    with ExitStack() as stack:
        export_splines = "splines" in methods
        x_file = stack.enter_context((work / "X.u8").open("wb")) if export_splines else None
        y_files = {c: stack.enter_context((work / f"y_{c}.u8").open("wb"))
                   for c in CONDITIONS} if export_splines else {}
        for index in range(n_bootstraps):
            started = perf_counter()
            boot = next(stream)
            X, actual_y, D = grid(boot)
            X = X.tocsr()
            null_y = (boot.groupby("possession_number", sort=True)["null_outcome"]
                      .first().to_numpy(dtype=np.int8))
            outcomes = dict(null=null_y, actual=actual_y)
            if export_splines:
                X.toarray().astype(np.uint8).tofile(x_file)
                for condition in CONDITIONS:
                    outcomes[condition].astype(np.uint8).tofile(y_files[condition])
            preparation_seconds += perf_counter() - started
            started = perf_counter()
            for condition_index, condition in enumerate(CONDITIONS):
                y = outcomes[condition]
                if np.unique(y).size != 2:
                    raise ValueError(f"{condition} bootstrap {index} has only one outcome class.")
                if "qut" not in methods:
                    continue
                result = stats[condition]
                if index == 0:
                    penalty, observed, null = lambda_qut(
                        X, y, D, MC=mc_null, stop_on_infeasible=True,
                        random_state=np.random.default_rng(
                            study_seed(calibration_seed, condition_index)),
                    )
                    if len(null) != mc_null:
                        raise RuntimeError("QUT calibration returned fewer draws than requested.")
                    result.update(lambda_qut=float(penalty), lambda_null=np.asarray(null),
                                  lambda_max_obs=float(observed))
                    value = observed
                else:
                    _, value = solve_infinity_norm(y, X, D, project_grad_h=True)
                if not np.isfinite(value):
                    raise RuntimeError("Non-finite bootstrap lambda_max.")
                result["lambda_max_bootstrap"][index] = value
                maps[condition][index] = _qut_fit(X, y, D, result["lambda_qut"])
            qut_seconds += perf_counter() - started
            if (index + 1) % 25 == 0:
                print(f"  Bootstrap stage: {index + 1}/{n_bootstraps} paired bootstraps; "
                      f"fit time {qut_seconds:.1f}s; preparation {preparation_seconds:.1f}s",
                      flush=True)
    return maps, stats, qut_seconds, preparation_seconds


def _save_result(folder, maps, stats, alpha, court_image_path, save_plots):
    import matplotlib.pyplot as plt
    from funcs import plot_three_maps, summarize_lambda_max_analysis
    folder.mkdir(parents=True, exist_ok=True)
    lower, median, upper = np.quantile(maps, [alpha / 2, .5, 1 - alpha / 2], axis=0)
    payload = dict(beta_samples=maps, logit_lo=lower, logit_med=median,
                   logit_hi=upper, bootstrap_tv=total_variation(maps),
                   median_map_tv=float(total_variation(median)), alpha=alpha, **stats)
    if "lambda_qut" in stats:
        with patch.object(plt, "show"):
            summary = summarize_lambda_max_analysis(
                stats["lambda_max_obs"], stats["lambda_null"],
                stats["lambda_max_bootstrap"], plot=save_plots,
            )
        payload.update(lambda_max_ci=np.asarray(summary["ci"]), p_value=summary["p_value"])
        if save_plots:
            plt.gcf().savefig(folder / "lambda_distributions.png", dpi=140, bbox_inches="tight")
            plt.close(plt.gcf())
    np.savez_compressed(folder / "results.npz", **payload)
    if save_plots:
        with patch.object(plt, "show"):
            plot_three_maps(lower, median, upper, court_image_path=court_image_path)
        plt.gcf().savefig(folder / "pointwise_maps.png", dpi=140, bbox_inches="tight")
        plt.close(plt.gcf())
    return float(payload["median_map_tv"])


def plot_tv_distributions(records, output_root):
    """One null-versus-actual histogram per profile/method/configuration."""
    import matplotlib.pyplot as plt
    folder = Path(output_root) / "tv_distributions"
    folder.mkdir(exist_ok=True)
    for keys, group in records.groupby(GROUP_COLUMNS, sort=False):
        fig, ax = plt.subplots(figsize=(7, 4))
        bins = np.histogram_bin_edges(np.r_[group.null_tv, group.actual_tv], bins=20)
        ax.hist(group.null_tv, bins=bins, alpha=.55, label="Null")
        ax.hist(group.actual_tv, bins=bins, alpha=.55, label="Planted profile")
        ax.set(xlabel="TV of bootstrap median logit map", ylabel="Simulations",
               title=" / ".join(map(str, keys)))
        ax.legend()
        fig.tight_layout()
        fig.savefig(folder / ("__".join(map(str, keys)) + ".png"), dpi=140)
        plt.close(fig)


def run_factorial_experiments(input_df, profiles, train_games, build_pipeline, *,
                              output_root, rscript="Rscript", seed=142,
                              baseline_probability=.30, min_source_samples=MIN_SOURCE_SAMPLES,
                              mc_null=N_BOOTSTRAPS, alpha=.05, save_plots=True,
                              court_image_path="court.jpg", experiment_plan=None,
                              n_simulations=N_SIMULATIONS, simulation_indices=None,
                              sampling_scheme="uniform", source_catalog=None):
    """Run selected methods/settings, optionally for specific simulation indices.

    A simulation is one freshly sampled trajectory pool, paired null/actual
    labels, and 1,000 matched bootstraps for the selected methods. TV is evaluated on
    the bootstrap median map; every bootstrap TV and coefficient map is saved.
    QUT calibration uses mc_null extra draws (separate from 100 repetitions).
    Failures are recorded and raised, never silently dropped or redrawn.
    """
    plan = select_experiment_plan(profiles, experiment_plan, n_simulations)
    indices = select_simulation_indices(n_simulations, simulation_indices)
    if sampling_scheme not in ("uniform", "balanced_threat_time"):
        raise ValueError("Unknown sampling scheme.")
    if sampling_scheme == "balanced_threat_time":
        if source_catalog is None or not all(map(supports_balanced_sampling, plan.to_dict("records"))):
            raise ValueError("Balanced sampling requires a threat catalog and a supported plan setting.")
    if "splines" in set(plan.method):
        rscript = _check_r(rscript)  # Fail before any expensive QUT fitting.
    if alpha != .05:
        raise ValueError("Existing lambda_qut fixes the null quantile at .95; use alpha=.05.")
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=False)  # Never overwrite a previous study.
    plan.to_csv(root / "experiment_plan.csv", index=False)
    # None means every game in the cleaned source; no historical training split.
    if train_games is None:
        train_games = sorted(input_df.game_id.unique().tolist())
    source = input_df[input_df.game_id.isin(train_games)].copy()
    counts = source.groupby(["game_id", "possession_number"])["scored"].transform("size")
    source = source.loc[counts >= min_source_samples].copy()
    if len(source[["game_id", "possession_number"]].drop_duplicates()) < plan.sampled_possessions.max():
        raise ValueError("Too few eligible distinct source possessions for the selected plan.")
    manifest = dict(seed=seed, n_simulations=n_simulations, n_bootstraps=N_BOOTSTRAPS,
                    simulation_indices=indices, methods=sorted(set(plan.method)),
                    planned_full_study_simulations=N_SIMULATIONS,
                    baseline_probability=baseline_probability, mc_null=mc_null,
                    qut_null_logistic_penalty=None,
                    qut_gradient_projection="pinv(D) @ D",
                    runtime_optimization=dict(grid="vectorized exact presence",tv_matrix="immutable cache",
                                              projection="content-keyed pinv(D) @ D cache"),
                    min_source_samples=min_source_samples, alpha=alpha,
                    null_model="Bernoulli baseline, zero planted spatial effects",
                    tv_definition="full-grid anisotropic TV of bootstrap median logit map",
                    spline_basis="mgcv thin-plate k=20, GCV.Cp, no intercept",
                    flip="no", train_games=list(map(int, train_games)),
                    source_csv=input_df.attrs.get("source_csv"),
                    source_sha256=input_df.attrs.get("source_sha256"),
                    source_possessions=len(source[["game_id", "possession_number"]].drop_duplicates()),
                    source_tracking_rows=len(source),
                    sampling_scheme=sampling_scheme,
                    threat_sampling=(dict(threshold=.20, frame_seconds=.04,
                        region="positive movement effects", even_policy="equal high and low quotas",
                        odd_policy="alternate which stratum gets the extra possession by simulation ID",
                        bootstrap="ordinary", high_pool=int(source_catalog.high_threat.sum()),
                        low_pool=int((~source_catalog.high_threat).sum()))
                        if sampling_scheme == "balanced_threat_time" else None),
                    timing="wall seconds; method includes both conditions and result exports; "
                           "shared preparation separate; paired simulation includes selected methods",
                    profiles={name: {key: np.asarray(value[key]).tolist()
                                     for key in ("movement_effects", "end_effects")}
                              for name, value in profiles.items()})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if source_catalog is not None:
        source_catalog.to_csv(root / "source_threat_catalog.csv", index=False)
    # R reads source incrementally; freeze it so local edits cannot affect a run.
    r_runner = root.resolve() / "simulation_factorial_splines.R"
    if "splines" in set(plan.method):
        shutil.copyfile(Path(__file__).with_name("simulation_factorial_splines.R"), r_runner)
    records = []
    configurations = plan.drop_duplicates(CONFIG_COLUMNS)
    for config in configurations.itertuples(index=False):
        selected = plan
        for column in CONFIG_COLUMNS:
            selected = selected.loc[selected[column] == getattr(config, column)]
        methods = tuple(selected.method)
        name = (f"{config.profile}__n{config.sampled_possessions}"
                f"__s{config.samples_per_possession}__p{config.possessions_per_bootstrap}")
        for simulation in indices:
            folder = root / name / f"simulation_{simulation + 1:03d}"
            folder.mkdir(parents=True)
            started = perf_counter()
            print(f"START {name} | simulation {simulation + 1}/{n_simulations}", flush=True)
            # No profile/method/bootstrap-size component in these seeds: trajectories
            # and uniform draws match across profiles and bootstrap configurations.
            trajectory_seed = study_seed(seed, 1, config.sampled_possessions, simulation)
            outcome_seed = study_seed(seed, 2, config.sampled_possessions, simulation)
            bootstrap_seed = study_seed(seed, 3, config.sampled_possessions, simulation,
                                        config.samples_per_possession, config.possessions_per_bootstrap)
            calibration_seed = study_seed(seed, 4, config.sampled_possessions, simulation,
                                          config.samples_per_possession, config.possessions_per_bootstrap)
            try:
                profile = profiles[config.profile]
                selected_source = (balanced_source(source, source_catalog, int(config.sampled_possessions),
                                                  simulation, trajectory_seed)
                                   if sampling_scheme == "balanced_threat_time" else source)
                built = build_pipeline(
                    selected_source, train_games=train_games, n_possessions=int(config.sampled_possessions),
                    movement_effects=profile["movement_effects"], end_effects=profile["end_effects"],
                    baseline_probability=baseline_probability, random_state=trajectory_seed, flip="no",
                )
                probabilities = built["baseline_scoring_probabilities"].sort_values("possession_number").copy()
                uniform = np.random.default_rng(outcome_seed).random(len(probabilities))
                probabilities["null_outcome"] = (uniform < baseline_probability).astype(np.int8)
                probabilities["actual_outcome"] = (uniform < probabilities.scoring_probability).astype(np.int8)
                probabilities.to_csv(folder / "possession_probabilities.csv", index=False)
                binned = built["sampled_binned_movement"]
                identities = binned[["game_id", "possession_number", "original_possession_number"]].drop_duplicates()
                if source_catalog is not None:
                    identities = identities.merge(source_catalog.rename(columns={"possession_number":"original_possession_number"}),
                        on=["game_id", "original_possession_number"], validate="one_to_one")
                identities.to_csv(folder / "sampled_possessions.csv", index=False)
                data = binned.merge(
                    probabilities[["game_id", "possession_number", "null_outcome", "actual_outcome"]],
                    on=["game_id", "possession_number"], validate="many_to_one",
                )
                if data.possession_number.nunique() != config.sampled_possessions:
                    raise RuntimeError("Source possession count changed during preparation.")
                prep_seconds = perf_counter() - started
                with tempfile.TemporaryDirectory(prefix="paired_bootstraps_", dir=root) as temp:
                    work = Path(temp)
                    qut_maps, qut_stats, qut_seconds, bootstrap_seconds = _bootstrap_pair(
                        data, config, bootstrap_seed, work, mc_null, calibration_seed, methods=methods)
                    prep_seconds += bootstrap_seconds
                    method_results = []
                    if "qut" in methods:
                        method_results.append(("qut", qut_maps, qut_stats, qut_seconds))
                    if "splines" in methods:
                        print("  Fitting splines on the identical paired bootstrap inputs...", flush=True)
                        method_start = perf_counter()
                        completed = subprocess.run(
                            [rscript, "--vanilla", str(r_runner), str(work),
                             str(N_BOOTSTRAPS), str(config.possessions_per_bootstrap)],
                            capture_output=True, text=True,
                        )
                        (folder / "spline_runner.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
                        for diagnostic in work.glob("spline_failure.*"):
                            shutil.copyfile(diagnostic, folder / diagnostic.name)
                        completed.check_returncode()
                        spline_maps = {c: np.loadtxt(work / f"maps_{c}.csv", delimiter=",")
                                       .reshape(N_BOOTSTRAPS, 20, 10) for c in CONDITIONS}
                        spline_stats = {}
                        for c in CONDITIONS:
                            diagnostics = pd.read_csv(work / f"diagnostics_{c}.csv")
                            diagnostics.to_csv(folder / f"spline_diagnostics_{c}.csv", index=False)
                            spline_stats[c] = {"smoothing_parameters": diagnostics.smoothing.to_numpy()}
                        spline_seconds = perf_counter() - method_start
                        method_results.append(("splines", spline_maps, spline_stats, spline_seconds))
                simulation_rows = []
                for method, maps, stats, seconds in method_results:
                    save_started = perf_counter()
                    tvs = {c: _save_result(folder / method / c, maps[c], stats[c], alpha,
                                          court_image_path, save_plots) for c in CONDITIONS}
                    row = {key: getattr(config, key) for key in CONFIG_COLUMNS}
                    row.update(method=method, simulation=simulation + 1, status="complete",
                               n_bootstraps=N_BOOTSTRAPS, null_tv=tvs["null"], actual_tv=tvs["actual"],
                               method_seconds=seconds + perf_counter() - save_started,
                               shared_preparation_seconds=prep_seconds, trajectory_seed=trajectory_seed,
                               outcome_seed=outcome_seed, bootstrap_seed=bootstrap_seed,
                               calibration_seed=calibration_seed, result_directory=str(folder / method))
                    simulation_rows.append(row)
                elapsed = perf_counter() - started
                for row in simulation_rows:
                    row["paired_simulation_seconds"] = elapsed
                records.extend(simulation_rows)
                pd.DataFrame(simulation_rows).to_csv(folder / "completed.csv", index=False)
                frame = pd.DataFrame(records)
                frame.to_csv(root / "simulation_results.csv", index=False)
                summarize_repetitions(frame).to_csv(root / "tv_and_timing_summary.csv", index=False)
                print(f"{name} | simulation {simulation + 1}/{n_simulations} | {elapsed:.2f} seconds", flush=True)
            except Exception as exc:
                (folder / "failure.json").write_text(json.dumps({
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed_seconds": perf_counter() - started,
                    "simulation": simulation + 1, "configuration": name,
                }, indent=2), encoding="utf-8")
                raise
    frame = pd.DataFrame(records)
    if save_plots:
        plot_tv_distributions(frame, root)
    return frame, summarize_repetitions(frame)
