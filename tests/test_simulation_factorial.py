"""Structural checks and a focused numerical regression; no simulation sweep."""
import ast
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scripts import simulation_factorial as study


class StudySetupTests(unittest.TestCase):
    def test_cleaned_source_loader_preserves_all_games_and_short_possessions(self):
        data = pd.DataFrame(dict(game_id=[1, 2], possession_number=[1, 1],
                                 scored=[0, 1], x=[1., 2.], y=[1., 2.],
                                 sustained_half_court_flag=[False, False]))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / study.SOURCE_CSV
            path.parent.mkdir(parents=True)
            data.to_csv(path, index=False)
            loaded = study.load_simulation_source(temp)
            pd.testing.assert_frame_equal(loaded, data)
            self.assertEqual(loaded.attrs['source_csv'], str(path.resolve()))
            self.assertEqual(len(loaded.attrs['source_sha256']), 64)
            data.loc[0, 'sustained_half_court_flag'] = True
            data.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'sustained_half_court_flag'):
                study.load_simulation_source(temp)

    def test_all_games_are_passed_to_pipeline_without_short_possession_filter(self):
        data = pd.DataFrame(dict(game_id=[1] * 24 + [2],
                                 possession_number=list(range(24)) + [0], scored=[0] * 25))
        profiles = {'reference': dict(movement_effects=np.zeros((20, 10)),
                                     end_effects=np.zeros((20, 10)))}
        class InspectedSource(Exception):
            pass
        def inspect_source(source, **kwargs):
            self.assertEqual(len(source), 25)
            self.assertEqual(kwargs['train_games'], [1, 2])
            raise InspectedSource()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(InspectedSource):
                study.run_factorial_experiments(
                    data, profiles, None, inspect_source, output_root=Path(temp) / 'job',
                    experiment_plan=study.build_experiment_plan(profiles).head(1),
                    n_simulations=1, save_plots=False)
            manifest = json.loads((Path(temp) / 'job/manifest.json').read_text())
            self.assertEqual(manifest['source_possessions'], 25)
            self.assertEqual(manifest['min_source_samples'], 1)

    def test_spline_failure_evidence_survives_temporary_directory_cleanup(self):
        import subprocess
        data = pd.DataFrame(dict(game_id=[1] * 25, possession_number=range(25), scored=[0] * 25))
        profiles = {'reference': dict(movement_effects=np.zeros((20, 10)), end_effects=np.zeros((20, 10)))}
        def build(*args, **kwargs):
            return dict(baseline_scoring_probabilities=data.assign(scoring_probability=.5),
                        sampled_binned_movement=data.assign(original_possession_number=range(25)))
        def bootstrap(data, config, seed, work, *args, **kwargs):
            (work / 'spline_failure.txt').write_text('actual bootstrap=289 iterations=200')
            (work / 'spline_failure.rds').write_bytes(b'fixture')
            return {}, {}, 0., 0.
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(study, '_check_r', return_value='Rscript'), \
             patch.object(study, '_bootstrap_pair', side_effect=bootstrap), \
             patch.object(study.subprocess, 'run', return_value=subprocess.CompletedProcess(
                 args=['Rscript'], returncode=1, stdout='', stderr='did not converge')):
            root = Path(temp) / 'job'
            with self.assertRaises(subprocess.CalledProcessError):
                study.run_factorial_experiments(data, profiles, None, build,
                    output_root=root, experiment_plan=study.build_experiment_plan(profiles).iloc[[1]],
                    n_simulations=1, save_plots=False)
            evidence = next(root.rglob('spline_failure.txt'))
            self.assertIn('bootstrap=289', evidence.read_text())
            self.assertEqual(evidence.with_suffix('.rds').read_bytes(), b'fixture')
            self.assertFalse(list(root.glob('paired_bootstraps_*')))

    def test_queue_continues_reported_failures_but_stops_execution_errors(self):
        from scripts.run_simulation_queue import terminal_row_state
        self.assertEqual(terminal_row_state(0, {"state": "complete"}), ("complete", True))
        self.assertEqual(terminal_row_state(1, {"state": "finished_with_failures"}),
                         ("finished_with_failures", True))
        for code, status in [(1, {}), (2, {"state": "running"}), (0, {"state": "running"})]:
            self.assertEqual(terminal_row_state(code, status), ("execution_error", False))

    def test_spline_only_export_never_fits_qut(self):
        boot = pd.DataFrame(dict(possession_number=[100000, 100001],
                                 scored=[0, 1], null_outcome=[1, 0]))
        X = csr_matrix([[1, 0] + [0] * 198, [0, 1] + [0] * 198])
        def forbidden(*args, **kwargs):
            self.fail("Spline-only execution must not fit or calibrate QUT.")
        fake_funcs = SimpleNamespace(
            grid=lambda frame: (X, np.array([0, 1]), np.zeros((1, 200))),
            iter_bootstrapped_datasets=lambda *args, **kwargs: iter([boot]),
            lambda_qut=forbidden, solve_infinity_norm=forbidden,
        )
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict("sys.modules", {"funcs": fake_funcs}), \
             patch.object(study, "N_BOOTSTRAPS", 1), \
             patch.object(study, "_qut_fit", forbidden):
            study._bootstrap_pair(pd.DataFrame(dict(actual_outcome=[0, 1])),
                                  SimpleNamespace(possessions_per_bootstrap=2, samples_per_possession=1),
                                  1, Path(temp), 1000, 2, methods=("splines",))
            np.testing.assert_array_equal(np.fromfile(Path(temp) / "y_actual.u8", dtype=np.uint8), [0, 1])
            np.testing.assert_array_equal(np.fromfile(Path(temp) / "y_null.u8", dtype=np.uint8), [1, 0])

    def test_default_calibration_count_matches_bootstrap_count(self):
        import inspect
        default = inspect.signature(study.run_factorial_experiments).parameters["mc_null"].default
        self.assertEqual(default, study.N_BOOTSTRAPS)
        notebook = json.loads(Path("Simulation_construction.ipynb").read_text(encoding="utf-8"))
        configuration = next("".join(cell["source"]) for cell in notebook["cells"]
                             if cell.get("id") == "factorial-configuration")
        self.assertIn("QUT_CALIBRATION_DRAWS = N_BOOTSTRAPS", configuration)

    def test_tv_of_median_map_is_not_median_bootstrap_tv(self):
        maps = np.zeros((3, 2, 2))
        maps[0, 0, 0] = 1
        maps[1, 0, 1] = 1
        maps[2, 1, 0] = 1
        np.testing.assert_array_equal(study.total_variation(maps), [2, 2, 2])
        self.assertEqual(float(study.total_variation(np.median(maps, axis=0))), 0)

    def test_lambda_histograms_share_bins_and_label_sample_counts(self):
        from funcs import summarize_lambda_max_analysis
        import matplotlib.pyplot as plt
        null = np.array([1., 2., 3.])
        bootstrap = np.array([10., 20., 30.])
        with patch.object(plt, "hist") as hist, patch.object(plt, "show"):
            summarize_lambda_max_analysis(20., null, bootstrap, plot=True)
            first, second = hist.call_args_list
            np.testing.assert_array_equal(first.kwargs["bins"], second.kwargs["bins"])
            self.assertLessEqual(first.kwargs["bins"][0], null.min())
            self.assertGreaterEqual(first.kwargs["bins"][-1], bootstrap.max())
            self.assertIn("n=3", first.kwargs["label"])
            self.assertIn("n=3", second.kwargs["label"])
        plt.close("all")

    def test_qut_grid_projection_remains_feasible_with_one_thread(self):
        from threadpoolctl import threadpool_limits
        from funcs import grid, solve_infinity_norm
        fixture = pd.DataFrame(dict(possession_number=[1, 2], x_bin=[0, 1],
                                    y_bin=[0, 1], scored=[0, 1]))
        _, _, D = grid(fixture)
        y = np.r_[np.zeros(100), np.ones(100)]
        with threadpool_limits(limits=1):
            w, value = solve_infinity_norm(y, np.eye(200), D, project_grad_h=True)
        # The balanced identity design has null p=.5. Its exact bottleneck is
        # 50 units of flow across the 10 edges between the two court halves.
        np.testing.assert_allclose(D.T @ w, y - .5, atol=1e-8)
        self.assertAlmostEqual(value, 5., places=7)

    def test_timing_pilot_selects_first_ten_rows_without_reducing_bootstraps(self):
        profiles = ["reference", "high_y_side", "low_y_side", "perimeter"]
        full = study.build_experiment_plan(profiles)
        selected = study.select_experiment_plan(profiles, full.head(10), 1)
        self.assertEqual(len(selected), 10)
        self.assertEqual(len(selected.drop_duplicates(study.CONFIG_COLUMNS)), 5)
        self.assertTrue(selected.n_simulations.eq(1).all())
        self.assertTrue(selected.n_bootstraps.eq(1000).all())
        self.assertTrue(full.n_simulations.eq(100).all())
        self.assertEqual(len(study.select_experiment_plan(profiles, full.head(9), 1)), 9)
        with self.assertRaises(ValueError):
            study.select_experiment_plan(profiles, full.head(10).assign(n_bootstraps=10), 1)

    def test_individual_simulation_indices_preserve_full_study_numbering(self):
        self.assertEqual(study.select_simulation_indices(100, [7]), [7])
        self.assertEqual(study.select_simulation_indices(3), [0, 1, 2])
        for bad in ([], [-1], [100], [1, 1], [True]):
            with self.assertRaises(ValueError):
                study.select_simulation_indices(100, bad)

    def test_qut_only_job_never_runs_splines_and_keeps_original_seed(self):
        plan = study.build_experiment_plan(["reference"]).head(1)
        data = pd.DataFrame(dict(game_id=[1] * 25, possession_number=range(25), scored=[0] * 25))
        profiles = {"reference": dict(movement_effects=np.zeros((20, 10)), end_effects=np.zeros((20, 10)))}
        binned = data.assign(original_possession_number=range(25), x_bin=1, y_bin=1)
        probabilities = data.assign(scoring_probability=.5)
        def build(*args, **kwargs):
            self.assertEqual(kwargs["random_state"], study.study_seed(142, 1, 25, 7))
            return dict(baseline_scoring_probabilities=probabilities,
                        sampled_binned_movement=binned)
        maps = {c: np.zeros((1, 20, 10)) for c in study.CONDITIONS}
        stats = {c: {} for c in study.CONDITIONS}
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(study, "_check_r") as check_r, \
             patch.object(study.subprocess, "run") as run_r, \
             patch.object(study, "_bootstrap_pair", return_value=(maps, stats, 1., 2.)) as bootstrap, \
             patch.object(study, "_save_result", return_value=3.):
            records, _ = study.run_factorial_experiments(
                data, profiles, [1], build, output_root=Path(temp) / "job",
                experiment_plan=plan, simulation_indices=[7], min_source_samples=1,
                save_plots=False,
            )
            check_r.assert_not_called()
            run_r.assert_not_called()
            self.assertEqual(bootstrap.call_args.kwargs["methods"], ("qut",))
            self.assertEqual(records.method.tolist(), ["qut"])
            self.assertEqual(records.simulation.tolist(), [8])
            self.assertEqual(records.trajectory_seed.iloc[0], study.study_seed(142, 1, 25, 7))
            manifest = json.loads((Path(temp) / "job/manifest.json").read_text())
            self.assertEqual(manifest["simulation_indices"], [7])
            self.assertEqual(manifest["methods"], ["qut"])

    def test_all_qut_logistic_constructors_disable_regularization(self):
        # Inspect every QUT constructor, including diagnostics and calibration,
        # without drawing null responses or fitting any model.
        tree = ast.parse(Path("funcs.py").read_text(encoding="utf-8"))
        checked = set()
        for function in tree.body:
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                        and node.func.id == "LogisticRegression"):
                    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
                    self.assertIn("penalty", keywords, function.name)
                    self.assertIsNone(ast.literal_eval(keywords["penalty"]), function.name)
                    checked.add(function.name)
        self.assertTrue({"lambda_qut", "solve_infinity_norm",
                         "diagnose_infinity_norm_feasibility",
                         "_fit_unpenalized_qut_null"}.issubset(checked))

    def test_full_factorial_plan(self):
        profiles = ["reference", "high_y_side", "low_y_side", "perimeter"]
        plan = study.build_experiment_plan(profiles)
        self.assertEqual(len(plan), 96)
        self.assertFalse(plan.duplicated().any())
        self.assertTrue(plan.groupby(["profile", "method"]).size().eq(12).all())
        self.assertEqual(set(plan.sampled_possessions), {25, 100, 200})
        self.assertEqual(set(plan.samples_per_possession), {50, 100})
        self.assertEqual(set(plan.possessions_per_bootstrap), {500, 1000})
        self.assertTrue(plan.n_bootstraps.eq(1000).all())
        self.assertTrue(plan.n_simulations.eq(100).all())

    def test_tv_on_known_surfaces(self):
        constant = np.ones((20, 10))
        step = constant.copy()
        step[10:, :] += 3  # Ten edges, each with a jump of three.
        np.testing.assert_allclose(study.total_variation([constant, step]), [0, 30])
        np.testing.assert_allclose(study.total_variation(step + 123), 30)

    def test_timing_summary_grouping(self):
        row = dict(profile="reference", sampled_possessions=25,
                   samples_per_possession=50, possessions_per_bootstrap=500,
                   method="qut", null_tv=0., actual_tv=10.,
                   method_seconds=2., shared_preparation_seconds=1.,
                   paired_simulation_seconds=5.)
        frame = pd.DataFrame([row, {**row, "method_seconds": 6.}])
        summary = study.summarize_repetitions(frame).iloc[0]
        self.assertEqual(summary.completed_simulations, 2)
        self.assertEqual(summary.method_seconds_min, 2)
        self.assertEqual(summary.method_seconds_max, 6)
        self.assertEqual(summary.method_seconds_range, 4)
        self.assertEqual(summary.method_seconds_mean, 4)
        self.assertAlmostEqual(summary.method_seconds_std, np.sqrt(8))

    def test_notebook_is_gated_and_has_no_old_execution_paths(self):
        nb = json.loads(Path("Simulation_construction.ipynb").read_text(encoding="utf-8"))
        joined = ""
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(line for line in cell["source"] if not line.startswith("%"))
            ast.parse(source)
            self.assertEqual(cell["outputs"], [])
            self.assertIsNone(cell["execution_count"])
            joined += source
        self.assertIn("RUN_FACTORIAL_EXPERIMENTS = False", joined)
        self.assertNotIn("analyze_tv_logistic_single_game(", joined)
        self.assertNotIn("RUN_INCREMENTAL_EXPERIMENTS", joined)

    def test_qut_and_spline_export_share_exact_design_and_labels(self):
        # A hand-written fixture, with sampling and every optimizer mocked out.
        boot = pd.DataFrame(dict(possession_number=[100000, 100001],
                                 scored=[0, 1], null_outcome=[1, 0]))
        X = csr_matrix([[1, 0] + [0] * 198, [0, 1] + [0] * 198])
        fake_funcs = SimpleNamespace(
            grid=lambda frame: (X, np.array([0, 1]), np.zeros((1, 200))),
            iter_bootstrapped_datasets=lambda *args, **kwargs: iter([boot, boot]),
            lambda_qut=lambda *args, **kwargs: (1., 2., [1., 2.]),
            solve_infinity_norm=lambda *args, **kwargs: (None, 3.),
        )
        seen = []
        def fake_fit(X, y, D, penalty):
            seen.append(y.copy())
            return np.zeros((20, 10))
        config = SimpleNamespace(possessions_per_bootstrap=2, samples_per_possession=1)
        with tempfile.TemporaryDirectory() as temp, \
             patch.dict("sys.modules", {"funcs": fake_funcs}), \
             patch.object(study, "N_BOOTSTRAPS", 2), \
             patch.object(study, "_qut_fit", fake_fit):
            data = pd.DataFrame(dict(actual_outcome=[0, 1], null_outcome=[1, 0]))
            maps, stats, _, _ = study._bootstrap_pair(data, config, 1, Path(temp), 2, 2)
            exported = np.fromfile(Path(temp) / "X.u8", dtype=np.uint8).reshape(2, 2, 200)
            np.testing.assert_array_equal(exported, np.stack([X.toarray()] * 2))
            for condition, labels in [("null", [1, 0]), ("actual", [0, 1])]:
                y = np.fromfile(Path(temp) / f"y_{condition}.u8", dtype=np.uint8)
                np.testing.assert_array_equal(y, labels * 2)
                self.assertEqual(maps[condition].shape, (2, 20, 10))
                np.testing.assert_array_equal(stats[condition]["lambda_max_bootstrap"], [2, 3])
            np.testing.assert_array_equal(seen, [[1, 0], [0, 1], [1, 0], [0, 1]])

    def test_result_archive_and_plot_files_without_fitting(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        def fake_plot(*args, **kwargs):
            plt.figure()
            plt.plot([0, 1], [0, 1])
            plt.show()
        def fake_summary(*args, **kwargs):
            fake_plot()
            return dict(ci=(1., 2.), p_value=.5)
        fake_funcs = SimpleNamespace(plot_three_maps=fake_plot,
                                     summarize_lambda_max_analysis=fake_summary)
        maps = np.zeros((2, 20, 10))
        stats = dict(lambda_qut=1., lambda_max_obs=2., lambda_null=np.array([1., 2.]),
                     lambda_max_bootstrap=np.array([2., 3.]))
        with tempfile.TemporaryDirectory() as temp, patch.dict("sys.modules", {"funcs": fake_funcs}):
            folder = Path(temp)
            self.assertEqual(study._save_result(folder, maps, stats, .05, "unused", True), 0.)
            with np.load(folder / "results.npz") as saved:
                self.assertEqual(saved["beta_samples"].shape, (2, 20, 10))
                self.assertEqual(saved["p_value"], .5)
                np.testing.assert_array_equal(saved["lambda_max_ci"], [1, 2])
            for name in ["pointwise_maps.png", "lambda_distributions.png"]:
                self.assertGreater((folder / name).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
