"""Run a selected plan row in isolated processes with one BLAS thread each.

Example: python scripts/run_parallel_simulations.py --plan-row 1 --workers 4
         --simulations 100 --output-root profile_sim_results/parallel/first_row
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
import traceback

# Set these BEFORE importing NumPy, SciPy, sklearn, cvxpy, or notebook definitions.
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
for name in THREAD_ENV:
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTHONIOENCODING"] = "utf-8"
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

_WORKER = {}


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path, frame):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def initialize_worker(workspace, plan_row, n_simulations, rscript="Rscript", mc_null=1000,
                      sampling_scheme="uniform", save_simulation_plots=True):
    import pandas as pd
    from scripts.simulation_factorial import load_simulation_source
    from threadpoolctl import threadpool_limits
    # Also constrain already-loaded libraries; the environment controls new loads.
    _WORKER["thread_limiter"] = threadpool_limits(limits=1)
    notebook = json.loads((CODE_ROOT / "Simulation_construction.ipynb").read_text(encoding="utf-8"))
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if (cell.get("id") in {"factorial-imports", "factorial-helpers"}
                or source.startswith("SIMULATION_TRAIN_GAMES =")):
            source = "\n".join(line for line in source.splitlines() if not line.startswith("%"))
            exec(compile(source, "frozen notebook definitions", "exec"), namespace)
    workspace = Path(workspace)
    data = load_simulation_source(workspace)
    catalog = None
    if sampling_scheme == "balanced_threat_time":
        from scripts.simulation_factorial import threat_catalog
        catalog = threat_catalog(namespace["bin_and_flip"](data, flip="no"),
                                 namespace["simulation_profiles"][plan_row["profile"]]["movement_effects"])
    _WORKER.update(namespace=namespace, data=data, workspace=workspace,
                   plan=pd.DataFrame([plan_row]), n_simulations=n_simulations,
                   rscript=rscript, mc_null=mc_null, sampling_scheme=sampling_scheme, source_catalog=catalog,
                   save_simulation_plots=save_simulation_plots)


def execute_simulation(simulation_index, output_root):
    from threadpoolctl import threadpool_info, threadpool_limits
    from scripts.simulation_factorial import run_factorial_experiments
    root = Path(output_root)
    task_root = root / "simulations" / f"sim_{simulation_index + 1:03d}"
    log_path = root / "logs" / f"sim_{simulation_index + 1:03d}.log"
    namespace = _WORKER["namespace"]
    started = perf_counter()
    with log_path.open("w", encoding="utf-8", buffering=1) as log, \
            redirect_stdout(log), redirect_stderr(log), threadpool_limits(limits=1):
        try:
            pools = threadpool_info()
            if any(pool["num_threads"] != 1 for pool in pools):
                raise RuntimeError(f"Numerical thread limit was not applied: {pools}")
            print(f"Worker PID {os.getpid()}; simulation {simulation_index + 1}; thread pools {pools}", flush=True)
            records, _ = run_factorial_experiments(
                _WORKER["data"], namespace["simulation_profiles"], namespace["SIMULATION_TRAIN_GAMES"],
                namespace["build_baseline_scoring_pipeline"], output_root=task_root,
                court_image_path=str(_WORKER["workspace"] / "court.jpg"),
                experiment_plan=_WORKER["plan"], n_simulations=_WORKER["n_simulations"],
                simulation_indices=[simulation_index], rscript=_WORKER["rscript"],
                mc_null=_WORKER["mc_null"],
                sampling_scheme=_WORKER["sampling_scheme"], source_catalog=_WORKER["source_catalog"],
                save_plots=_WORKER.get("save_simulation_plots", True),
            )
            records["worker_pid"] = os.getpid()
            records["worker_total_seconds"] = perf_counter() - started
            records["numerical_threads"] = 1
            result = dict(status="complete", simulation=simulation_index + 1,
                          records=records.to_dict(orient="records"), worker_pid=os.getpid())
        except Exception as exc:
            traceback.print_exc()
            result = dict(status="failed", simulation=simulation_index + 1,
                          error=f"{type(exc).__name__}: {exc}", worker_pid=os.getpid(),
                          elapsed_seconds=perf_counter() - started, log=str(log_path))
        # The parent can aggregate checkpoints even if another worker fails.
        atomic_json(root / "checkpoints" / f"sim_{simulation_index + 1:03d}.json", result)
        return result


def snapshot_and_run(args):
    """Relaunch from a frozen source copy before spawning any worker."""
    root = args.output_root.resolve()
    if root.exists():
        raise FileExistsError(f"Use a new output directory: {root}")
    code = root / "code"
    (code / "scripts").mkdir(parents=True)
    names = ["funcs.py", "Simulation_construction.ipynb", "Simulation_construction_plan.csv",
             "scripts/simulation_factorial.py", "scripts/simulation_factorial_splines.R",
             "scripts/run_parallel_simulations.py"]
    hashes = {}
    for name in names:
        shutil.copyfile(CODE_ROOT / name, code / name)
        hashes[name] = hashlib.sha256((code / name).read_bytes()).hexdigest()
    atomic_json(root / "source_hashes.json", hashes)
    command = [sys.executable, "-u", str(code / "scripts/run_parallel_simulations.py"),
               "--frozen", "--workspace", str(args.workspace.resolve()),
               "--output-root", str(root), "--plan-row", str(args.plan_row),
               "--simulations", str(args.simulations), "--workers", str(args.workers),
               "--rscript", args.rscript, "--mc-null", str(args.mc_null),
               "--sampling-scheme", args.sampling_scheme]
    if args.skip_simulation_plots:
        command.append("--skip-simulation-plots")
    return subprocess.run(command).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-row", type=int, default=1)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--mc-null", type=int, default=1000,
                        help="Internal QUT calibration draws, separate from repetitions/bootstraps.")
    parser.add_argument("--workspace", type=Path, default=CODE_ROOT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--frozen", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--sampling-scheme", choices=["uniform", "balanced_threat_time"], default="uniform")
    parser.add_argument("--skip-simulation-plots", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.simulations <= 100 or not 1 <= args.workers <= (os.cpu_count() or 1):
        parser.error("Use 1–100 simulations and no more workers than available CPU cores.")
    if args.mc_null < 1:
        parser.error("--mc-null must be positive.")
    import pandas as pd
    from scripts.simulation_factorial import (
        select_experiment_plan, summarize_repetitions, plot_tv_distributions, supports_balanced_sampling,
    )
    full = pd.read_csv(CODE_ROOT / "Simulation_construction_plan.csv")
    if not 1 <= args.plan_row <= len(full):
        parser.error("--plan-row must identify a row in the plan (one-based).")
    plan = select_experiment_plan(full.profile.unique(), full.iloc[[args.plan_row - 1]], args.simulations)
    if args.sampling_scheme == "balanced_threat_time" and not supports_balanced_sampling(plan.iloc[0]):
        parser.error("Balanced sampling requires a supported source count, tracking sample count, and draw count.")
    if "splines" in set(plan.method):
        from scripts.simulation_factorial import _check_r
        args.rscript = _check_r(args.rscript)
    if not args.frozen:
        return snapshot_and_run(args)
    root = args.output_root.resolve()
    for name in ("logs", "checkpoints", "simulations"):
        (root / name).mkdir(exist_ok=False)
    plan_row = plan.iloc[0].to_dict()
    atomic_csv(root / "experiment_plan.csv", plan)
    manifest = dict(plan_row_number=args.plan_row, selected_setting=plan_row,
                    workers=args.workers, numerical_threads_per_worker=1,
                    seed=142, n_bootstraps=1000, qut_null_logistic_penalty=None,
                    mc_null=args.mc_null, rscript=args.rscript, sampling_scheme=args.sampling_scheme,
                    qut_gradient_projection="pinv(D) @ D",
                    conditions=["null", "actual"], save_simulation_plots=not args.skip_simulation_plots,
                    started_at_utc=datetime.now(timezone.utc).isoformat(),
                    source_code="code/", workspace=str(args.workspace.resolve()),
                    python=sys.version, supervisor_pid=os.getpid(),
                    timing="Per-simulation wall times reflect concurrency; batch_wall_seconds measures total elapsed time.")
    atomic_json(root / "manifest.json", manifest)
    started = perf_counter()
    records, failures = [], []
    def publish(state):
        elapsed = perf_counter() - started
        if records:
            frame = pd.DataFrame(records).sort_values("simulation")
            atomic_csv(root / "simulation_results.csv", frame)
            atomic_csv(root / "tv_and_timing_summary.csv", summarize_repetitions(frame))
        atomic_json(root / "run_status.json", dict(
            state=state, completed_simulations=len(records), failed_simulations=len(failures),
            requested_simulations=args.simulations, workers=args.workers,
            batch_wall_seconds=elapsed, supervisor_pid=os.getpid(),
            updated_at_utc=datetime.now(timezone.utc).isoformat(), failures=failures,
        ))
    publish("running")
    print(f"Starting {args.simulations} simulations for plan row {args.plan_row}; "
          f"{args.workers} worker processes, 1 numerical thread each.", flush=True)
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(str(args.workspace.resolve()), plan_row, args.simulations, args.rscript, args.mc_null,
                  args.sampling_scheme, not args.skip_simulation_plots),
    ) as pool:
        pending = {pool.submit(execute_simulation, index, str(root)): index
                   for index in range(args.simulations)}
        while pending:
            done, _ = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = dict(status="failed", simulation=index + 1,
                                  error=f"{type(exc).__name__}: {exc}")
                if result["status"] == "complete":
                    records.extend(result["records"])
                else:
                    failures.append(result)
                print(f"Simulation {index + 1}: {result['status']}; "
                      f"completed {len(records)}/{args.simulations}, failed {len(failures)}; "
                      f"batch wall {perf_counter() - started:.1f}s", flush=True)
            publish("running")
    if records:
        plot_tv_distributions(pd.DataFrame(records), root)
    publish("complete" if not failures else "finished_with_failures")
    print(f"Finished: {len(records)} completed, {len(failures)} failed. Results: {root}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
