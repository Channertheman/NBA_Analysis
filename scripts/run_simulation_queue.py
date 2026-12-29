"""Freeze and queue selected parallel plan rows, with one four-worker pool at a time."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_status(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def terminal_row_state(returncode, status):
    state = status.get("state")
    if returncode == 0 and state == "complete":
        return state, True
    if returncode == 1 and state == "finished_with_failures":
        return state, True  # Document invalid repetitions and continue the requested rows.
    return "execution_error", False


def validate_balanced_sampling(root, code, workspace, setting):
    subprocess.run(
        [sys.executable, "-X", "utf8", str(code / "scripts/preflight_threat_sampling.py"),
         "--workspace", str(workspace), "--output", str(root / "sampling_preflight"),
         "--profile", setting['profile'], "--source-possessions", str(setting['sampled_possessions']),
         "--bootstrap-draws", str(setting['possessions_per_bootstrap']),
         "--tracking-samples", str(setting['samples_per_possession'])],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-rows", type=int, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--mc-null", type=int, default=1000)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--reference-run", type=Path)
    parser.add_argument("--sampling-scheme", choices=["uniform", "balanced_threat_time"], default="uniform")
    parser.add_argument("--workspace",type=Path,default=ROOT)
    parser.add_argument("--skip-simulation-plots", action="store_true")
    parser.add_argument("--defer-comparison", action="store_true")
    args = parser.parse_args()
    with (ROOT / "Simulation_construction_plan.csv").open(newline="", encoding="utf-8") as handle:
        full = list(csv.DictReader(handle))
    if (len(set(args.plan_rows)) != len(args.plan_rows)
            or any(not 1 <= row <= len(full) for row in args.plan_rows)):
        parser.error("Select unique, one-based rows within the plan.")
    if not 1 <= args.simulations <= 100 or not 1 <= args.workers <= 8 or args.mc_null < 1:
        parser.error("Use 1–100 repetitions, 1–8 workers, and a positive calibration count.")
    selected = [full[row - 1] for row in args.plan_rows]
    if args.sampling_scheme == "balanced_threat_time":
        from scripts.simulation_factorial import CONFIG_COLUMNS, supports_balanced_sampling
        if (len(selected) != 2 or [row["method"] for row in selected] != ["qut", "splines"]
                or not supports_balanced_sampling(selected[0])
                or any(selected[0][key] != selected[1][key] for key in CONFIG_COLUMNS)):
            parser.error("Balanced comparisons require a matched QUT and spline pair for one profile and setting.")
        if not args.reference_run:
            parser.error("The balanced comparison requires --reference-run.")
    if any(row["method"] == "splines" for row in selected):
        subprocess.run([args.rscript, "--vanilla", "-e",
                        "stopifnot(requireNamespace('mgcv', quietly=TRUE))"],
                       check=True, capture_output=True, text=True)
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    code = root / "code"
    (code / "scripts").mkdir(parents=True)
    (root / "logs").mkdir()
    files = ["funcs.py", "Simulation_construction.ipynb", "Simulation_construction_plan.csv",
             "scripts/simulation_factorial.py", "scripts/simulation_factorial_splines.R",
             "scripts/run_parallel_simulations.py", "scripts/run_simulation_queue.py"]
    if args.sampling_scheme == "balanced_threat_time":
        files += ["scripts/preflight_threat_sampling.py", "scripts/compare_sampling_runs.py",
                  "scripts/resume_simulation_queue.py", "scripts/plot_qut_vs_splines.py"]
    hashes = {}
    for name in files:
        shutil.copyfile(ROOT / name, code / name)
        hashes[name] = hashlib.sha256((code / name).read_bytes()).hexdigest()
    rows = [dict(plan_row=number, setting=setting, state="queued",
                 output_root=str(root / f"row_{number:02d}"))
            for number, setting in zip(args.plan_rows, selected)]
    manifest = dict(plan_rows=args.plan_rows, simulations_per_row=args.simulations,
                    workers_total=args.workers, numerical_threads_per_worker=1,
                    n_bootstraps=1000, mc_null=args.mc_null, sampling_scheme=args.sampling_scheme,
                    save_simulation_plots=not args.skip_simulation_plots, defer_comparison=args.defer_comparison,
                    workspace=str(args.workspace.resolve()),
                    rscript=args.rscript,
                    reference_run=str(args.reference_run.resolve()) if args.reference_run else None,
                    code_hashes=hashes, selected_rows=selected,
                    started_at_utc=datetime.now(timezone.utc).isoformat())
    write_status(root / "queue_manifest.json", manifest)
    if args.sampling_scheme == "balanced_threat_time":
        write_status(root / "queue_status.json", dict(state="validating_sampling", rows=rows,
                     requested_simulations=len(rows)*args.simulations, completed_simulations=0, failed_simulations=0,
                     updated_at_utc=datetime.now(timezone.utc).isoformat()))
        try:
            validate_balanced_sampling(root, code, args.workspace.resolve(), selected[0])
        except Exception as exc:
            write_status(root / "queue_status.json", dict(state="sampling_validation_failed", error=str(exc),
                         rows=rows, requested_simulations=len(rows)*args.simulations,
                         updated_at_utc=datetime.now(timezone.utc).isoformat()))
            raise
    started = time.perf_counter()
    def publish(state):
        for row in rows:
            status_path = Path(row["output_root"]) / "run_status.json"
            if status_path.exists():
                row["run_status"] = json.loads(status_path.read_text(encoding="utf-8"))
        write_status(root / "queue_status.json", dict(
            state=state, rows=rows, workers_total=args.workers,
            completed_simulations=sum(r.get("run_status", {}).get("completed_simulations", 0) for r in rows),
            failed_simulations=sum(r.get("run_status", {}).get("failed_simulations", 0) for r in rows),
            requested_simulations=len(rows) * args.simulations,
            batch_wall_seconds=time.perf_counter() - started,
            updated_at_utc=datetime.now(timezone.utc).isoformat(),
        ))
    publish("running")
    for row in rows:
        row["state"] = "running"
        publish("running")
        number = row["plan_row"]
        command = [sys.executable, "-u", str(code / "scripts/run_parallel_simulations.py"),
                   "--workspace", str(args.workspace.resolve()), "--output-root", row["output_root"],
                   "--plan-row", str(number), "--workers", str(args.workers),
                   "--simulations", str(args.simulations), "--mc-null", str(args.mc_null),
                   "--rscript", args.rscript, "--sampling-scheme", args.sampling_scheme]
        if args.skip_simulation_plots:
            command.append("--skip-simulation-plots")
        print(f"Starting plan row {number}: {row['setting']}", flush=True)
        with (root / "logs" / f"row_{number:02d}.stdout.log").open("w", encoding="utf-8") as stdout, \
             (root / "logs" / f"row_{number:02d}.stderr.log").open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=ROOT)
            row["launch_pid"] = process.pid
            while process.poll() is None:
                publish("running")
                time.sleep(10)
            publish("running")
            row["exit_code"] = process.returncode
        row["state"], may_continue = terminal_row_state(row["exit_code"], row.get("run_status", {}))
        print(f"Plan row {number}: {row['state']}", flush=True)
        if not may_continue:
            publish("execution_error")
            return 1
    failed = any(r["state"] != "complete" for r in rows)
    publish("finished_with_failures" if failed else "complete")
    if args.sampling_scheme == "balanced_threat_time" and args.reference_run and not args.defer_comparison:
        write_status(root / "comparison_status.json", dict(state="building"))
        with (root / "logs/comparison.log").open("w", encoding="utf8") as log:
            result = subprocess.run([sys.executable, "-X", "utf8", str(code / "scripts/compare_sampling_runs.py"),
                "--old-run", str(args.reference_run.resolve()), "--new-run", str(root),
                "--output", str(root / "comparison")], stdout=log, stderr=subprocess.STDOUT)
        write_status(root / "comparison_status.json", dict(state="complete" if result.returncode == 0 else "failed",
            exit_code=result.returncode, output=str(root / "comparison"), log=str(root / "logs/comparison.log")))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
