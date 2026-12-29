"""Resume unfinished repetitions from a frozen queue without replacing results."""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import subprocess
from time import perf_counter
import zipfile

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['MPLBACKEND'] = 'Agg'


def initialize_frozen(code, workspace, setting, count, rscript, mc_null, sampling_scheme="uniform",
                      save_simulation_plots=True):
    sys.path.insert(0, code)
    from scripts.run_parallel_simulations import initialize_worker
    options = {}
    if sampling_scheme != "uniform":
        options['sampling_scheme'] = sampling_scheme
    if not save_simulation_plots:
        options['save_simulation_plots'] = False
    initialize_worker(workspace, setting, count, rscript, mc_null, **options)


def execute_frozen(index, output):
    from scripts.run_parallel_simulations import execute_simulation
    return execute_simulation(index, output)


def collect_results(row_root, count):
    """Read atomic checkpoints; recover a finished export if power cut before checkpoint."""
    import pandas as pd
    roots = [row_root] + sorted((row_root / 'resume_attempts').glob('*'))
    results = {}
    for base in roots:
        for path in sorted((base / 'checkpoints').glob('sim_*.json')):
            item = json.loads(path.read_text(encoding='utf8'))
            number = item['simulation']
            if number in results or not 1 <= number <= count:
                raise ValueError(f'Duplicate or invalid checkpoint: {path}')
            if item['status'] not in ('complete', 'failed'):
                raise ValueError(f'Unrecognized checkpoint: {path}')
            results[number] = item
        for path in sorted((base / 'simulations').glob('sim_*/*/simulation_*/completed.csv')):
            frame = pd.read_csv(path)
            if len(frame) != 1:
                raise ValueError(f'Unexpected completion record: {path}')
            number = int(frame.iloc[0].simulation)
            if number not in results:
                results[number] = dict(status='complete', simulation=number,
                                       records=frame.to_dict(orient='records'), recovered_from=str(path))
    for number, item in results.items():
        if not 1 <= number <= count:
            raise ValueError(f'Invalid simulation number: {number}')
        if item['status'] == 'complete':
            if len(item['records']) != 1 or int(item['records'][0]['simulation']) != number:
                raise ValueError(f'Invalid completion checkpoint: {number}')
            folder = Path(item['records'][0]['result_directory'])
            for condition in ('null', 'actual'):
                with zipfile.ZipFile(folder / condition / 'results.npz') as archive:
                    if 'beta_samples.npy' not in archive.namelist():
                        raise ValueError(f'Missing coefficient maps: {folder}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--session-root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use 1–8 workers.')
    root, session = args.run_root.resolve(), args.session_root.resolve()
    if not session.is_relative_to(root / 'resume_sessions'):
        raise ValueError('Resume session must be inside this run.')
    import psutil
    for process in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            argv = process.info['cmdline'] or []
            if (process.pid != os.getpid() and (process.info['name'] or '').lower() in ('python.exe', 'pythonw.exe')
                    and any(Path(a).name in ('run_simulation_queue.py', 'run_parallel_simulations.py', 'resume_supervisor.py') for a in argv)
                    and any(str(root).lower() in a.lower() for a in argv)):
                raise RuntimeError(f'A runner is already active for this queue: {process.pid}')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    manifest = json.loads((root / 'queue_manifest.json').read_text())
    code = root / 'code'
    for name, expected in manifest['code_hashes'].items():
        if hashlib.sha256((code / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen code changed: {name}')
    sys.path.insert(0, str(code))
    import pandas as pd
    from scripts.run_parallel_simulations import atomic_json, atomic_csv
    from scripts.simulation_factorial import load_simulation_source, summarize_repetitions, plot_tv_distributions
    queue = json.loads((root / 'queue_status.json').read_text())
    (session / 'previous_queue_status.json').write_text(json.dumps(queue, indent=2))
    if (manifest.get('sampling_scheme') == 'balanced_threat_time'
            and queue['state'] in ('validating_sampling', 'sampling_validation_failed')):
        from scripts.run_simulation_queue import validate_balanced_sampling
        preflight = root / 'sampling_preflight'
        if not (preflight / 'validation.json').is_file():
            if preflight.exists():
                preflight.rename(session / 'partial_sampling_preflight')
            validate_balanced_sampling(root, code, manifest['workspace'], manifest['selected_rows'][0])
    row_manifests = {}
    for row in queue['rows']:
        folder=Path(row['output_root']);path=folder/'manifest.json'
        if path.exists():
            row_manifests[row['plan_row']]=json.loads(path.read_text())
        else:
            # Outage between queue rows: preserve finished rows and initialize only the queued row.
            folder.mkdir(parents=True,exist_ok=True)
            for name in ['logs','checkpoints','simulations']:(folder/name).mkdir(exist_ok=True)
            setting={k:(int(v) if k not in ['profile','method'] else v) for k,v in row['setting'].items()}
            info=dict(selected_setting=setting,workspace=manifest['workspace'],
                rscript=manifest.get('rscript','Rscript'),
                mc_null=manifest['mc_null'],sampling_scheme=manifest.get('sampling_scheme','uniform'))
            atomic_json(path,info);atomic_csv(folder/'experiment_plan.csv',pd.DataFrame([setting]))
            row_manifests[row['plan_row']]=info
            row['run_status']=dict(state='queued',batch_wall_seconds=0,completed_simulations=0,failed_simulations=0)
    workspace = Path(next(iter(row_manifests.values()))['workspace'])
    source = load_simulation_source(workspace)
    for r in queue['rows']:
        for path in (Path(r['output_root']) / 'simulations').glob('sim_*/manifest.json'):
            old = json.loads(path.read_text())
            if old['source_sha256'] != source.attrs['source_sha256']:
                raise ValueError('Source dataset changed since the interrupted run.')
    all_results = {r['plan_row']: collect_results(Path(r['output_root']), manifest['simulations_per_row']) for r in queue['rows']}
    for row in queue['rows']:
        for number,result in all_results[row['plan_row']].items():
            if result.get('recovered_from'):
                atomic_json(Path(row['output_root'])/'checkpoints'/f'sim_{number:03d}.json',result)
    atomic_json(session / 'resume_manifest.json', dict(
        resumed_at_utc=datetime.now(timezone.utc).isoformat(), supervisor_pid=os.getpid(),
        workers=args.workers, frozen_code=str(code), source_sha256=source.attrs['source_sha256'],
        pending={str(k): [n for n in range(1, manifest['simulations_per_row'] + 1) if n not in v] for k,v in all_results.items()},
        retained={str(k): {str(n): v[n]['status'] for n in v} for k,v in all_results.items()}))
    prior_queue_seconds = queue.get('batch_wall_seconds',0)
    session_started = perf_counter()
    def publish_queue(state):
        queue.update(state=state, supervisor_pid=os.getpid(), resume_session=str(session),
                     workers_total=args.workers,
                     completed_simulations=sum(r.get('run_status', {}).get('completed_simulations', 0) for r in queue['rows']),
                     failed_simulations=sum(r.get('run_status', {}).get('failed_simulations', 0) for r in queue['rows']),
                     batch_wall_seconds=prior_queue_seconds + perf_counter() - session_started,
                     timing='Accumulated running wall time; excludes power-outage downtime.',
                     updated_at_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(root / 'queue_status.json', queue)
    for row in queue['rows']:
        row_root = Path(row['output_root'])
        results = all_results[row['plan_row']]
        count = manifest['simulations_per_row']
        missing = [n - 1 for n in range(1, count + 1) if n not in results]
        if not missing:
            failures = [v for v in results.values() if v['status'] == 'failed']
            state = 'finished_with_failures' if failures else 'complete'
            row['state'] = state
            row['exit_code'] = 1 if failures else 0
            row['run_status'].update(state=state, completed_simulations=count-len(failures),
                                     failed_simulations=len(failures), failures=failures)
            atomic_json(row_root / 'run_status.json', row['run_status'])
            continue
        attempt = row_root / 'resume_attempts' / session.name
        for name in ('logs', 'checkpoints', 'simulations'):
            (attempt / name).mkdir(parents=True, exist_ok=False)
        previous = (json.loads((row_root / 'run_status.json').read_text()) if (row_root/'run_status.json').exists()
                    else dict(state='queued',batch_wall_seconds=0,completed_simulations=0,failed_simulations=0))
        atomic_json(session / f"previous_row_{row['plan_row']:02d}_status.json", previous)
        row_started = perf_counter()
        def publish_row(state):
            records = [record for n in sorted(results) if results[n]['status'] == 'complete' for record in results[n]['records']]
            failures = [results[n] for n in sorted(results) if results[n]['status'] == 'failed']
            if records:
                frame = pd.DataFrame(records).sort_values('simulation')
                atomic_csv(row_root / 'simulation_results.csv', frame)
                atomic_csv(row_root / 'tv_and_timing_summary.csv', summarize_repetitions(frame))
            status = dict(state=state, completed_simulations=len(records), failed_simulations=len(failures),
                          requested_simulations=count, workers=args.workers, failures=failures,
                          batch_wall_seconds=previous['batch_wall_seconds'] + perf_counter() - row_started,
                          supervisor_pid=os.getpid(), updated_at_utc=datetime.now(timezone.utc).isoformat(),
                          resume_attempt=str(attempt), timing='Accumulated running wall time; outage excluded.')
            atomic_json(row_root / 'run_status.json', status)
            row.update(state=state, run_status=status, launch_pid=os.getpid())
            publish_queue('running')
        publish_row('running')
        settings = row_manifests[row['plan_row']]
        print(f"Resuming row {row['plan_row']}: {len(missing)} unfinished simulations; {len(results)} retained.", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                initializer=initialize_frozen, initargs=(str(code), str(workspace), settings['selected_setting'],
                                                        count, settings['rscript'], settings['mc_null'],
                                                        settings.get('sampling_scheme','uniform'),
                                                        manifest.get('save_simulation_plots',True))) as pool:
            pending = {pool.submit(execute_frozen, n, str(attempt)): n for n in missing}
            while pending:
                done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    n = pending.pop(future)
                    # A broken pool is an execution interruption, not a failed simulation.
                    result = future.result()
                    results[n + 1] = result
                    print(f"Simulation {n+1}: {result['status']}", flush=True)
                publish_row('running')
        state = 'finished_with_failures' if any(v['status']=='failed' for v in results.values()) else 'complete'
        publish_row(state)
        row['exit_code'] = 1 if state == 'finished_with_failures' else 0
        records = [record for v in results.values() if v['status']=='complete' for record in v['records']]
        if records:
            plot_tv_distributions(pd.DataFrame(records), row_root)
    publish_queue('finished_with_failures' if any(r['state']=='finished_with_failures' for r in queue['rows']) else 'complete')
    if (manifest.get('sampling_scheme')=='balanced_threat_time' and manifest.get('reference_run')
            and not manifest.get('defer_comparison',False)):
        output=root/'comparison'
        if not output.exists():
            atomic_json(root/'comparison_status.json',dict(state='building'))
            with (session/'comparison.log').open('w',encoding='utf8') as log:
                result=subprocess.run([sys.executable,'-X','utf8',str(code/'scripts/compare_sampling_runs.py'),
                    '--old-run',manifest['reference_run'],'--new-run',str(root),'--output',str(output)],
                    stdout=log,stderr=subprocess.STDOUT)
            atomic_json(root/'comparison_status.json',dict(state='complete' if result.returncode==0 else 'failed',
                        exit_code=result.returncode,output=str(output),log=str(session/'comparison.log')))


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
