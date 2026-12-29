"""Sampling-only audit of all 100 repetitions in a profile; no optimizer calls."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd


def audit(workspace, output, profile_name='reference', bootstrap_draws=500, tracking_samples=50,
          source_possessions=25):
    from scripts.run_parallel_simulations import initialize_worker, _WORKER
    from scripts.simulation_factorial import balanced_source, study_seed
    plans=pd.read_csv(Path(__file__).resolve().parents[1]/'Simulation_construction_plan.csv')
    plan=plans.loc[plans.profile.eq(profile_name) & plans.sampled_possessions.eq(source_possessions)
                   & plans.samples_per_possession.eq(tracking_samples)
                   & plans.possessions_per_bootstrap.eq(bootstrap_draws)
                   & plans.method.eq('qut')].iloc[0].to_dict()
    initialize_worker(workspace,plan,100,sampling_scheme='balanced_threat_time')
    data=_WORKER['data']; catalog=_WORKER['source_catalog']; ns=_WORKER['namespace']
    profile=ns['simulation_profiles'][profile_name]; builder=ns['build_baseline_scoring_pipeline']
    def build(source,n,seed):
        return builder(source,train_games=sorted(data.game_id.unique()),n_possessions=n,
                       movement_effects=profile['movement_effects'],end_effects=profile['end_effects'],
                       baseline_probability=.3,random_state=seed,flip='no')
    full=build(data,len(catalog),0)['baseline_scoring_probabilities']
    summaries=[]; selected=[]
    identity_columns = ['game_id', 'possession_number']
    for i in range(100):
        seed=study_seed(142,1,source_possessions,i)
        source=balanced_source(data,catalog,source_possessions,i,seed)
        keys=source[identity_columns].drop_duplicates().merge(catalog, on=identity_columns, validate='one_to_one')
        expected_high = (source_possessions + 1) // 2 if i % 2 == 0 else source_possessions // 2
        if len(keys) != source_possessions or int(keys.high_threat.sum()) != expected_high:
            raise ValueError(f'Balanced quota failed for simulation {i + 1}.')
        b=build(source,source_possessions,seed)
        p=b['baseline_scoring_probabilities'].sort_values('possession_number').copy()
        p['simulation']=i+1
        u=np.random.default_rng(study_seed(142,2,source_possessions,i)).random(source_possessions)
        p['null_outcome']=(u<.3).astype(int);p['actual_outcome']=(u<p.scoring_probability).astype(int)
        selected.append(p)
        uniform=build(data,source_possessions,seed)['baseline_scoring_probabilities']
        summaries.append(dict(simulation=i+1,high=int(keys.high_threat.sum()),low=int((~keys.high_threat).sum()),
                              balanced_mean=p.scoring_probability.mean(),uniform_mean=uniform.scoring_probability.mean(),
                              balanced_saturated=p.scoring_probability.eq(1).sum(),uniform_saturated=uniform.scoring_probability.eq(1).sum()))
    # Same deterministic catalog and selection under the spline initializer.
    qut_catalog=catalog.copy()
    initialize_worker(workspace,dict(plan,method='splines'),100,sampling_scheme='balanced_threat_time')
    pd.testing.assert_frame_equal(qut_catalog,_WORKER['source_catalog'])
    for i in range(100):
        seed = study_seed(142, 1, source_possessions, i)
        pd.testing.assert_frame_equal(
            balanced_source(data, qut_catalog, source_possessions, i, seed),
            balanced_source(_WORKER['data'], _WORKER['source_catalog'], source_possessions, i, seed),
        )
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    catalog.to_csv(output/'source_threat_catalog.csv',index=False)
    pd.DataFrame(summaries).to_csv(output/'sampling_summary.csv',index=False)
    pd.concat(selected).to_csv(output/'expected_simulated_outcomes.csv',index=False)
    full.to_csv(output/'full_source_probabilities.csv',index=False)
    summary=pd.DataFrame(summaries)
    report=dict(profile=profile_name,source_possessions=source_possessions,
                bootstrap_draws=bootstrap_draws,tracking_samples=tracking_samples,
                passed=True,simulations_checked=100,
                high_pool=int(catalog.high_threat.sum()),low_pool=int((~catalog.high_threat).sum()),
                high_draws=int(summary.high.sum()),low_draws=int(summary.low.sum()),
                balanced_probability_mean=summary.balanced_mean.mean(),uniform_probability_mean=summary.uniform_mean.mean(),
                balanced_saturated=int(summary.balanced_saturated.sum()),uniform_saturated=int(summary.uniform_saturated.sum()),
                source_sha256=data.attrs['source_sha256'],matched_methods_verified=True)
    (output/'validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--profile',default='reference',choices=['reference','high_y_side','low_y_side','perimeter'])
    parser.add_argument('--bootstrap-draws',type=int,choices=[500,1000],default=500)
    parser.add_argument('--tracking-samples',type=int,choices=[50,100],default=50)
    parser.add_argument('--source-possessions',type=int,choices=[25,100,200],default=25)
    args=parser.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    audit(args.workspace,args.output,args.profile,args.bootstrap_draws,args.tracking_samples,args.source_possessions)
