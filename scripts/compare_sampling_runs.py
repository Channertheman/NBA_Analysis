"""Compare frozen uniform and balanced runs from checkpoints, without fitting."""
import argparse
import json
from pathlib import Path
import sys
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.resume_simulation_queue import collect_results
from plot_qut_vs_splines import _metric_values, _draw_support_outline

METRICS=['whole_grid_cosine','support_cosine','light_score','moderate_score','outside_energy_fraction']


def collect(run,scheme):
    metrics=[]; probabilities=[]; outcomes=[]; completions=[]; maps={}; targets={}; identities={}; manifests=[]
    for row_root in sorted(run.glob('row_*')):
        setting=pd.read_csv(row_root/'experiment_plan.csv').iloc[0]
        method=setting.method;row=row_root.name
        results=collect_results(run/row,100)
        failures=[dict(scheme=scheme,method=method,**r) for r in results.values() if r['status']=='failed']
        outcomes.extend(failures)
        completions.append(dict(scheme=scheme,method=method,complete=sum(r['status']=='complete' for r in results.values()),
            failed=len(failures),pending=100-len(results)))
        for p in (run/row).rglob('possession_probabilities.csv'):
            sim=int(p.parent.name.rsplit('_',1)[1]); data=pd.read_csv(p)
            key=(scheme,method,sim)
            identity_path = p.with_name('sampled_possessions.csv')
            ids = pd.read_csv(identity_path) if identity_path.is_file() else pd.DataFrame()
            if len(ids)!=setting.sampled_possessions or not {'game_id','possession_number','original_possession_number'}.issubset(ids.columns):
                print(f'Skipping unfinished source-identity export: {p.parent}',flush=True)
                continue
            if key in identities:
                # Interrupted attempts may have exported these before the outage.
                pd.testing.assert_frame_equal(identities[key][0],data)
                pd.testing.assert_frame_equal(identities[key][1],ids)
                continue
            identities[key]=(data,ids)
            probabilities.append(dict(scheme=scheme,method=method,simulation=sim,mean_probability=data.scoring_probability.mean(),
                saturated_fraction=data.scoring_probability.eq(1).mean(),actual_score_rate=data.actual_outcome.mean(),
                null_score_rate=data.null_outcome.mean(),probability_path=str(p)))
        for sim,result in results.items():
            if result['status']!='complete': continue
            record=result['records'][0]; folder=Path(record['result_directory'])
            manifest=json.loads((folder.parents[2]/'manifest.json').read_text());manifests.append(manifest)
            target=np.asarray(manifest['profiles'][record['profile']]['movement_effects']);targets[scheme,sim]=target
            for condition in ['actual','null']:
                with np.load(folder/condition/'results.npz',allow_pickle=False) as a:
                    assert np.isclose(a['alpha'],.05)
                    for map_key in ['logit_lo','logit_med','logit_hi']:
                        raw=a[map_key];m=_metric_values(target,raw)
                        maps[scheme,method,sim,condition,map_key]=raw.copy()
                        metrics.append(dict(scheme=scheme,method=method,simulation=sim,condition=condition,map_key=map_key,
                            **{k:float(getattr(m,k)) for k in METRICS},
                            tv=float(abs(np.diff(raw,axis=0)).sum()+abs(np.diff(raw,axis=1)).sum()),
                            adjusted_l2=float(np.linalg.norm(m.adjusted)),raw_min=raw.min(),raw_max=raw.max(),
                            method_seconds=record['method_seconds'],paired_simulation_seconds=record['paired_simulation_seconds'],
                            source_results=str(folder/condition/'results.npz')))
    for sim in range(1,101):
        keys=[(scheme,m,sim) for m in ['qut','splines']]
        if all(k in identities for k in keys):
            for i in (0,1):pd.testing.assert_frame_equal(identities[keys[0]][i],identities[keys[1]][i])
    return metrics,probabilities,outcomes,completions,maps,targets,manifests


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--old-run',type=Path,required=True);p.add_argument('--new-run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--renderer-smoke-test',action='store_true')
    args=p.parse_args()
    settings = pd.concat([pd.read_csv(path) for run in (args.old_run, args.new_run)
                          for path in sorted(run.glob('row_*/experiment_plan.csv'))])
    configuration = ['profile', 'sampled_possessions', 'samples_per_possession',
                     'possessions_per_bootstrap', 'n_bootstraps']
    if len(settings) != 4 or len(settings[configuration].drop_duplicates()) != 1:
        raise ValueError('The uniform and balanced runs must have the same configuration and both methods.')
    setting = settings.iloc[0]
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    all_metrics=[];all_p=[];failures=[];completions=[];maps={};targets={};manifests=[]
    for scheme,run in [('Uniform',args.old_run),('Balanced',args.new_run)]:
        a,b,c,d,e,f,g=collect(run.resolve(),scheme)
        all_metrics+=a;all_p+=b;failures+=c;completions+=d;maps.update(e);targets.update(f);manifests+=g
    first=manifests[0]
    for m in manifests:
        for key in ['source_sha256','profiles','baseline_probability','mc_null','n_bootstraps','spline_basis','qut_gradient_projection','qut_null_logistic_penalty']:
            assert m[key]==first[key],f'Unexpected non-sampling difference in {key}'
    assert all(c['pending']==0 for c in completions),'Wait until all requested repetitions finish.'
    metrics=pd.DataFrame(all_metrics);probs=pd.DataFrame(all_p)
    metrics.to_csv(output/'all_recovery_metrics.csv',index=False);probs.to_csv(output/'probability_summary.csv',index=False)
    pd.DataFrame(completions).to_csv(output/'completion.csv',index=False)
    (output/'failures.json').write_text(json.dumps(failures,indent=2))
    med=metrics[metrics.map_key.eq('logit_med')]
    sets=[set(med[(med.scheme==s)&(med.method==m)].simulation) for s in ['Uniform','Balanced'] for m in ['qut','splines']]
    common=sorted(set.intersection(*sets))
    stats=[]
    for scope,subset in [('All successful',med),('Common four-way successes',med[med.simulation.isin(common)])]:
        for (scheme,method,condition),g in subset.groupby(['scheme','method','condition']):
            for metric in METRICS+['tv','adjusted_l2','method_seconds','paired_simulation_seconds']:
                stats.append(dict(scope=scope,scheme=scheme,method=method,condition=condition,metric=metric,n=len(g),
                    mean=g[metric].mean(),median=g[metric].median(),p25=g[metric].quantile(.25),p75=g[metric].quantile(.75),
                    std=g[metric].std(),minimum=g[metric].min(),maximum=g[metric].max()))
    pd.DataFrame(stats).to_csv(output/'summary.csv',index=False)
    ranking=(med[(med.scheme=='Balanced')&(med.condition=='actual')&(med.simulation.isin(common))]
             .groupby('simulation').whole_grid_cosine.mean().reset_index(name='mean_cosine')
             .sort_values(['mean_cosine','simulation']))
    selected=ranking.iloc[np.unique(np.rint(np.linspace(0,len(ranking)-1,min(5,len(ranking)))).astype(int))]
    selected.to_csv(output/'selected_simulations.csv',index=False)
    def page(title):
        fig=plt.figure(figsize=(11.7,8.3));fig.suptitle(title,fontsize=17,y=.965);return fig
    def text(fig,y,s,size=10):fig.text(.055,y,s,fontsize=size,va='top',linespacing=1.45)
    def fmt(value,metric):return f'{value:.1%}' if metric=='outside_energy_fraction' else f'{value:.3f}'
    with PdfPages(output/'sampling_comparison.pdf') as pdf:
        fig=page('Uniform and balanced possession sampling')
        profile=setting.profile
        text(fig,.9,f'{profile}  |  {setting.sampled_possessions} possessions  |  '
             f'{setting.samples_per_possession} tracking samples  |  '
             f'{setting.possessions_per_bootstrap:,} bootstrap draws  |  {setting.n_bootstraps:,} bootstraps')
        count = int(setting.sampled_possessions)
        quota = (f'{count // 2} high-threat and {count // 2} low-threat possessions.' if count % 2 == 0
                 else f'alternate {count // 2 + 1}/{count // 2} and {count // 2}/{count // 2 + 1}.')
        text(fig,.85,'High threat means at least 20% of observed time in positive sectors.\n'
             f'Balanced design: {quota} Ordinary bootstrapping.\n'
             'Methods are matched within each design. Trajectories differ between designs at the same simulation ID.')
        lines=['Completion reconstructed from checkpoints, including resumed work:']
        lines += [f"  {c['scheme']:8} {c['method']:8}  {c['complete']}/100 completed; {c['failed']} failed" for c in completions]
        lines += [f'Common successful IDs across all four combinations: {len(common)}.']
        text(fig,.72,'\n'.join(lines))
        for scope,y in [('All successful',.50),('Common four-way successes',.28)]:
            lines=[scope+' — planted median-map metric medians',
                   'Design / method       Whole      Support     Light      Moderate    Leakage']
            for scheme in ['Uniform','Balanced']:
                for method in ['qut','splines']:
                    values=[next(s['median'] for s in stats if s['scope']==scope and s['scheme']==scheme and s['method']==method and s['condition']=='actual' and s['metric']==k) for k in METRICS]
                    lines.append(f'{scheme:8} / {method:7}  '+'    '.join(fmt(v,k) for v,k in zip(values,METRICS)))
            fig.text(.055,y,'\n'.join(lines),fontfamily='monospace',fontsize=10,va='top',linespacing=1.6)
        text(fig,.075,'Failure details, all quantile-map scores, timing and TV summaries are in the accompanying CSV and JSON files.\n'
             'Successful-run comparisons are conditional on completion; evaluate them alongside the failure rates.',9)
        if args.renderer_smoke_test:text(fig,.015,'RENDERER TEST ONLY — historical results supplied as both inputs',8)
        pdf.savefig(fig);plt.close(fig)
        fig=page('Scoring probabilities and computational cost')
        for j,(metric,title) in enumerate([('mean_probability','Mean scoring probability per simulated game'),('saturated_fraction','Fraction of probabilities equal to one')]):
            ax=fig.add_axes([.08+j*.48,.44,.39,.40])
            for scheme in ['Uniform','Balanced']:
                vals=probs[(probs.scheme==scheme)&(probs.method=='qut')][metric]
                ax.hist(vals,bins=np.linspace(0,1,21),alpha=.5,label=f'{scheme}: mean {vals.mean():.3f}')
            ax.set(title=title,xlabel=metric,ylabel='Simulations');ax.legend(fontsize=8)
        lines=['All attempted games contribute to probability summaries, including subsequent fit failures.']
        for scheme in ['Uniform','Balanced']:
            g=probs[(probs.scheme==scheme)&(probs.method=='qut')]
            lines.append(f'{scheme}: mean generated score rate {g.actual_score_rate.mean():.1%}; mean expected scoring probability {g.mean_probability.mean():.1%}.')
        for c in completions:
            g=med[(med.scheme==c['scheme'])&(med.method==c['method'])&(med.condition=='actual')]
            lines.append(f"{c['scheme']} {c['method']}: median successful paired-simulation wall time {g.paired_simulation_seconds.median():.1f}s; TV {g.tv.median():.3f}.")
        worker_counts=sorted({json.loads((run/'queue_manifest.json').read_text()).get('workers',6) for run in [args.old_run,args.new_run]})
        lines+=[f'Times reflect {"/".join(map(str,worker_counts))}-worker contention. Per-simulation times exclude paused downtime.',
                'A larger common-subset gain in similarity supports improved profile recovery; no significance test is implied.']
        text(fig,.35,'\n'.join(lines),10);pdf.savefig(fig);plt.close(fig)
        for scope in ['All successful','Common four-way successes']:
            fig=page('TV and simulation timing')
            text(fig,.90,scope+'  |  saved bootstrap median maps and elapsed wall time',12)
            lines=['Design / method     Quantity        N       Mean        SD    Median       Min       Max']
            for scheme in ['Uniform','Balanced']:
                for method in ['qut','splines']:
                    for condition,metric,label in [('actual','tv','Actual TV'),('null','tv','Null TV'),('actual','paired_simulation_seconds','Time s')]:
                        r=next(r for r in stats if r['scope']==scope and r['scheme']==scheme and r['method']==method and r['condition']==condition and r['metric']==metric)
                        lines.append(f'{scheme:8} {method:7}  {label:10} {r["n"]:4d}  '+ ' '.join(f'{r[k]:9.2f}' for k in ['mean','std','median','minimum','maximum']))
            fig.text(.055,.81,'\n'.join(lines),fontfamily='monospace',fontsize=9.5,va='top',linespacing=2)
            text(fig,.26,'Time includes the selected method on both conditions, input preparation and result export.\n'
                'Each method uses 1,000 bootstraps per condition. QUT also uses 1,000 calibration draws.\n'
                'SD is the sample standard deviation; Min and Max describe the successful-run range.\n'
                'Recorded failed attempts are excluded here and listed separately; no failures were silently retried.',10)
            pdf.savefig(fig);plt.close(fig)
        fig=page('Metric definitions and interpretation')
        text(fig,.88,'\n\n'.join(textwrap.fill(s,115) for s in [
            'Subtract the median recovered coefficient outside the nonzero planted support to obtain the adjusted map A. Whole-grid cosine compares A with the target over all 200 sectors. Support cosine restricts that comparison to target-support sectors.',
            'Leakage L is the fraction of adjusted squared coefficient energy outside the support. Light score = max(whole cosine, 0) * sqrt(1-L). Moderate score = max(whole cosine, 0) * (1-L). Higher cosine and penalized scores are better; lower leakage is better.',
            'Targets are additive probability effects; fitted coefficients are logits. Displayed spatial maps are background-adjusted and unit-L2 normalized for shape comparison. Each plate uses one common color scale. Raw magnitude, TV, all pointwise quantiles and runtimes are retained in the numeric export.',
            'The true null movement target is zero, so its cosine is undefined. Exported null-condition scores measure resemblance to the nonzero planted pattern, solely as a false-pattern diagnostic.',
            'Example IDs span weak to strong mean Balanced-method whole-grid cosine among common four-way successes. Old and new results use corresponding IDs but different source trajectories. Examples are deliberately selected by performance and are not representative random draws.',
            'Lower and upper maps are pointwise 2.5% and 97.5% bootstrap quantiles. Exported cosine scores of those maps are not confidence intervals for cosine. Source settings and planted profiles are validated from saved manifests.']),11)
        pdf.savefig(fig);plt.close(fig)
        for sim in selected.simulation:
            for condition in ['actual','null']:
                fig,axes=plt.subplots(2,3,figsize=(11.7,8.3))
                fig.subplots_adjust(top=.86,bottom=.16,hspace=.70,wspace=.22)
                fig.suptitle(f'Simulation {sim:03d} — {condition} — old and new sampling',fontsize=16)
                target=targets['Balanced',sim]
                panels=[]
                for scheme in ['Uniform','Balanced']:
                    truth=target if condition=='actual' else np.zeros_like(target)
                    panels.append(truth/(np.linalg.norm(truth) or 1))
                    for method in ['qut','splines']:
                        m=_metric_values(target,maps[scheme,method,sim,condition,'logit_med'])
                        panels.append(m.adjusted/(np.linalg.norm(m.adjusted) or 1))
                vmax=max(np.max(abs(a)) for a in panels) or 1
                for row,scheme in enumerate(['Uniform','Balanced']):
                    for col,method in enumerate(['Target','qut','splines']):
                        ax=axes[row,col];a=panels[row*3+col]
                        im=ax.imshow(a.T,origin='lower',extent=(0,20,0,10),vmin=-vmax,vmax=vmax,cmap='RdBu_r')
                        _draw_support_outline(ax,abs(target)>1e-12,color='black',linewidth=.7)
                        ax.set_title(f'{scheme} {method}',fontsize=11)
                        if col:
                            r=med[(med.scheme==scheme)&(med.method==method)&(med.simulation==sim)&(med.condition==condition)].iloc[0]
                            ax.text(0,-.24,'Whole '+fmt(r.whole_grid_cosine,'c')+' | Support '+fmt(r.support_cosine,'c')+
                                '\nLight '+fmt(r.light_score,'c')+' | Moderate '+fmt(r.moderate_score,'c')+
                                '\nLeakage '+fmt(r.outside_energy_fraction,'outside_energy_fraction')+f' | TV {r.tv:.2f}',
                                transform=ax.transAxes,fontsize=9,va='top')
                cax=fig.add_axes([.35,.08,.30,.018]);fig.colorbar(im,cax=cax,orientation='horizontal',label='Adjusted unit L2 shape')
                fig.text(.06,.012,'Cosines refer to the planted pattern.'+(' Null target is zero; scores show false-pattern resemblance.' if condition=='null' else ''),fontsize=8.5)
                pdf.savefig(fig);plt.close(fig)
    (output/'validation.json').write_text(json.dumps(dict(source_and_estimators_match=True,within_design_inputs_match=True,
        completions=completions,common_ids=common,selected_ids=selected.simulation.tolist(),
        comparison='descriptive; different trajectories across sampling designs',renderer_smoke_test=args.renderer_smoke_test),indent=2))
    print(output/'sampling_comparison.pdf')


if __name__=='__main__':main()
