"""Rebuild research statistics from immutable episode results, never frame votes."""
import argparse,csv,json,math,sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from evaluation_labels import load_run_result


def wilson(success,total):
    if not total:return None
    z=1.95996398454;p=success/total;den=1+z*z/total
    center=(p+z*z/(2*total))/den;radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return [center-radius,center+radius]


def physics_report(folder):
    manifest=json.loads((folder/'manifest.json').read_text());rows=[];prefix=[];groups={}
    for case in manifest['cases']:
        run=Path(case['settings']['out']);file=run/'result.json'
        if not file.exists():raise RuntimeError(f'Unfinished physical trial: {run}')
        result=load_run_result(run);events=run/'hjepa_mpc.json'
        decisions=json.loads(events.read_text())['decisions'] if events.exists() else []
        times=[d['inference_wall_s'] for d in decisions]
        selections=[d for d in decisions if not d.get('monitoring_only',False) and d['selected_index'] is not None]
        option=selections[0]['parameters'][selections[0]['selected_index']] if selections else None
        row=dict(id=case['id'],family=case['family'],seed=case['seed'],method=case['method'],
            success=bool(result['success']),outcome=result['outcome'],sim_s=result['time_s'],
            height_m=case.get('height',result['obstacle']['height_z_m']),core_depth_m=case.get('core_depth'),
            variation=case.get('variation','nominal'),
            collision=result['metrics']['obstacle_contact'],max_tilt_deg=result['max_tilt_deg'],
            motor_speed_rad_s=result['metrics']['max_motor_speed_rad_s'],
            root_force=result['metrics']['max_root_control_force'],
            planning_decisions=len(times),
            option_selection_calls=sum(not d.get('monitoring_only',False) for d in decisions),
            monitoring_calls=sum(d.get('monitoring_only',False) for d in decisions),planning_median_s=float(np.median(times)) if times else None,
            planning_p95_s=float(np.percentile(times,95)) if times else None,
            rejected_all_candidates=sum(d['selected_index'] is None for d in decisions),run=str(run))
        row.update(model_option_was_committed=bool(selections),
            committed_option_json=json.dumps(option,sort_keys=True) if option is not None else None,
            uses_existing_reference_without_model_selection=bool(decisions and not selections))
        rows.append(row);groups.setdefault((case['family'],case['seed'],row['height_m'],row['core_depth_m'],row['variation']),[]).append(row)
    for condition,branches in groups.items():
        arrays=[]
        for row in branches:
            with np.load(Path(row['run'])/'trace.npz') as trace:
                keep=trace['state'][:,0]<2.9-1e-8
                arrays.append((trace['controller_proprio'][keep],trace['motor_request'][keep]))
        if len(arrays)>1:
            maxdiff=max(float(abs(v-ref).max()) for a in arrays[1:] for v,ref in zip(a,arrays[0]))
            prefix.append(dict(family=condition[0],seed=condition[1],height_m=condition[2],variation=condition[4],max_prefix_difference=maxdiff,passed=maxdiff<=1e-7))
    methods={}
    for name in sorted({r['method'] for r in rows}):
        members=[r for r in rows if r['method']==name];s=sum(r['success'] for r in members)
        by_shape={family:dict(successes=sum(r['success'] for r in members if r['family']==family),
            trials=sum(r['family']==family for r in members)) for family in sorted({r['family'] for r in members})}
        methods[name]=dict(successes=s,trials=len(members),success_rate=s/len(members),wilson95=wilson(s,len(members)),
            by_shape=by_shape,collisions=sum(r['collision'] for r in members),
            failures={o:sum(r['outcome']==o for r in members) for o in sorted({r['outcome'] for r in members if not r['success']})},
            model_committed_episodes=sum(r['model_option_was_committed'] for r in members),
            model_committed_successes=sum(r['model_option_was_committed'] and r['success'] for r in members),
            reference_retained_episodes=sum(r['uses_existing_reference_without_model_selection'] for r in members))
    pairs={};rng=np.random.default_rng(42)
    for baseline in ('fixed','flat'):
        delta=[];seeds=[]
        for condition,branches in groups.items():
            values={r['method']:r['success'] for r in branches}
            if len(values)!=len(branches):raise ValueError('Duplicate method within physical condition')
            if 'hjepa' in values and baseline in values:
                delta.append(int(values['hjepa'])-int(values[baseline]));seeds.append(condition[1])
        if delta:
            delta=np.asarray(delta);boot=rng.choice(delta,(10000,len(delta)),replace=True).mean(1)
            wins=int((delta>0).sum());losses=int((delta<0).sum());n=wins+losses
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(wins,losses)+1))/2**n) if n else 1.
            seed_array=np.asarray(seeds);unique=sorted(set(seeds))
            cluster_means=np.array([delta[seed_array==seed].mean() for seed in unique])
            cluster_boot=rng.choice(cluster_means,(10000,len(unique)),replace=True).mean(1)
            cw=int((cluster_means>0).sum());cl=int((cluster_means<0).sum());cn=cw+cl
            cluster_p=min(1.,2*sum(math.comb(cn,k) for k in range(min(cw,cl)+1))/2**cn) if cn else 1.
            pairs[baseline]=dict(conditions=len(delta),hjepa_wins=wins,hjepa_losses=losses,
                paired_rate_difference=float(delta.mean()),paired_bootstrap95=np.quantile(boot,[.025,.975]).tolist(),
                exact_mcnemar_p=p,condition_level_test_descriptive_only=True,
                independent_seed_clusters=len(unique),seed_cluster_means=cluster_means.tolist(),
                seed_cluster_bootstrap95=np.quantile(cluster_boot,[.025,.975]).tolist() if len(unique)>1 else None,
                seed_cluster_sign_test_p=cluster_p if len(unique)>1 else None,
                limitation='Shared perturbation seed correlates shapes/heights/variations. Wilson and condition-level tests are descriptive; use seed-cluster analysis, still a small sample.')
    report=dict(suite=manifest['suite'],reserved_final_test=manifest['reserved_final_test'],
        independent_physical_conditions=len(groups),physical_condition_count=len(groups),
        unique_perturbation_seeds=len({r['seed'] for r in rows}),
        independence_note='Physical condition count is not independent seed count; seeds reused across heights/families.',episode_count=len(rows),methods=methods,paired_comparison=pairs,
        prefix_audit=prefix,prefix_all_passed=all(r['passed'] for r in prefix),rows=rows,
        all_base_forces_zero=all(r['root_force']==0 for r in rows),hardware_qualified=False,
        timed_simulation='Synchronous physics pauses during planning. Wall time must not be read as hardware real-time qualification.')
    option_comparisons={}
    for other in ('flat','no_hierarchy','no_outcome'):
        pairs=[{r['method']:r for r in branches} for branches in groups.values()]
        pairs=[p for p in pairs if 'hjepa' in p and other in p]
        if pairs:
            committed=[p for p in pairs if p['hjepa']['model_option_was_committed'] and p[other]['model_option_was_committed']]
            option_comparisons[other]=dict(paired_conditions=len(pairs),both_models_committed=len(committed),
                identical_committed_options=sum(p['hjepa']['committed_option_json']==p[other]['committed_option_json'] for p in committed),
                note='Same selected option can make physical trajectories identical even when latent forecasts differ.')
    report['option_comparisons']=option_comparisons
    (folder/'statistics.json').write_text(json.dumps(report,indent=2)+'\n')
    with (folder/'episodes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plot(folder,report);return report


def plot(folder,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=report['methods'];fig,ax=plt.subplots(figsize=(7,4))
    names=list(methods);rates=np.array([methods[k]['success_rate'] for k in names]);limits=np.array([methods[k]['wilson95'] for k in names])
    ax.bar(names,rates,color=['#8798ac','#d69d43','#397e99'][:len(names)])
    ax.errorbar(names,rates,yerr=np.array([rates-limits[:,0],limits[:,1]-rates]),fmt='none',color='black',capsize=5)
    for i,k in enumerate(names):ax.text(i,min(1.08,rates[i]+.06),f"{methods[k]['successes']}/{methods[k]['trials']}",ha='center')
    ax.set(ylim=(0,1.16),ylabel='Physical success rate',title='Held-out shape families; paired initial conditions\nWilson 95% intervals; no hardware actuation')
    fig.tight_layout();fig.savefig(folder/'physical_success.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);a=p.parse_args()
    report=physics_report(a.folder);print(json.dumps(dict(methods=report['methods'],paired=report['paired_comparison'],prefix_passed=report['prefix_all_passed']),indent=2))


if __name__=='__main__':main()
