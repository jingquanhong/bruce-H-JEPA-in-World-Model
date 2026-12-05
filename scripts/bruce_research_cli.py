"""Inspect or run the offline BRUCE research system. No robot/network I/O."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
PYTHON=Path('/home/user/miniconda3/envs/nudt/bin/python')


def status():
    result=json.loads((T/'project_status.json').read_text())
    batches={}
    for name in ['mujoco_option_heldout','mujoco_long_options','parameter_sensitivity','factorial_shape_robustness','expanded_expert_collection','fresh_shape_frozen_expanded']:
        folder=T/name;f=folder/'manifest.json'
        if not f.exists():continue
        manifest=json.loads(f.read_text());methods={};done=0;software=[]
        for case in manifest['cases']:
            p=Path(case['settings']['out'])/'result.json'
            if not p.exists():continue
            # Status remains usable in system Python without NumPy. Labels
            # here are display-only; reports/export verify evidence hashes.
            r=json.loads(p.read_text());label=p.parent/'evaluation_label.json'
            if label.exists():r.update(outcome=json.loads(label.read_text())['outcome'])
            if r['outcome'] in ('software_error','interrupted'):
                software.append(case['id']);continue
            done+=1
            v=methods.setdefault(case['method'],dict(successes=0,completed=0));v['completed']+=1;v['successes']+=int(r['success'])
        batches[name]=dict(completed=done,planned=len(manifest['cases']),methods=methods,software_failures=software)
    models={}
    for name,level in [('expanded_hierarchy',3),('expanded_flat',1),('multistrategy_hierarchy',3),('multistrategy_flat',1)]:
        folder=T/'models'/name/f'l{level}_seed42';metrics=folder/'metrics.jsonl'
        if not metrics.exists():continue
        rows=[]
        for line in metrics.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
        models[name]=dict(completed_metric_rows=len(rows),extra_epochs_planned=3 if name.startswith('multistrategy') else 20,
            checkpoint_exists=(folder/'last.pt').exists(),training_complete=(folder/'training_summary.json').exists(),
            outcome_readout_exists=(folder.parent/('typed_outcome/typed_outcome.pt' if name.startswith('multistrategy') else 'option_outcome/outcome_probe.pt')).exists())
    extra={}
    for name in ['multistrategy_pipeline_status','multistrategy_evaluation_status']:
        path=T/(name+'.json')
        if path.exists():extra[name]=json.loads(path.read_text())
    for name in ['multistrategy_experts_v1','typed_multistrategy_frozen_v1']:
        path=T/name/'progress.json'
        if path.exists():
            r=json.loads(path.read_text());extra[name]={k:r[k] for k in ('completed','total')}
    late=T/'late_profile_summary.json'
    if late.exists():
        r=json.loads(late.read_text());extra['late_v4']=r['stages']['late_v4_validation']
        extra['late_v4'].update(default_entry='scripts/bruce_hjepa_sim.py',outcome_head_used=False,
            superiority_established=False,hardware_qualified=False)
    readout=T/'late_outcome_frozen_v1/comparison_with_interaction.json'
    if readout.exists():
        r=json.loads(readout.read_text())
        extra['late_supervised_readout']={k:dict(successes=v['successes'],conditions=v['conditions']) for k,v in r['methods'].items()}
        extra['late_supervised_readout'].update(default_promoted=False,superiority_established=False,
            scope='Paired physical bank;2noise-seed clusters;H readout uses L1 forecasts, not top-down score')
    live=T/'late_outcome_live_v1/summary.json'
    if live.exists():
        r=json.loads(live.read_text());extra['late_readout_live']=dict(trials=r['trials'],successes=r['success_trials'],
            full_trajectory_equivalence=r['all_full_trajectories_match'],independent_generalization_conditions=0)
    landing=T/'landing_mpc_summary.json'
    if landing.exists():
        r=json.loads(landing.read_text());extra['landing_risk_mpc']={k:dict(successes=v['successes'],trials=v['trials'])
            for k,v in r['studies']['landing_mpc_frozen_v1'].items()}
        extra['landing_risk_mpc'].update(model_epoch=91,default_model_epoch=88,default_promoted=False,
            hierarchy_advantage_established=False,full_horizon_s=.96,whole_option_outcome_head=False,
            hardware_qualified=False)
    bypass=T/'typed_early_bypass_smoke/result.json'
    qualified=bypass.exists() and json.loads(bypass.read_text()).get('strategy',{}).get('qualified_bypass',False)
    print(json.dumps(dict(overall_status=result['status'],scope=result['scope'],batches=batches,models=models,
        multistrategy=extra,bypass_qualified=qualified,bypass_scope='Narrow off-center obstacles only',
        hardware_qualified=False,PPO_used=False),ensure_ascii=False,indent=2))


def run(a):
    from obstacle_shapes import shape_spec
    out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Keep this research output inside the workspace')
    if out.exists():raise FileExistsError(out)
    config=json.loads((T/'mujoco_option_heldout/026_chamfered_hjepa_s11003/arguments.json').read_text())
    shape=shape_spec(a.family,a.height,a.depth,width=a.width);e=shape['envelope'];spec_path=out.with_name(out.name+'_shape.json')
    config.update(out=str(out),obstacle_spec=str(spec_path),height=e['height'],depth=e['far']-e['near'],near=e['near'],
        seed=a.seed,physics_engine='mujoco',sensor_noise=a.noise,motor_noise=a.noise,
        mass_scale=a.mass_scale,battery_voltage=a.voltage,strategy='cross',obstacle_width=a.width)
    if a.controller=='fixed':
        bank=dict(reference=(.02,0.,0.),low=(.001,0.,0.),high=(.04,0.,0.),bias=(.02,.02,-.02))
        c,x,y=bank[a.option];config.update(hjepa_checkpoint=None,hjepa_experiment=None,hjepa_outcome_probe=None,
            clearance=c,constant_task_bias_x=x,constant_task_bias_y=y)
    else:
        name=a.experiment or ('mujoco_hierarchy' if a.controller=='hjepa' else 'mujoco_flat')
        experiment=T/'models'/name;level=3 if a.controller=='hjepa' else 1
        config.update(hjepa_checkpoint=str(experiment/f'l{level}_seed42/last.pt'),hjepa_experiment=str(experiment),
            hjepa_outcome_probe=str(experiment/'option_outcome/outcome_probe.pt'),hjepa_execution_mode='option',
            hjepa_coarse_horizon=a.horizon,hjepa_controller='predictive')
        for key in ['hjepa_checkpoint','hjepa_outcome_probe']:
            if not Path(config[key]).exists():raise FileNotFoundError(config[key])
    command=[str(PYTHON),str(ROOT/'scripts/data/bruce/run_native_reference_sim.py')]
    for k,v in config.items():
        if v is None:continue
        flag='--'+k.replace('_','-')
        if isinstance(v,bool):
            if v:command.append(flag)
        else:command.extend([flag,str(v)])
    if a.dry_run:
        print(json.dumps(dict(command=command,shape=shape,contact_time_s=.01,hardware_actuated=False),ensure_ascii=False,indent=2));return
    out.parent.mkdir(parents=True,exist_ok=True)
    with spec_path.open('x') as f:json.dump(shape,f,indent=2)
    env=dict(os.environ,BRUCE_MUJOCO_CONTACT_TIME='.01',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    completed=subprocess.run(command,cwd=ROOT,env=env)
    if completed.returncode:raise SystemExit(completed.returncode)
    result=json.loads((out/'result.json').read_text())
    print(json.dumps(dict(success=result['success'],outcome=result['outcome'],video=str(out/'execution.mp4'),result=str(out/'result.json')),ensure_ascii=False,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    sub.add_parser('status');sub.add_parser('example')
    r=sub.add_parser('run',help='Run one new MuJoCo trial with current workspace code')
    r.add_argument('--out',type=Path,required=True);r.add_argument('--controller',choices=['fixed','flat','hjepa'],default='hjepa')
    r.add_argument('--family',default='chamfered');r.add_argument('--height',type=float,default=.04)
    r.add_argument('--depth',type=float,default=.05);r.add_argument('--width',type=float,default=.5)
    r.add_argument('--noise',type=float,default=.25);r.add_argument('--mass-scale',type=float,default=1.06)
    r.add_argument('--voltage',type=float,default=16.27);r.add_argument('--seed',type=int,default=16001)
    r.add_argument('--option',choices=['reference','low','high','bias'],default='reference',help='Fixed controller only')
    r.add_argument('--experiment',help='Existing experiment directory name under models; must match selected controller')
    r.add_argument('--horizon',type=float,choices=[.24,.96],default=.24);r.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    if a.mode=='status':status()
    elif a.mode=='example':print(str(T/'mujoco_option_heldout/026_chamfered_hjepa_s11003/execution.mp4'))
    else:
        if Path(sys.executable).resolve()!=PYTHON.resolve():
            raise SystemExit(subprocess.run([str(PYTHON),str(Path(__file__).resolve()),*sys.argv[1:]],cwd=ROOT).returncode)
        run(a)


if __name__=='__main__':main()
