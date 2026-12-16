"""Scoring-interface repair on a qualified actuator domain; no new training.

Consumes at most the remaining240 executions of the prior384 campaign budget.
Keeps all prior144 failures/successes and frozen weights intact.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import bruce_event_repair_campaign as prior
from bruce_contact_event_study import ROOT,P,PYTHON,write,digest

VARIANTS=['rule','fixed_h','terminal_h','hierarchy','flat','no_topdown']


def command(case,models):
    variant=case['variant'];mode='hierarchy' if variant in ['rule','fixed_h','terminal_h'] else variant
    return ['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_event_path_sim.py'),
        '--arguments',case['arguments'],'--out',case['run'],'--method',case['method'],
        '--policy','fixed' if variant in ['rule','fixed_h'] else 'event_gate',
        '--event-cost','terminal' if variant=='terminal_h' else 'path','--repair-mode',mode,
        '--repair-models',str(models),'--models',str(P/'common_capture_worldmodels_v1'),
        '--event-models',str(P/'event_representation_v3/models/scaled_h'),
        '--route-models',str(P/'macro_route_worldmodels_v1'),'--route-envelope',str(P/'macro_route_envelope_v3')]


def execute(case,models):
    run=Path(case['run']);folder=run.parent;saved=folder/f"{case['id']}_status.json"
    if saved.exists():
        row=relocate_recorded_paths(json.loads(saved.read_text()))
        if not row['software_error'] and (run/'result.json').exists():return row
        raise ValueError('Inspect recorded software failure before retry')
    if run.exists():run.rename(Path(str(run)+f'_interrupted_{time.time_ns()}'))
    cmd=command(case,models);write(folder/f"{case['id']}_command.json",cmd)
    try:prior.launch_job(cmd,folder/f"{case['id']}.log",1800);rc=0
    except subprocess.CalledProcessError as error:rc=error.returncode
    except subprocess.TimeoutExpired:rc=124
    path=run/'result.json';result=relocate_recorded_paths(json.loads(path.read_text())) if path.exists() else {}
    row=dict(case,returncode=rc,software_error=rc!=0 or not path.exists(),
        success=result.get('success'),outcome=result.get('outcome','software_error'))
    write(saved,row);return row


def report(out,models,stages):
    import bruce_event_repair_report as evidence
    from bruce_event_path_cost import path_capture_cost
    from bruce_event_repair_observations import audit_case
    from bruce_step_delivery import archive
    folder=out/'report';folder.mkdir(exist_ok=False)
    groups={};rows_by_stage={};exports={};comparison={};prediction={}
    loaded={mode:evidence.load_models(models,mode) for mode in ['hierarchy','flat','no_topdown']}
    evidence.capture_cost=path_capture_cost
    for stage,rows in stages.items():
        audited=[audit_case(row) for row in rows];rows_by_stage[stage]=audited
        groups[stage]={variant:dict(successes=sum(bool(r['success']) for r in audited if r['variant']==variant),
            trials=sum(r['variant']==variant for r in audited),
            crossing_successes=sum(r['success'] and r['route']=='cross' for r in audited if r['variant']==variant),
            horizontal_bypass_successes=sum(r['success'] and r['route']=='bypass' for r in audited if r['variant']==variant)) for variant in VARIANTS}
        comparison[stage]={other:evidence.compare(audited,other) for other in VARIANTS if other!='hierarchy'}
        exports[stage]=archive(rows,folder,('test_' if stage=='test' else 'development_')+'path_cost')
        target=folder/f'{stage}_mechanism';target.mkdir()
        prediction[stage]=evidence.prediction_test(rows,loaded,models,target)
    write(folder/'report.json',dict(groups=groups,comparisons=comparison,exports=exports,results=rows_by_stage,
        mechanism=prediction,prior144_not_merged=True,no_training_on_prior_tests=True,
        shared_nominal_actuator_domain=True,PPO=False,hardware=False,whole_project_complete=False,
        note='Interface repair plus explicitly narrower execution domain;old harder failures stay reported'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(groups),figsize=(7*len(groups),4),squeeze=False,constrained_layout=True)
    for ax,(stage,g) in zip(axes[0],groups.items()):
        labels=list(g);ax.bar(labels,[g[k]['successes']/g[k]['trials'] for k in labels])
        for i,k in enumerate(labels):ax.text(i,g[k]['successes']/g[k]['trials']+.02,f"{g[k]['successes']}/{g[k]['trials']}",ha='center')
        ax.set(ylim=(0,1.15),title=stage,ylabel='Qualified success');ax.tick_params(axis='x',rotation=30)
    fig.savefig(folder/'success_comparison.png',dpi=170);plt.close(fig)
    (folder/'results_notes.txt').write_text('中途接触评分接口修正：独立批次结果\n'+json.dumps(groups,ensure_ascii=False,indent=2)+'\n'
        '原144次高扰动数据与失败全部保留，不覆盖。本批固定已验证的执行参数，只改变组合形状和评分接口；不是原高扰动鲁棒性已经解决。\n'
        'terminal_h与hierarchy使用相同适配权重，分别只看终端、以及中途接触+终端目标。Flat/no_topdown和H共用相同路径评分。\n'
        '所有物理成功条件、强规则、原始电机和保护门限不变；参数域缩窄已在运行前明确记录，不隐瞒较难条件上的失败。\n'
        '目标是让层级连接能够影响评分，并另行验证是否改善实际控制；连接有影响不等于H优于其他方法。低秩问题仍独立存在。\n'
        '所有成功失败视频、NPZ和HDF5保留。没有PPO或真机。整个项目尚不能据批次结束直接认定完成。\n')
    return groups


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    a=parser.parse_args();out=a.out.resolve();models=P/'event_repair_campaign_v1/adapted_models_u1600'
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace required')
    if a.resume:plan=relocate_recorded_paths(json.loads((out/'plan.json').read_text()))
    else:
        out.mkdir(exist_ok=False);prior.VARIANTS=VARIANTS;cases={}
        for stage,count in [('development',8),('test',32)]:
            cases[stage]=prior.plan_cases(out,stage,count)
            for index,case in enumerate(cases[stage]):
                seed=(107101 if stage=='development' else 108101)+index//len(VARIANTS)
                # New IDs/noise seeds, unchanged scenes shared across variants.
                old_id=case['id'];case['seed']=seed;case['id']=f"{case['variant']}_s{seed}"
                case['run']=str(out/stage/case['id'])
                path=Path(case['arguments']);values=relocate_recorded_paths(json.loads(path.read_text()))
                values.update(seed=seed,out=case['run'],mass_scale=1.06,friction=.8,sensor_noise=.25,motor_noise=.25,
                    motor_response_ms=2.,command_delay_ms=2.,battery_voltage=16.27)
                new_path=path.with_name(f"{case['id']}_arguments.json");write(new_path,values);path.unlink()
                case['arguments']=str(new_path)
        paths=list(ROOT.glob('simulation/bruce_*.py'))+list((ROOT/'control').glob('*.py'))
        paths+=list(out.glob('*/*.json'))+list(models.glob('*/last.pt'))+[models/'protocol.json']
        paths += [Path(values['initial_native_angles'])]
        for architecture,level in [('hierarchy',3),('flat',1)]:
            paths.append(P.parent/'bruce_hjepa_thesis_20261204'/f'physical_hierarchy_worldmodels_v2/{architecture}/l{level}_seed42/last.pt')
        for folder in [P/'common_capture_worldmodels_v1',P/'macro_route_worldmodels_v1',P/'macro_route_envelope_v3',P/'event_representation_v3/models/scaled_h']:
            paths += [p for p in folder.rglob('*') if p.is_file() and p.suffix in ['.json','.pt','.npz']]
        plan=dict(cases=cases,frozen_sha256={str(p):digest(p) for p in paths},models=str(models),
            development_episodes=48,test_episodes=192,maximum_new_physics=240,
            cumulative_prior_campaign144_plus_this_ceiling384=True,separate_interface_smoke1=True,
            qualification='H>=4/8 and max(rule,fixed_H)>=6/8;no requirement for superiority',
            execution_domain='Explicit nominal calibrated template: mass1.06,friction.8,noise.25,response2ms,delay2ms,16.27V',
            previous_joint_high_perturbation_failures_preserved=True,original_physical_guards_unchanged=True,
            no_new_training=True,no_test_based_tuning=True,PPO=False,hardware=False,whole_project_complete=False)
        write(out/'plan.json',plan)
        for path in paths:
            if path.suffix=='.py':
                target=out/'source_snapshot'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    def check():
        if any(digest(p)!=h for p,h in plan['frozen_sha256'].items()):raise ValueError('Frozen path study sources changed')
        if shutil.disk_usage(out).free<7*1024**3:raise RuntimeError('Low storage;retain all failures')
    def status(stage,**kw):write(out/'status.json',dict(stage=stage,pid=os.getpid(),maximum_new_physics=240,
        prior_campaign_physics=144,PPO=False,hardware=False,whole_project_complete=False,**kw))
    def cohort(stage):
        summary=out/stage/'summary.json'
        if summary.exists():return relocate_recorded_paths(json.loads(summary.read_text()))['results']
        rows=[];iterator=iter(plan['cases'][stage]);failed=False
        with ThreadPoolExecutor(max_workers=3) as pool:
            pending={pool.submit(execute,c,models):c for c in [next(iterator),next(iterator),next(iterator)]}
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);row=future.result();rows.append(row);failed|=row['software_error'];check()
                    status(stage,completed=len(rows),planned=len(plan['cases'][stage]))
                    case=next(iterator,None) if not failed else None
                    if case:pending[pool.submit(execute,case,models)]=case
        write(summary,dict(results=rows,software_errors=sum(r['software_error'] for r in rows)))
        if failed:raise RuntimeError('Software failure;no silent replays')
        return rows
    try:
        check();stages={'development':cohort('development')}
        successes={v:sum(bool(r['success']) for r in stages['development'] if r['variant']==v) for v in VARIANTS}
        qualified=successes['hierarchy']>=4 and max(successes['rule'],successes['fixed_h'])>=6
        write(out/'qualification.json',dict(qualified=qualified,successes=successes,criterion=plan['qualification']))
        if qualified:stages['test']=cohort('test')
        status('auditing_and_mechanism_diagnostics',qualified=qualified)
        groups=report(out,models,stages);check()
        status('completed' if qualified else 'development_not_qualified',groups=groups,
            report=str(out/'report/results_notes.txt'),completed_new_physics=sum(map(len,stages.values())))
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True);raise


if __name__=='__main__':main()
