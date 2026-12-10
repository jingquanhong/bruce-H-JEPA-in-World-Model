"""Finite scale diagnostics then two exact-condition encoding replay checks."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import json
import os
from pathlib import Path
import subprocess
import traceback
import numpy as np
from bruce_contact_event_verification import ROOT,P,write,sha

PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve()
    if not out.is_relative_to((ROOT).parent):raise ValueError('Workspace output required')
    out.mkdir(parents=True,exist_ok=False)
    study=P/'contact_event_study_v1'
    frozen={str(p):sha(p) for p in [Path(__file__),ROOT/'simulation/bruce_contact_event_scale_check.py',
        ROOT/'simulation/bruce_contact_event_shared_sim.py',ROOT/'simulation/bruce_contact_event_sim.py',
        ROOT/'simulation/bruce_contact_event_encoding.py',ROOT/'simulation/bruce_contact_event_model.py',
        study/'event_models/hierarchy_events.pt',study/'event_models/flat_events.pt']}
    rows=relocate_recorded_paths(json.loads((study/'report/report.json').read_text()))['results']
    cases=[]
    for seed in [97201,97202]:
        previous=next(r for r in rows if r['seed']==seed and r['variant']=='event_h')
        old_command=relocate_recorded_paths(json.loads((study/f'paired/event_h_s{seed}_executed_command.json').read_text()))
        old_command[old_command.index(str(ROOT/'simulation/bruce_contact_event_sim.py'))]=str(ROOT/'simulation/bruce_contact_event_shared_sim.py')
        run=out/f'shared_replay_s{seed}'
        old_command[old_command.index('--out')+1]=str(run)
        cases.append(dict(seed=seed,reference=previous['run'],run=str(run),command=old_command))
    write(out/'plan.json',dict(frozen_sha256=frozen,cases=cases,planned_physics_replays=2,
        role='Exact-condition implementation equivalence,not new independent success samples',
        no_threshold_retuning=True,PPO=False,hardware=False,whole_project_complete=False))
    def status(stage,**kw):write(out/'status.json',dict(stage=stage,pid=os.getpid(),PPO=False,hardware=False,whole_project_complete=False,**kw))
    try:
        status('feature_scale_and_shuffle_controls')
        cmd=['python3',str(ROOT/'simulation/bruce_gpu_exec.py'),PYTHON,str(ROOT/'simulation/bruce_contact_event_scale_check.py'),
            '--study',str(study),'--out',str(out/'feature_scale')]
        with (out/'feature_scale.log').open('x') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        replay=[]
        for case in cases:
            status('physical_equivalence_replays',completed=len(replay),planned=2)
            with (out/f"replay_s{case['seed']}.log").open('x') as log:
                subprocess.run(case['command'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
            reference=Path(case['reference']);run=Path(case['run'])
            result=relocate_recorded_paths(json.loads((run/'result.json').read_text()))
            with np.load(reference/'trace.npz') as a,np.load(run/'trace.npz') as b:
                equality={k:bool(np.array_equal(a[k],b[k])) for k in ['physics','applied_motor_torque']}
            replay.append(dict(seed=case['seed'],success=result['success'],outcome=result['outcome'],
                exact_trace_equal=equality,encoder_counts=result['strategy']['shared_encoding_counts'],
                reference=str(reference),run=str(run)))
            write(out/'replay_progress.json',replay)
        changed=[p for p,h in frozen.items() if sha(p)!=h]
        if changed:raise ValueError('Changed frozen inputs: '+repr(changed))
        report=dict(replays=replay,all_primary_traces_identical=all(all(r['exact_trace_equal'].values()) for r in replay),
            independent_new_conditions=0,source_integrity=True,feature_scale_report=str(out/'feature_scale/report.json'),
            no_new_backbone_training=True,whole_project_complete=False,PPO=False,hardware=False)
        write(out/'report.json',report);status('completed',report=str(out/'report.json'))
    except BaseException as error:
        status('failed',error=str(error),traceback=traceback.format_exc(),raw_data_retained=True);raise


if __name__=='__main__':main()
