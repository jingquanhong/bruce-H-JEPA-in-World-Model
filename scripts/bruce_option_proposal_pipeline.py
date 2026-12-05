"""Imagine option rankings on training histories, then distill a fast proposal.

No physics rollout or recorded future command enters teacher candidate search.
All timestamps from a shared initial condition remain in the same data split.
"""
import argparse,copy,json,sys,subprocess
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import h5py,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from native_wbc_private import NativeWBCPrivate
from native_crossing_tasks import NativeCrossingTasks
from hjepa_predictive_feedback import native_estimate
from hjepa_predictive_supervisor import PredictiveSupervisor
from depth_obstacle_map import DepthObstacleMap
from hjepa_option_outcome import EXPERT_OPTIONS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment-name',default='mujoco_hierarchy')
    p.add_argument('--teacher-name',default='option_imagination_teacher')
    p.add_argument('--proposal-name',default='option_proposal')
    p.add_argument('--subgoal-alignment',choices=('legacy80ms','trained_overlap'),default='legacy80ms')
    args=p.parse_args()
    torch.set_num_threads(2);T=ROOT/'output/bruce_hjepa_thesis_20261204';experiment=T/'models'/args.experiment_name
    checkpoint=experiment/'l3_seed42/last.pt';output=T/args.teacher_name;output.mkdir(parents=True,exist_ok=False)
    audit=json.loads((experiment/'data_audit.json').read_text())
    with h5py.File(audit['source']) as raw:sources=json.loads(raw.attrs['metadata'])['episode_sources']
    fixture=ROOT/'output/bruce_5cm_deployment_20261127/restored_native_balance/complete_fixture.json'
    ctl=NativeWBCPrivate(ROOT/'output/bruce_5cm_deployment_20261127/native_reference_test',json.loads(fixture.read_text()))
    records=[]
    for split in ('train','val'):
        with h5py.File(experiment/f'data/bruce_{split}.h5') as f:
            groups={}
            for ep,source in enumerate(f['source_episode'][:]):groups.setdefault(audit['episode_groups'][str(source)],[]).append((ep,int(source)))
            for group,members in groups.items():
                ep,source=members[0];run=Path(sources[source]['run']);cfg=SimpleNamespace(**json.loads((run/'result.json').read_text())['arguments'])
                cfg.hjepa_execution_mode='option';cfg.hjepa_outcome_probe=experiment/'option_outcome/outcome_probe.pt'
                cfg.hjepa_proposal=None;cfg.hjepa_candidate_mode='full';cfg.hjepa_coarse_horizon=.24
                cfg.hjepa_subgoal_alignment=args.subgoal_alignment
                out=output/group;out.mkdir();geometry={k:getattr(cfg,k) for k in ('height','depth','near')}
                supervisor=PredictiveSupervisor(checkpoint,experiment,out,geometry,ctl.estimate,cfg)
                measured=json.loads((run/'perception.json').read_text());grid=np.load(run/'depth_observation.npz')
                supervisor.geometry_map=DepthObstacleMap(grid['height_map'],grid['observed'],grid['origin'],float(grid['resolution']),measured['envelope'],measured['diagnostics'])
                tasks=NativeCrossingTasks(cfg,json.loads(fixture.read_text())['PLANNER_COMMAND'])
                raw=np.load(run/'trace.npz');proprio=np.c_[raw['controller_proprio'],raw['state'][:,3:6]];offset=int(f['ep_offset'][ep])
                for tick,p in enumerate(proprio[:1480]):
                    clock=tick*.002;est,state=native_estimate(p,ctl.estimate,clock)
                    if clock>=2. and tasks.plan is None:tasks.prepare(est)
                    if tick in (1450,1460,1470,1480):
                        current=tick//10;now=offset+current
                        supervisor.pixels=deque(f['pixels'][now-8:now+1],maxlen=9)
                        supervisor.proprio=deque(f['proprio'][now-8:now+1],maxlen=9)
                        supervisor.actions=deque(f['action'][now-8:now],maxlen=8)
                        supervisor.last_choice=-1e6;supervisor.lift_selected=False;supervisor.committed_option=None;supervisor.target_bias=np.zeros(2)
                        supervisor.choose(copy.deepcopy(tasks),est,state,clock)
                    tasks.update(est,state,clock,active=tasks.plan is not None)
                (out/'result.json').write_text(json.dumps(dict(geometry_input=dict(perception=measured),offline_teacher_only=True,
                    source_initial_condition=group,split=split,future_physics_used=False,recorded_future_commands_used=False),indent=2))
                records.append(dict(run=str(out),split=split,group=group,decisions=len(supervisor.decisions)))
                print(group,len(supervisor.decisions),flush=True)
    (output/'manifest.json').write_text(json.dumps(dict(episodes=records),indent=2))
    target=T/'models'/args.proposal_name;train=[r['run'] for r in records if r['split']=='train'];val=[r['run'] for r in records if r['split']=='val']
    subprocess.run(['/home/user/miniconda3/envs/hjepa/bin/python','scripts/bruce_distill_proposal.py','--train',*train,'--val',*val,
        '--out',str(target),'--loss','ranking','--width','128'],cwd=ROOT,check=True)
    artifact=torch.load(target/'proposal.pt',map_location='cpu',weights_only=False)
    artifact.update(option_bank=EXPERT_OPTIONS,teacher_checkpoint_sha256=b.digest(checkpoint),
        independent_train_conditions=len(train),independent_validation_conditions=len(val))
    artifact['teacher_subgoal_alignment']=args.subgoal_alignment
    torch.save(artifact,target/'proposal.pt')


if __name__=='__main__':main()
