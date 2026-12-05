"""Causal offline imagination teacher on recorded states, with episode splits.

Replay supplies only measurements up to each decision and past executed tasks.
No future observation, recorded future action or physics rollout enters labels.
These are imagined cost labels, not successful physical-policy demonstrations.
"""
import argparse,copy,json,sys
from pathlib import Path
from types import SimpleNamespace
import cv2,numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from native_wbc_private import NativeWBCPrivate
from native_crossing_tasks import NativeCrossingTasks
from hjepa_predictive_feedback import native_estimate,bias_command
from hjepa_predictive_supervisor import PredictiveSupervisor


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((a.collection/'manifest.json').read_text());ctl=None;records=[]
    for case in manifest['cases']:
        run=Path(case['settings']['out']);config=json.loads((run/'arguments.json').read_text())
        config.update(hjepa_dynamics_screen=False,hjepa_no_risk=False,hjepa_no_hierarchy=False,
            hjepa_replanning_interval=.12,hjepa_candidate_mode='full',hjepa_proposal=None,hjepa_coarse_horizon=.24,
            obstacle_width=.5,strategy='cross')
        cfg=SimpleNamespace(**config);fixture=json.loads(Path(cfg.fixture).read_text())
        if ctl is None:ctl=NativeWBCPrivate(Path(cfg.repo),fixture)
        tasks=NativeCrossingTasks(cfg,{k:np.asarray(v) for k,v in fixture['PLANNER_COMMAND'].items()})
        out=a.out/case['id'];out.mkdir();geometry=dict(height=cfg.height,depth=cfg.depth,near=cfg.near)
        teacher=PredictiveSupervisor(a.checkpoint,a.experiment,out,geometry,ctl.estimate,cfg)
        perception_file=run/'perception.json';measured=json.loads(perception_file.read_text()) if perception_file.exists() else None
        perception_applied=False
        trace=np.load(run/'trace.npz');raw=np.c_[trace['controller_proprio'],trace['state'][:,3:6]]
        commands=np.c_[trace['state'][:,1],trace['tasks'][:,:12]].reshape(-1,130)
        capture=cv2.VideoCapture(str(run/'execution.mp4'));maximum_task_difference=0.
        for i,measurement in enumerate(raw):
            clock=i*.002;est,state=native_estimate(measurement,ctl.estimate,clock)
            if measured is not None and not perception_applied and clock>=measured['clock_s']-1e-8:
                for key in ('near','depth','height'):setattr(cfg,key,measured['envelope'][key])
                cfg.obstacle_width=measured['envelope']['width']
                geometry=dict(height=cfg.height,depth=cfg.depth,near=cfg.near);teacher.obstacle=geometry
                from depth_obstacle_map import DepthObstacleMap
                grid=np.load(run/'depth_observation.npz')
                teacher.geometry_map=DepthObstacleMap(grid['height_map'],grid['observed'],grid['origin'],
                    float(grid['resolution']),measured['envelope'],measured['diagnostics'])
                perception_applied=True
            if clock>=2. and tasks.plan is None:tasks.prepare(est)
            if i%10==0:
                good,image=capture.read()
                if not good:raise RuntimeError('Video/encoder alignment missing')
                rgb=cv2.cvtColor(cv2.resize(image,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
                rgb=np.asarray(Image.fromarray(rgb).resize((64,64),Image.Resampling.BOX))
                previous=commands[i//10-1] if i>=10 else None
                teacher.observe(rgb,measurement,previous,clock)
                teacher.target_bias=np.array([cfg.constant_task_bias_x,cfg.constant_task_bias_y])
                teacher.choose(copy.deepcopy(tasks),est,state,clock)
            command=tasks.update(est,state,clock,active=tasks.plan is not None)
            if clock>=2.9:command=bias_command(command,tasks,[cfg.constant_task_bias_x,cfg.constant_task_bias_y])
        capture.release()
        perception=dict(envelope=dict(geometry,width=cfg.obstacle_width))
        (out/'result.json').write_text(json.dumps(dict(geometry_input=dict(source='provided experiment geometry',perception=perception),
            offline_teacher_only=True,physical_policy_executed=False,source_run=str(run),split=case['split']),indent=2))
        records.append(dict(run=str(out),split=case['split'],source_run=str(run),decisions=len(teacher.decisions)))
        (a.out/'manifest.json').write_text(json.dumps(dict(episodes=records,uses_recorded_future=False,uses_physics_rollout=False),indent=2))
        print('TEACHER_EPISODE',case['id'],len(teacher.decisions),flush=True)


if __name__=='__main__':main()
