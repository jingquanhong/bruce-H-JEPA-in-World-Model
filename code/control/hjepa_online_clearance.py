"""Online model-selected swing clearance, for offline physics only.

Candidates are generated from current estimator/controller state. No recorded
future commands, simulated future states, or episode outcomes enter selection.
The model selects a task parameter; contact gates and WBC retain feedback.
"""

from tools.project_paths import relocate as relocate_recorded_paths
from collections import deque
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'simulation'))


def task_vector(command):
    return np.r_[command['phase'],command['com_position'],command['com_velocity'],
                 command['right_foot_position'],command['left_foot_position']]


def propose(tasks,est,state,clock,clearances=(.001,.02,.04),horizon=12):
    """Nominal 500Hz task futures with held measured state, not future sensing.

    Only proposal clones advance nominal phase. Actual contact gates remain
    active during execution; phase readiness is not predicted by this function.
    """
    if horizon!=12 or tasks.plan is None:raise ValueError('Prepared tasks and 0.24s horizon required')
    if tasks.config.feedback_prediction_ms<0:raise ValueError('Invalid task lookahead')
    candidates=[]
    for clearance in clearances:
        if not 0<clearance<=.05:raise ValueError('Clearance outside experiment bounds')
        clone=copy.deepcopy(tasks)
        clone.config=copy.copy(tasks.config)
        clone.config.support_gate=False
        clone.config.clearance=float(clearance)
        clone.plan.height=tasks.config.height+clearance
        commands=[]
        for k in range(10*horizon):
            command=clone.update(est,state,clock+.002*k,active=True)
            commands.append(task_vector(command))
        candidates.append(np.asarray(commands).reshape(horizon,130))
    return np.asarray(candidates,dtype=np.float32)


class OnlineClearanceSupervisor:
    def __init__(self,checkpoint,experiment,out,obstacle):
        import torch
        import h5py
        import bruce_hjepa as b
        self.b=b;self.out=Path(out);self.obstacle=obstacle
        self.model,self.cfg,self.artifact,self.device,_=b.load_checkpoint(Path(checkpoint))
        if not self.cfg.get('bruce_identity_proprio',False):raise ValueError('Observable pose model required')
        self.checkpoint_sha=b.digest(checkpoint)
        assessment=relocate_recorded_paths(json.loads((Path(checkpoint).parent/'planning_readiness.json').read_text()))
        if assessment['checkpoint_sha256']!=self.checkpoint_sha or not assessment['allow_offline_selection']:
            raise ValueError('Checkpoint did not pass offline forecast checks')
        if assessment.get('validation_horizon_s',0)<.24:raise ValueError('0.24s forecast not validated')
        auxiliary=torch.load(Path(checkpoint).parent/'probes.pt',map_location='cpu',weights_only=False)
        if auxiliary['checkpoint_sha256']!=self.checkpoint_sha:raise ValueError('Stale model auxiliaries')
        self.auxiliary=auxiliary
        with h5py.File(Path(experiment)/'data/bruce_train.h5') as f:self.train_actions=f['action'][:]
        self.pixels=deque(maxlen=9);self.proprio=deque(maxlen=9);self.actions=deque(maxlen=8)
        self.previous_time=None;self.decided=set();self.decisions=[]

    def observe(self,pixels,proprio,previous_block,clock):
        import cv2
        from PIL import Image
        p=np.asarray(proprio,dtype=np.float32)
        if p.shape!=(35,) or not np.isfinite(p).all():raise ValueError('Causal observed pose required')
        if self.previous_time is not None:
            if abs(clock-self.previous_time-.02)>1e-7:raise ValueError('Discontinuous observation clock')
            if np.shape(previous_block)!=(130,):raise ValueError('Missing previously executed tasks')
            self.actions.append(np.asarray(previous_block,dtype=np.float32).copy())
        rgb=cv2.resize(np.asarray(pixels)[...,:3],(224,224),interpolation=cv2.INTER_AREA)
        rgb=np.asarray(Image.fromarray(rgb.astype('uint8')).resize((64,64),Image.Resampling.BOX))
        self.pixels.append(rgb);self.proprio.append(p.copy());self.previous_time=clock

    def choose(self,tasks,est,state,clock):
        from bruce_geometry_decoder import decode_latent_geometry
        if len(self.pixels)<9 or tasks.plan is None:return
        # Change lift amplitude only before the swing, where position/velocity
        # are zero. Never jump the trajectory amplitude in midair.
        boundary=None
        # First experiment selects once before the first swing. Changing the
        # shared amplitude just before swing two would also perturb the first
        # foot's unfinished landing. A per-foot smooth replan is future work.
        for index in (0,):
            end=float(tasks.plan.ends[index])
            if index not in self.decided and end-.025<=tasks.plan_clock<=end+1e-8:
                boundary=index;break
        if boundary is None:return
        started=time.perf_counter();clearances=(.001,.02,.04)
        candidates=propose(tasks,est,state,clock,clearances)
        obs=dict(pixels=np.asarray(self.pixels),proprio=np.asarray(self.proprio))
        past=np.asarray(self.actions)
        support=self.b.support_check(candidates,self.train_actions)
        valid=[i for i,s in enumerate(support) if s['passed']]
        rows=[dict(clearance_m=c,support=s,score=None) for c,s in zip(clearances,support)]
        predictions={};chosen=None
        if valid:
            predictions=self.b.imagine(self.model,self.cfg,obs,past,candidates[valid],self.artifact,self.device)
            decode=lambda z:decode_latent_geometry(z,self.cfg,self.artifact)
            costs,details=self.b.candidate_cost(predictions,self.auxiliary['goal_embeddings'],
                self.auxiliary['probes'],self.obstacle,decode)
            # Fixed small lift-effort preference, declared before held-out runs.
            # This does not model motor torque or promise a feasible landing.
            for local,i in enumerate(valid):
                effort=.01*(clearances[i]/.02)**2
                rows[i].update(score=float(costs[local]+effort),lift_effort_cost=effort,**details[local])
            chosen=min(valid,key=lambda i:rows[i]['score'])
            tasks.plan.height=tasks.config.height+clearances[chosen]
        event=dict(clock_s=clock,plan_clock_s=tasks.plan_clock,boundary=boundary,
            checkpoint_sha256=self.checkpoint_sha,candidates=rows,selected_index=chosen,
            selected_clearance_m=None if chosen is None else clearances[chosen],
            fallback='retain current clearance' if chosen is None else None,
            horizon_s=.24,proposal='current controller clone; held observed state; nominal phase progression',
            execution='selected clearance parameter; live estimator feedback/contact gates/WBC',
            future_observations_used=False,recorded_future_commands_used=False,
            obstacle_geometry_source='provided experiment dimensions; not vision estimation',
            inference_wall_s=time.perf_counter()-started)
        self.decisions.append(event);self.decided.add(boundary)
        number=len(self.decisions)
        prediction_arrays={f'level{k}':v for k,v in predictions.items()}
        np.savez_compressed(self.out/f'hjepa_decision_{number}.npz',**obs,past_actions=past,
            candidates=candidates,valid_candidate_indices=np.asarray(valid),**prediction_arrays)
        self.b.save_json(self.out/'hjepa_decisions.json',dict(decisions=self.decisions,
            physical_execution=True,hardware_actuated=False,parameter_selection_only=True))
        print('HJEPA_SELECTION',json.dumps(event),flush=True)
