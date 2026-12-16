"""Common high stance, then a controlled double-support crouch for crossing.

The bypass skill keeps its validated stance. Crossing first lowers COM through
the same WBC and observed contacts; the simulator is never reinitialized.
Learned modes are rejected until the preparation phase has matched training.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_parameterized_cross_v3_sim as known

a=known.a
FAMILY='common_stance_posture_transition_v1'
SCHEMA='posture_transition_feedback24_v10'


def transition_sample(start,target,elapsed,duration):
    u=float(np.clip(elapsed/duration,0.,1.));delta=target-start
    return (start+delta*u**3*(10-15*u+6*u*u),
            delta*30*u*u*(1-u)**2/duration)


class PostureTransitionTasks(known.compact.CompactCrossTasks):
    def log_transition(self,**row):
        with (Path(self.config.out)/'preparation_transition.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')

    def prepare(self,est,**kwargs):
        clock=float(est['time_stamp'][0])-.6
        if clock<2.7-1e-8:return
        if not hasattr(self,'selected_route'):
            requested=getattr(self.config,'step_route','auto')
            self.selected_route=('cross' if self.config.height<=.045 else 'bypass') if requested=='auto' else requested
            self.log_transition(event='route',clock=clock,route=self.selected_route,
                selection='Observed-height rule' if requested=='auto' else 'Forced development route',
                observed_height_m=float(self.config.height),common_start=True,physics_reinitialized=False)
        if self.selected_route!='cross':
            self.config.foot_tracking=0.;self.config.tracking_law='legacy'
            return super().prepare(est,**kwargs)
        if not hasattr(self,'preparation'):
            duration=float(getattr(self.config,'cross_preparation_duration_s',1.2))
            if not .8<=duration<=2.5:raise ValueError('Preparation duration outside0.8..2.5sec')
            contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
            if not contacts.all():return
            bits=np.asarray(est['foot_contacts'],dtype=bool)
            points=np.asarray([est[f'{s}_{p}_position'] for s in ('right','left') for p in ('toe','heel')])
            target=np.asarray(est['com_position']).copy()
            target[2]=float(np.mean(points[bits,2]))+.351
            if not .005<=est['com_position'][2]-target[2]<=.05:
                raise ValueError('Preparation requires5..50mm observed COM lowering')
            self.preparation=dict(start=clock,duration=duration,origin=np.asarray(est['com_position']).copy(),
                                  target=target,finished=False,ready_since=None)
            self.hold_ready=False
            self.log_transition(event='start',clock=clock,origin=self.preparation['origin'].tolist(),
                target=target.tolist(),duration_s=duration,external_support=False)
            return
        p=self.preparation
        if not p['finished']:return
        ready=(np.asarray(est['foot_contacts']).reshape(2,2).any(1).all()
            and abs(est['com_position'][2]-p['target'][2])<.008
            and np.linalg.norm(est['com_velocity'][:2])<.04
            and abs(est['com_velocity'][2])<.025
            and est['body_rot_matrix'][2,2]>.996)
        p['ready_since']=clock if ready and p['ready_since'] is None else p['ready_since'] if ready else None
        if p['ready_since'] is None or clock-p['ready_since']<.20:
            if clock-p['start']>p['duration']+3.:
                self.gate_fault=True
                if not p.get('timeout_logged'):
                    self.log_transition(event='settle_timeout',clock=clock);p['timeout_logged']=True
            return
        self.config.foot_tracking=1.;self.config.tracking_law='acceleration'
        self.config.clearance=.01;self.config.cross_forward_capture_margin=0.
        self.hold_ready=True
        self.log_transition(event='ready',clock=clock,observed_com=est['com_position'].tolist(),
                            observed_velocity=est['com_velocity'].tolist())
        return super().prepare(est,**kwargs)

    def update(self,est,state,clock,**kwargs):
        command=super().update(est,state,clock,**kwargs)
        if self.plan is not None or not hasattr(self,'preparation'):return command
        p=self.preparation
        position,velocity=transition_sample(p['origin'],p['target'],clock-p['start'],p['duration'])
        command['com_position']=position;command['com_velocity']=velocity
        self.baseplan['com_position']=position.copy();self.baseplan['com_velocity']=velocity.copy()
        if clock-p['start']>=p['duration']:
            p['finished']=True;self.hold_origin=position.copy();self.hold_delta=np.zeros(3)
            self.hold_clock=None;self.hold_ready=True
        return command


ORIGINAL_ACTION=a.skill_action


def action_vector(config,est,targets,kind,origin,route_height):
    action=ORIGINAL_ACTION(config,est,targets,kind,origin,route_height)
    if kind=='cross':
        action[22]=8.
        if config.transfer or config.swing or config.middle:action[13]=0.
    return action


def main():
    method=sys.argv[sys.argv.index('--method')+1] if '--method' in sys.argv else 'rule'
    if method not in ('rule','collect'):raise ValueError('Posture preparation needs matched training before learned control')
    known.compact.CompactCrossTasks=PostureTransitionTasks
    known.FAMILY=FAMILY;known.SCHEMA=SCHEMA;a.skill_action=action_vector
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:known.main()
    finally:
        if out.exists() and not (out/'step_decisions.jsonl').exists():(out/'step_decisions.jsonl').touch()
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(common_high_initial_stance=True,
                crossing_preparation='Observed closed-loop double-support COM lowering',
                no_pose_reset=True,learned_preparation_profile_fitted=False)
            source=Path(__file__);r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
