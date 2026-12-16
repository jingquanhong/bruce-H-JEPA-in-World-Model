"""Opt-in sensor-only per-cycle world-model experiment; never accesses hardware.

The proven prepared/rolling-contact gait remains the executor. All phase,
actuator, tilt, contact and full-sole route checks are inherited unchanged.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'simulation'), str(ROOT/'control')]
import bruce_calibrated_start_detour as prepared
from native_crossing_tasks import NativeCrossingTasks, anchors_from_est

SUPERVISOR = None
SCHEMA = 'prepared_rolling_step_v1'


def physical(est):
    """40 observed values: common25, COM3, velocity3, ankles6, body-up3."""
    # q/dq conventions match the existing shared-encoder real/sim conversion.
    q = np.asarray(est['joint_pos']) if 'joint_pos' in est else None
    # Native estimator's generalized coordinates are handled by the supervisor
    # from the actual controller proprio packet; this function returns geometry.
    return np.r_[est['com_position'], est['com_velocity'],
                 anchors_from_est(est).reshape(-1), est['body_rot_matrix'][2]]


def relative(x, origin):
    x = np.array(x, dtype=np.float32, copy=True)
    x[...,25:28] -= origin
    x[...,31:34] -= origin
    x[...,34:37] -= origin
    return x


def action_vector(config, est, targets, kind, origin, route_height):
    """Known *task* settings, never future feedback-dependent motor requests."""
    return np.r_[(targets-origin).reshape(-1), route_height-origin[2],
        config.transfer, config.swing, config.middle, config.second_swing,
        config.clearance, config.capture_launch_margin, config.forward_capture_margin,
        kind == 'forward', kind == 'cross',
        config.near-origin[0], config.near+config.depth-origin[0],
        config.obstacle_y_min-origin[1], config.obstacle_y_max-origin[1],
        config.height, .003, 1., 1.].astype(np.float32)


class StepSupervisor:
    def __init__(self, checkpoint, experiment, out, obstacle, estimate, config):
        global SUPERVISOR
        self.config=config; self.out=Path(out); self.geometry_map=None
        self.rows=[]; self.rgb=[]; self.proprio=[]; self.states=[]; self.clocks=[]
        self.runtime=None
        if config.step_method in ('hierarchy','flat'):
            from bruce_step_worldmodel import StepRuntime
            self.runtime=StepRuntime(Path(config.step_models),config.step_method)
        self.rng=np.random.default_rng(config.seed+91231)
        SUPERVISOR=self

    def observe(self,pixels,proprio,previous_block,clock):
        import cv2
        self.rgb.append(cv2.resize(np.asarray(pixels)[...,:3],(64,64),interpolation=cv2.INTER_AREA).astype('uint8'))
        self.proprio.append(np.asarray(proprio,dtype=np.float32).copy())
        self.clocks.append(float(clock))

    def choose(self,tasks,est,state,clock):
        from scipy.spatial.transform import Rotation
        p=self.proprio[-1]
        R=Rotation.from_quat(np.r_[p[21:24],p[20]]).as_matrix()
        common=np.r_[p[:20],R.T@p[24:27],p[30:32]]
        self.states.append(np.r_[common,physical(est)].astype(np.float32))

    def adjust(self,command,tasks): return command

    def select(self,est,config,candidates,kind,route_height):
        if len(self.states)<9: raise RuntimeError('Missing causal step history')
        origin=anchors_from_est(est).mean(0)
        context=relative(np.asarray(self.states[-9:]),origin)
        proprio=np.asarray(self.proprio[-9:])
        pixels=np.asarray(self.rgb[-9:])
        actions=np.stack([action_vector(c,est,targets,kind,origin,route_height)
                          for c,targets in candidates])
        method=self.config.step_method
        scores=None; uncertainty=None; predictions=None; elapsed=0.
        if method=='collect': selected=int(self.rng.integers(len(candidates)))
        elif method=='rule': selected=1
        else:
            begin=time.perf_counter()
            predictions=self.runtime.forecast(context,proprio,pixels,actions)
            # Observation-space objective fixed before validation. Progress is
            # measured against the reachable target, stability against upright,
            # low COM speed and observed support at cycle end. No outcome head.
            scores,uncertainty=self.runtime.score(predictions,actions)
            selected=int(np.argmin(scores)); elapsed=time.perf_counter()-begin
        row=dict(clock=float(est['time_stamp'][0])-.6, last_observation_s=self.clocks[-1],
            observation_lag_s=float(est['time_stamp'][0])-.6-self.clocks[-1],
            stage=len(self.rows),kind=kind,origin=origin.tolist(),
            context=context.tolist(),proprio=proprio.tolist(),pixels=pixels.tolist(),
            actions=actions.tolist(),selected=selected,method=method,
            scores=None if scores is None else scores.tolist(),
            uncertainty=None if uncertainty is None else uncertainty.tolist(),
            inference_wall_s=elapsed, schema=SCHEMA,
            future_observations_used=False,future_motor_requests_used=False,
            hidden_plant_parameters_used=False,root_support_used=False)
        # Large causal contexts go into NPZ; keep the readable log compact.
        n=len(self.rows); self.rows.append(row)
        arrays=dict(context=context,proprio=proprio,pixels=pixels,actions=actions,origin=origin)
        if predictions is not None:
            arrays.update({f'prediction_{k}':v for k,v in predictions.items()})
        np.savez_compressed(self.out/f'step_decision_{n:03d}.npz',**arrays)
        log={k:v for k,v in row.items() if k not in ('context','proprio','pixels')}
        with (self.out/'step_decisions.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
        return selected

    def save(self):
        count=len(self.states)
        np.savez_compressed(self.out/'step_observations.npz',clock=np.asarray(self.clocks[:count]),
            state=np.asarray(self.states),proprio=np.asarray(self.proprio[:count]),pixels=np.asarray(self.rgb[:count]))


class WorldModelTasks(prepared.PreparedStartDetour):
    def prepare(self,est,**kwargs):
        if float(est['time_stamp'][0])-.6 < 2.7-1e-8:return
        base=prepared.short.planar.recovery.base
        feet=anchors_from_est(est);center=feet[:,:2].mean(0)
        if not hasattr(self,'route_height'):
            self.route_height=float(est['com_position'][2]);self.near_x=feet[:,0].copy()
            self.route_y=float(self.config.obstacle_y_max)+max(abs(v[:,1]).max() for v in self.soles)+.09
            self.route_x=self.config.near+self.config.depth+self.config.margin
        bounds=[v@est[side+'_foot_rot_matrix'].T+feet[i]
                for i,(side,v) in enumerate(zip(('right','left'),self.soles))]
        clear=min(b[:,1].min() for b in bounds)>self.config.obstacle_y_max+.015
        kind='forward' if clear else 'lateral'
        candidates=[]
        # Both methods receive identical bounded candidates. Nominal index1 is
        # the strong prepared controller; alternatives vary length, not guards.
        for increment in (.03,.04,.05):
            import copy
            c=copy.copy(self.config);targets=feet.copy()
            if not clear:
                step=min(increment,max(.015,self.route_y-center[1]))
                targets[:,1]=center[1]+step+[-.065,.065];targets[:,0]=self.near_x
            else:
                targets[:,0]=np.minimum(feet[:,0]+increment,self.route_x)
                targets[:,1]=center[1]+[-.065,.065]
            candidates.append((c,targets))
        chosen=SUPERVISOR.select(est,self.config,candidates,kind,self.route_height)
        selected,targets=candidates[chosen]
        self.done=bool(clear and (targets[:,0]>=self.route_x-1e-8).all())
        self.baseplan['com_position']=est['com_position'].copy();self.baseplan['com_position'][2]=self.route_height
        self.baseplan['com_velocity']=np.zeros(3)
        NativeCrossingTasks.prepare(self,est,landing_targets_world=targets,local_origin_xy=True,
            obstacle_height=0.,enable_landing=False)
        self.plan.launch_margin=self.config.capture_launch_margin
        self.plan.planar_forward_capture=bool(clear)
        self.plan.forward_capture_margin=self.config.forward_capture_margin
        prepared.short.planar.FORWARD_ACTIVE=bool(clear);self.recovery=None
        event=dict(stage=self.stage,clock=float(est['time_stamp'][0])-.6,kind=kind,
            estimated_center=center.tolist(),footholds=targets.tolist(),route_height=self.route_height,
            route_x=self.route_x,route_y=self.route_y,observed_y_max=self.config.obstacle_y_max,
            whole_soles_clear_observed_side=bool(clear),footholds_fixed_during_swing=True,
            highlevel_worldmodel_used=self.config.step_method in ('hierarchy','flat'),
            candidate_index=chosen)
        self.strategy_events.append(event)
        with (Path(self.config.out)/'route_replanning.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arguments',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=('collect','rule','hierarchy','flat'),default='rule')
    p.add_argument('--models',type=Path);a=p.parse_args()
    import run_native_reference_sim as runner
    import hjepa_predictive_supervisor as supervisors
    original_runner=runner.main
    def run(config):
        config.hjepa_checkpoint=Path('step_supervisor_no_legacy_checkpoint')
        config.hjepa_controller='predictive';config.hjepa_coarse_horizon=.24
        config.step_method=a.method;config.step_models=None if a.models is None else str(a.models)
        return original_runner(config)
    planar=prepared.short.planar
    original_task,original_cal=planar.PlanarCaptureDetour,planar.recovery.StationaryGyroCalibration
    planar.PlanarCaptureDetour=WorldModelTasks
    planar.recovery.StationaryGyroCalibration=prepared.PreparedGyroCalibration
    runner.main=run;supervisors.PredictiveSupervisor=StepSupervisor
    # The inherited CLI consumes only its arguments, not this opt-in extension.
    sys.argv=[sys.argv[0],'--arguments',str(a.arguments),'--out',str(a.out)]
    try:planar.main()
    finally:
        if SUPERVISOR is not None:SUPERVISOR.save()
        runner.main=original_runner
        planar.PlanarCaptureDetour=original_task;planar.recovery.StationaryGyroCalibration=original_cal
        path=a.out/'result.json'
        if path.exists():
            value=relocate_recorded_paths(json.loads(path.read_text()));source=Path(__file__)
            value['strategy'].update(step_schema=SCHEMA,step_method=a.method,
                learned_highlevel=a.method in ('hierarchy','flat'),
                continuous_cycle_replanning=True,worldmodel_decisions=0 if SUPERVISOR is None else len(SUPERVISOR.rows))
            value['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (a.out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':main()
