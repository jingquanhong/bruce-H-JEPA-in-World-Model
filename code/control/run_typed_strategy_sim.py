"""Offline typed-strategy worker; dependency injection stays in this process."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
import native_crossing_tasks
from typed_strategy_tasks import TypedStrategyTasks
import run_native_reference_sim as runner


def install_causal_rgb_archive():
    """Save the actual pre-action image, independently of MP4 compression."""
    import cv2,h5py
    import mujoco_crossing_env
    original=mujoco_crossing_env.Camera
    class RawCamera(original):
        def start_recording(self,save_to_filename,fps=50):
            super().start_recording(save_to_filename,fps)
            self.raw=h5py.File(Path(save_to_filename).with_name('causal_rgb.h5'),'x')
            self.raw.attrs['semantics']='Actual pre-action RGB; no temporal codec or future-frame references'
            self.raw.attrs['fps']=fps
            self.rgb=self.raw.create_dataset('pixels',shape=(0,224,224,3),maxshape=(None,224,224,3),dtype='u1',
                chunks=(1,224,224,3),compression='gzip',compression_opts=1)
        def render(self,*args,**kwargs):
            result=super().render(*args,**kwargs)
            if hasattr(self,'raw'):
                n=len(self.rgb);self.rgb.resize(n+1,axis=0)
                self.rgb[n]=cv2.resize(result[0],(224,224),interpolation=cv2.INTER_AREA)
            return result
        def stop_recording(self):
            try:super().stop_recording()
            finally:
                if hasattr(self,'raw'):self.raw.close();del self.raw
    mujoco_crossing_env.Camera=RawCamera


class RuleSelector:
    def __init__(self,checkpoint,experiment,out,obstacle,estimate,config):
        self.out=Path(out);self.config=config;self.done=False
    def observe(self,*args):pass
    def choose(self,tasks,est,state,clock):
        from hjepa_predictive_feedback import lift_selection_due
        if self.done or tasks.plan is None or tasks.plan_clock>.02:return
        preferred=getattr(self.config,'typed_force_strategy',None) or ('cross' if tasks.config.height<=.045 else 'bypass')
        try:clone=tasks.strategy_candidate(preferred)
        except ValueError:preferred='cross';clone=tasks.strategy_candidate(preferred)
        tasks.commit_strategy(clone,preferred,clock);self.done=True
        (self.out/'typed_strategy_decision.json').write_text(json.dumps(dict(selected=preferred,method='height_and_route_rule',
            observed_height=tasks.config.height,threshold=.045,future_physics_used=False,recorded_future_actions_used=False),indent=2)+'\n')
    def adjust(self,command,tasks):return command


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arguments',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--method',choices=('rule','forced_cross','forced_bypass','hjepa','flat','no_hierarchy','no_outcome'),default='hjepa')
    a=p.parse_args();values=relocate_recorded_paths(json.loads(a.arguments.read_text()));values.update(out=a.out,strategy='cross',hjepa_controller='predictive')
    for key in ('repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay','hjepa_checkpoint','hjepa_experiment','hjepa_proposal','hjepa_outcome_probe'):
        if values.get(key) is not None:values[key]=Path(values[key])
    native_crossing_tasks.NativeCrossingTasks=TypedStrategyTasks
    install_causal_rgb_archive()
    import hjepa_predictive_supervisor
    if a.method in ('rule','forced_cross','forced_bypass'):
        hjepa_predictive_supervisor.PredictiveSupervisor=RuleSelector
        values['hjepa_checkpoint']=Path('rule_selector_does_not_load_a_checkpoint')
        if a.method.startswith('forced_'):values['typed_force_strategy']=a.method[7:]
    else:
        from hjepa_typed_strategy import TypedStrategySupervisor
        hjepa_predictive_supervisor.PredictiveSupervisor=TypedStrategySupervisor
        values['hjepa_no_hierarchy']=a.method=='no_hierarchy'
        if a.method=='no_outcome':values['typed_outcome_probe']=None
    os.environ['BRUCE_AUDIT_DETOUR_ROUTE']='1'
    paths=[Path(__file__),Path(__file__).with_name('typed_strategy_tasks.py'),Path(__file__).with_name('hjepa_typed_strategy.py')]
    snapshots={p:p.read_bytes() for p in paths}
    try:runner.main(SimpleNamespace(**values))
    finally:
        if (a.out/'result.json').exists():
            result=relocate_recorded_paths(json.loads((a.out/'result.json').read_text()))
            (a.out/'physics_result_before_strategy_audit.json').write_text(json.dumps(result,indent=2)+'\n')
            decision=relocate_recorded_paths(json.loads((a.out/'typed_strategy_decision.json').read_text())) if (a.out/'typed_strategy_decision.json').exists() else {}
            strategy=decision.get('selected') or 'cross'
            result['strategy'].update(type=strategy,selector=a.method,selected_before_lift=bool(decision.get('selected')))
            if strategy=='bypass':
                qualified=result['success'] and result.get('detour_route_audit',{}).get('horizontal_detour_verified',False)
                result['strategy']['qualified_bypass']=qualified
                if result['success'] and not qualified:result.update(success=False,outcome='detour_route_not_satisfied',trial_complete=False)
            for path,data in snapshots.items():
                result['source_sha256'][str(path)]=hashlib.sha256(data).hexdigest()
                (a.out/'source_snapshot'/path.name).write_bytes(data)
            (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
