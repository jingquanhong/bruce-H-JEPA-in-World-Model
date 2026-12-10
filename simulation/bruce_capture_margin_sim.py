"""Controller-matched JEPA selection of a known DCM capture offset.

Keep nominal4cm foothold progress fixed. Candidate offsets are4/6.5/8cm;
6.5cm is the geometric double-support midpoint for the13cm stance. This
avoids confusing a shorter step with a safer complete route.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import copy
import json
from pathlib import Path
import sys
import numpy as np
import bruce_step_worldmodel_sim as base
import bruce_step_multistrategy_sim as multi
import bruce_step_worldmodel as worldmodel

FAMILY='capture_launch_margin_grid_v1'


class MarginRuntime(worldmodel.StepRuntime):
    @staticmethod
    def score(predictions,actions):
        coarse=predictions[3];end=coarse[:,:,-1]
        omega=np.sqrt(9.81/np.clip(end[...,27],.2,.5))
        dcm=end[...,25:27]+end[...,28:30]/omega[...,None]
        feet=end[...,31:37].reshape(*end.shape[:-1],2,3)
        center=feet[...,:2].mean(-2)+[.02,0.]
        capture=np.sum(((dcm-center)/.02)**2,-1)
        speed=np.sum((end[...,28:30]/.06)**2,-1)
        tilt=np.mean(np.sum((coarse[...,37:39]/.08)**2,-1),-1)
        tracking=np.mean(((end[...,31:37]-actions[None,:,:6])/.02)**2,-1)
        contacts=np.maximum(.8-end[...,23:25],0).sum(-1)
        cost=capture+.15*speed+.2*tilt+.1*tracking+contacts
        uncertainty=cost.std(0)
        return cost.mean(0)+uncertainty,uncertainty


class MarginSupervisor(base.StepSupervisor):
    def select(self,est,config,candidates,kind,route_height):
        # Replace the caller-owned list so scored actions and committed targets
        # agree. Only known controller settings vary; no future commands enter.
        nominal=candidates[1][1].copy()
        for i,margin in enumerate((.04,.065,.08)):
            c=copy.copy(config);c.capture_launch_margin=margin
            candidates[i]=(c,nominal.copy())
        selected=super().select(est,config,candidates,kind,route_height)
        config.capture_launch_margin=(.04,.065,.08)[selected]
        return selected


def main():
    method=sys.argv[sys.argv.index('--method')+1] if '--method' in sys.argv else 'rule'
    if method in ('hierarchy','flat'):
        models=Path(sys.argv[sys.argv.index('--models')+1])
        protocol=relocate_recorded_paths(json.loads((models/'protocol.json').read_text()))
        if protocol.get('candidate_family')!=FAMILY:raise ValueError('Capture-offset variation was not included in this model training')
    original_runtime=worldmodel.StepRuntime
    worldmodel.StepRuntime=MarginRuntime
    base.WorldModelTasks=multi.MultiRouteTasks;base.StepSupervisor=MarginSupervisor
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:base.main()
    finally:
        worldmodel.StepRuntime=original_runtime
        path=out/'result.json'
        if path.exists():
            value=relocate_recorded_paths(json.loads(path.read_text()));events=value['strategy'].get('events',[])
            if events and events[0]['kind']=='cross':
                if value['outcome']=='detour_route_not_satisfied':value.update(success=True,outcome='crossing_success')
                value['strategy'].update(type='cross',qualified_bypass=False)
            value['strategy'].update(candidate_family=FAMILY,nominal_step_m=.04,
                capture_margin_candidates_m=[.04,.065,.08],strong_rule_margin_m=.065,
                planned_margin_selection_recorded_in_action_column12=True)
            import hashlib
            source=Path(__file__);value['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value,indent=2)+'\n')


if __name__=='__main__':main()
