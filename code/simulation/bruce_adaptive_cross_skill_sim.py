"""Offline development: restore native adaptive touchdown for the cross skill.

Crossing uses NativeCrossingTasks directly instead of the fixed-foot bypass
update chain. Same rolling WBC, sensor estimator and physical guards remain.
This new executor profile must be represented explicitly before model use.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_robust_event_capture_sim as e
from native_crossing_tasks import NativeCrossingTasks
from native_dcm_landing import DCMLanding

FAMILY='adaptive_cross_skill_grid_v1'
SCHEMA='prepared_skill_profile24_remaining_v3'
ORIGINAL_ACTION=e.base.action_vector


def skill_action(config,est,targets,kind,origin,route_height):
    a=ORIGINAL_ACTION(config,est,targets,kind,origin,route_height)
    a[22]=2. if kind=='cross' else 1.
    return a


class AdaptiveCrossTasks(e.RobustEventCaptureTasks):
    def prepare_cross(self,est):
        super().prepare_cross(est)
        c=self.config
        self.landing=DCMLanding(self.plan,width=c.final_width,tracking_gain=c.foot_tracking,
            adaptive_x=c.adaptive_x,filter_tau=c.dcm_filter_tau,
            final_forward_bias=c.final_capture_forward_bias,
            early_second_capture=c.early_second_capture,lateral_capture_margin=c.final_capture_lateral_margin)

    def update(self,est,state,clock,**kwargs):
        if getattr(self,'selected_route',None)!='cross':return super().update(est,state,clock,**kwargs)
        # Bypass's fixed-foot capture override is inappropriate for adaptive
        # crossing. Retain the native observed gates and terminal controller.
        command=NativeCrossingTasks.update(self,est,state,clock,**kwargs)
        if self.plan is not None:
            for side,start,end in [('left',self.plan.ends[0],self.plan.ends[1]),
                                   ('right',self.plan.ends[2],self.plan.ends[3])]:
                duration=(end-start)*.25
                u=float(np.clip((self.plan_clock-(end-duration))/duration,0.,1.))
                command[side+'_foot_position'][2]-=.003*u**3*(10-15*u+6*u*u)
                command[side+'_foot_velocity'][2]-=.003*30*u*u*(1-u)**2/duration
        return command


def main():
    e.FAMILY=FAMILY;e.SCHEMA=SCHEMA;e.RobustEventCaptureTasks=AdaptiveCrossTasks
    e.base.action_vector=skill_action
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:e.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(controller_profile=FAMILY,
                adaptive_cross_landing=True,task_profile_action_index22=True,
                no_external_support=True,original_guards_unchanged=True)
            source=Path(__file__);r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
