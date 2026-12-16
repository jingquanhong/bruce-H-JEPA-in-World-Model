"""Contact-aware local stepping experiments; no hardware, training or root forces.

Uses the same native phase guards. Foot touchdown depth is a bounded task
reference correction, never a pose assignment or fabricated contact signal.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]
from bruce_wide_detour_sim import RepeatedDetour
from model_based_crossing import minjerk


class ContactDetour(RepeatedDetour):
    def update(self,est,s,clock,**kwargs):
        command=super().update(est,s,clock,**kwargs)
        depth=float(getattr(self.config,'detour_touchdown_depth',.003))
        if not 0<=depth<=.006:raise ValueError('Touchdown reference correction exceeds6mm')
        if self.plan is not None and depth:
            for side,start,end in [('left',self.plan.ends[0],self.plan.ends[1]),('right',self.plan.ends[2],self.plan.ends[3])]:
                duration=.25*(end-start);u=float(np.clip((self.plan_clock-(end-duration))/duration,0,1))
                command[side+'_foot_position'][2]-=depth*minjerk(u)
                command[side+'_foot_velocity'][2]-=depth*30*u*u*(1-u)**2/duration
        return command


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arguments',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    import multistrategy_tasks
    import run_native_reference_sim as runner
    from run_typed_strategy_sim import install_causal_rgb_archive
    multistrategy_tasks.BypassTasks=ContactDetour
    values=relocate_recorded_paths(json.loads(a.arguments.read_text()));values.update(out=a.out,strategy='bypass',hjepa_checkpoint=None)
    for key in ('repo','fixture','sole_geometry','initial_native_angles','obstacle_spec','imu_replay'):
        if values.get(key) is not None:values[key]=Path(values[key])
    install_causal_rgb_archive();os.environ['BRUCE_AUDIT_DETOUR_ROUTE']='1'
    source=Path(__file__).read_bytes()
    try:runner.main(SimpleNamespace(**values))
    finally:
        if (a.out/'result.json').exists():
            path=a.out/'result.json';r=relocate_recorded_paths(json.loads(path.read_text()))
            qualified=r['success'] and r.get('detour_route_audit',{}).get('horizontal_detour_verified',False)
            r['strategy'].update(type='bypass',qualified_bypass=qualified,rolling_foothold_replanning=True)
            if r['success'] and not qualified:r.update(success=False,outcome='detour_route_not_satisfied')
            r['source_sha256'][str(Path(__file__))]=hashlib.sha256(source).hexdigest()
            (a.out/'source_snapshot'/Path(__file__).name).write_bytes(source)
            path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
