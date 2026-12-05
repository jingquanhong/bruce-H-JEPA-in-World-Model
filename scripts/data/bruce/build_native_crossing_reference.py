"""Build 5cm ankle/COM references from an actual stable native fixture.

Writes an offline candidate only; it never sends any robot commands.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sys.path.insert(0,str(a.source));from model_based_crossing import CrossingPlan
    f=json.loads(a.fixture.read_text());est=f['ESTIMATOR_STATE'];base=f['PLANNER_COMMAND']
    R=np.asarray(base['body_rot_matrix']);origin=np.mean([est[s+'_ankle_position'] for s in ('right','left')],axis=0)
    origin[2]=np.mean([est[s+'_foot_position'][2] for s in ('right','left')])
    feet=np.array([R.T@(np.asarray(est[s+'_ankle_position'])-origin) for s in ('right','left')])
    com=R.T@(np.asarray(base['com_position'])-origin)
    plan=CrossingPlan(com,feet,far=.12,height=.05,clearance=.025,landing_margin=.065,
                      transfer=1.,swing=.6,middle=.2,second_swing=.6,settle_forward_bias=0.,swing_profile='cycloid')
    times=np.arange(0,plan.ends[-1]+3.,.002);refs=[plan.sample(float(t)) for t in times]
    # Keep the preview's complete settling segment. The old core's separate
    # CaptureLanding object smooths its terminal override; native injection
    # uses no such object, so do not jump directly to the terminal COM.
    for t,ref in zip(times,refs):
        u=np.clip(t/plan.dt,0,plan.N);i=min(int(u),plan.N-1);s=u-i
        for axis in range(2):
            x=plan.solution[axis]
            ref[1][axis]=(1-s)*x[i]+s*x[i+1]
            ref[2][axis]=(1-s)*x[plan.N+1+i]+s*x[plan.N+2+i]
    phases=np.array([1 if x[0]==1 else 2 if x[0]==3 else 0 for x in refs])
    world=lambda points:np.asarray(points)@R.T+origin
    rotate=lambda vectors:np.asarray(vectors)@R.T
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,time=times,phase=phases,com=world([x[1] for x in refs]),
        com_velocity=rotate([x[2] for x in refs]),feet=world([x[4] for x in refs]),
        feet_velocity=rotate([x[5] for x in refs]))
    a.out.with_suffix('.json').write_text(json.dumps(dict(scope='Offline candidate reference; actual native balance backend must be validated',
        height_m=.05,sole_lift_m=.075,origin_native_world=origin.tolist(),com_height_above_estimated_ground_m=float(com[2]),
        initial_ankles_local=feet.tolist(),timing_ends_s=plan.ends.tolist(),lip_residual=plan.residual,
        actuator_commands_written=False,physical_crossing=False),indent=2)+'\n')
    print(a.out)


if __name__=='__main__':main()
