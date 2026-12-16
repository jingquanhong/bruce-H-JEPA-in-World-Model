"""Experimental native WBC contact Jacobians at estimated rolling sole edges.

Only native encoders/IMU/FK, observed switch masks and a fixed robot mesh enter.
The simulator's contacts, forces, body truth and obstacle shapes are not read.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json,runpy,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]


def skew(v):
    x,y,z=v;return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def point_kinematics(est,side,local):
    """Rigid point offset from native ankle, in the native generalized frame."""
    R=est[side+'_foot_rot_matrix'];offset=R@local
    Jw=R@est[side+'_foot_Jw'];omega=R@est[side+'_foot_ang_rate']
    alpha=R@est[side+'_foot_dJwdq']
    return dict(position=est[side+'_ankle_position']+offset,
        velocity=est[side+'_ankle_velocity']+np.cross(omega,offset),
        Jv=est[side+'_ankle_Jv']-skew(offset)@Jw,
        dJvdq=est[side+'_ankle_dJvdq']+np.cross(alpha,offset)+np.cross(omega,np.cross(omega,offset)))


def rolling_contacts(est,soles):
    result={k:v.copy() for k,v in est.items()}
    for side,vertices in zip(('right','left'),soles):
        R=est[side+'_foot_rot_matrix'];ankle=est[side+'_ankle_position']
        for name in ('toe','heel'):
            old=R.T@(est[side+'_'+name+'_position']-ankle)
            # Select the corresponding longitudinal mesh end, then the lowest
            # edge using measured orientation; never a simulator contact query.
            endpoint=vertices[:,0].max() if old[0]>vertices[:,0].mean() else vertices[:,0].min()
            subset=vertices[abs(vertices[:,0]-endpoint)<.001]
            height=(subset@R.T)[:,2]
            local=subset[height<=height.min()+.0002].mean(0)
            values=point_kinematics(est,side,local)
            for key,value in values.items():result[side+'_'+name+'_'+key]=value
        result[side+'_foot_position']=(result[side+'_toe_position']+result[side+'_heel_position'])/2
        result[side+'_foot_velocity']=(result[side+'_toe_velocity']+result[side+'_heel_velocity'])/2
    return result


def main():
    import native_wbc_private
    original=native_wbc_private.NativeWBCPrivate
    args_path=Path(sys.argv[sys.argv.index('--arguments')+1]);config=relocate_recorded_paths(json.loads(args_path.read_text()))
    geometry=Path(config['sole_geometry']);soles=[np.asarray(v) for v in relocate_recorded_paths(json.loads(geometry.read_text()))['vertices']]
    class RollingContactWBC(original):
        def set_state(self,state,leg_fk=None):
            est=super().set_state(state,leg_fk=leg_fk)
            if self.clock[0]>=2.6:
                est=rolling_contacts(est,soles);self.mm.ESTIMATOR_STATE.set(est)
            return est
    native_wbc_private.NativeWBCPrivate=RollingContactWBC
    out=Path(sys.argv[sys.argv.index('--out')+1]);source=Path(__file__).read_bytes()
    try:runpy.run_path(str(ROOT/'simulation/bruce_wide_detour_v2.py'),run_name='__main__')
    finally:
        native_wbc_private.NativeWBCPrivate=original
        if (out/'result.json').exists():
            path=out/'result.json';r=relocate_recorded_paths(json.loads(path.read_text()));r['rolling_contact_wbc']=dict(
                from_fixed_mesh_and_estimated_orientation=True,simulator_contacts_or_forces_used=False,activation_s=2.)
            r['source_sha256'][str(Path(__file__))]=hashlib.sha256(source).hexdigest()
            (out/'source_snapshot'/Path(__file__).name).write_bytes(source);path.write_text(json.dumps(r,indent=2)+'\n')


if __name__=='__main__':main()
