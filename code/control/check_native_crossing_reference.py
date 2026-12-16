"""Private native WBC reference check. Never attaches robot shared memory.

This is a frozen-feedback computation check, not a dynamic rollout or a
successful crossing. The actual saved low-level math runs against private
arrays. No serial library or actuator worker is started.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import faulthandler
import inspect
import json
from pathlib import Path
import sys
import time
import types
import numpy as np


class PrivateSegment:
    def __init__(self, values):
        self.data={k:np.asarray(v,dtype=float).copy() for k,v in values.items()}
    def get(self):
        return {k:v.copy() for k,v in self.data.items()}
    def set(self, values, opt=None):
        for k,v in values.items():self.data[k]=np.asarray(v,dtype=float).copy()


def native_generator(repo, fixture, fixed_pattern=False,contact_aware=False,stance_pitch_weight=0.,stance_yaw_constraint=False,stance_yaw_preparation_only=False,restore_unloaded=False):
    private=types.ModuleType('Startups.memory_manager')
    for k,v in fixture.items():setattr(private,k,PrivateSegment(v))
    for k in private.THREAD_STATE.data:private.THREAD_STATE.data[k][:]=1
    sys.path.insert(0,str(repo))
    import Startups
    Startups.memory_manager=private
    sys.modules['Startups.memory_manager']=private
    import Settings.BRUCE_data as rds
    import Play.Walking.low_level as native
    assert native.MM is private and rds.MM is private
    clock=[0.]
    rds.safe_input=lambda *_:'y'
    rds.BRUCE.get_time=lambda self:clock[0]
    source=inspect.getsource(native.main_loop)
    source=source.replace('    check_simulation_or_estimation_thread(Bruce)\n','')
    marker='            # check time to ensure that the whole-body controller'
    if marker not in source:raise RuntimeError('Native loop layout differs; refusing extraction')
    source=source.split(marker)[0]
    source=source.replace('    while True:\n',"    yield {'ready':True}\n    while True:\n",1)
    source+='\n        yield dict(torque=tau_des.copy(), position=q_des.copy(), velocity=dq_des.copy(), phase=Bs, contact_forces=F_sol.copy() if "F_sol" in locals() else np.zeros(12), qp_status=locals().get("sol").info.status if "sol" in locals() else "setup")\n'
    namespace=dict(native.__dict__)
    if contact_aware:
        from native_contact_constraints import wrap_native_contact_tasks
        namespace['cost_update'],namespace['constraint_update']=wrap_native_contact_tasks(native.cost_update,native.constraint_update,
            lambda:private.ESTIMATOR_STATE.get()['foot_contacts'],stance_pitch_weight=stance_pitch_weight,restore_unloaded=restore_unloaded)
    if stance_yaw_constraint:
        from native_stance_yaw import wrap_stance_yaw_constraint
        namespace['constraint_update']=wrap_stance_yaw_constraint(namespace['constraint_update'],private.LEG_STATE.get,
            lambda:int(private.PLANNER_COMMAND.get()['phase'][0]),preparation_only=stance_yaw_preparation_only)
    if fixed_pattern:
        # Retain explicit structural zeros in private simulation. Ideal
        # axis-aligned initial states otherwise change CSC nonzero counts,
        # which the original native update assumes are constant.
        def dense_pattern(values):
            values=np.asarray(values)
            rows,cols=values.shape
            return native.sparse.csc_matrix((values.T.ravel(),np.tile(np.arange(rows),cols),np.arange(cols+1)*rows),shape=values.shape)
        namespace['private_dense_csc']=dense_pattern
        source=source.replace('sparse.csc_matrix(PP)','private_dense_csc(PP)').replace('sparse.csc_matrix(AA)','private_dense_csc(AA)')
    exec(compile(source,str(repo/'Play/Walking/low_level.py')+'<private-generator>','exec'),namespace)
    generator=namespace['main_loop']()
    assert next(generator)=={'ready':True}
    return generator,private,clock


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    faulthandler.dump_traceback_later(20,repeat=True)
    os.environ['BRUCE_STATIONARY_HIP_YAW_HOLD']='1'
    os.environ['BRUCE_STATIONARY_ATTITUDE_SCALE']='.5'
    os.environ['BRUCE_SUPPORTED_TRANSLATION_TRACKING']='1'
    fixture=relocate_recorded_paths(json.loads(a.fixture.read_text()))
    generator,mm,clock=native_generator(a.repo,fixture)
    reference=np.load(a.reference);base={k:np.asarray(v,dtype=float) for k,v in fixture['PLANNER_COMMAND'].items()}
    rows=[];period=[]
    for i in range(300+len(reference['time'])):
        if i%500==0:print('PRIVATE_STEP',i,flush=True)
        clock[0]=i*.002
        mm.ESTIMATOR_STATE.data['time_stamp'][:]=clock[0]
        plan={k:v.copy() for k,v in base.items()}
        if i>=300:
            j=i-300
            plan.update(phase=np.array([reference['phase'][j]]),mode=np.ones(1),
                com_position=reference['com'][j],com_velocity=reference['com_velocity'][j])
            for k,side in enumerate(('right','left')):
                plan[side+'_foot_position']=reference['feet'][j,k]
                plan[side+'_foot_velocity']=reference['feet_velocity'][j,k]
                plan[side+'_foot_rot_matrix']=base['body_rot_matrix']
                plan[side+'_foot_ang_rate']=np.zeros(3)
        mm.PLANNER_COMMAND.set(plan)
        started=time.perf_counter();row=next(generator);period.append((time.perf_counter()-started)*1000)
        if i>=300:rows.append(row)
    arrays={k:np.array([r[k] for r in rows]) for k in ('torque','position','velocity','phase','qp_status')}
    np.savez_compressed(a.out/'native_outputs.npz',**arrays)
    from_matrix=np.zeros((10,10))
    for offset,sign in ((0,-1),(5,1)):
        from_matrix[offset:offset+5,offset:offset+5]=np.array([[-1,0,0,0,0],[0,-.5,-.5,0,0],[0,.5,-.5,0,0],[0,0,0,sign,0],[0,0,0,-sign,-sign]])
    motor_torque=arrays['torque']@from_matrix
    motor_velocity=np.linalg.solve(from_matrix,arrays['velocity'].T).T
    result=dict(scope='Frozen real standing feedback; private native WBC; NOT dynamic simulation or physical actuation',
        hardware_actuated=False,shared_memory_attached=False,crossing_success=None,
        samples=len(rows),all_finite=all(np.isfinite(arrays[k]).all() for k in ('torque','position','velocity')),
        qp_status_counts={str(k):int(v) for k,v in zip(*np.unique(arrays['qp_status'],return_counts=True))},
        max_motor_torque_Nm=np.max(abs(motor_torque),axis=0).tolist(),
        max_motor_speed_rad_s=np.max(abs(motor_velocity),axis=0).tolist(),
        work_ms=dict(zip(('median','p95','max'),np.percentile(period,[50,95,100]).tolist())))
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
