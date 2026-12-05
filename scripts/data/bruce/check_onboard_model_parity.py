"""Compare ARM AOT math with saved source equations in private arrays only.

No robot memory, serial, actuator workers or motor enable commands are used.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[key]='1'
import argparse,ast,json,sys,hashlib
from pathlib import Path
import numpy as np


def main(a):
    def audit(event,args):
        if event=='open' and isinstance(args[0],(str,bytes)) and os.fsdecode(args[0]).startswith(('/dev/tty','/dev/serial','/dev/shm','/dev/i2c','/dev/gpio')):
            raise RuntimeError('Hardware/shared-memory access forbidden')
        if event=='socket.connect':raise RuntimeError('Network access forbidden')
    sys.addaudithook(audit);sys.path.insert(0,str(a.repo))
    import Library.ROBOT_MODEL.BRUCE_kinematics as kin
    import Library.ROBOT_MODEL.BRUCE_dynamics as dyn
    def source(path):
        tree=ast.parse(path.read_text());body=[]
        for node in tree.body:
            if isinstance(node,ast.ImportFrom) and node.module=='numba.pycc':continue
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cc' for t in node.targets):continue
            if isinstance(node,ast.If) and '__name__' in ast.unparse(node.test):continue
            if isinstance(node,ast.FunctionDef):node.decorator_list=[d for d in node.decorator_list if not ast.unparse(d).startswith('cc.export')]
            body.append(node)
        tree.body=body;namespace={'__name__':'private_math_audit'}
        exec(compile(ast.fix_missing_locations(tree),str(path), 'exec'),namespace);return namespace
    paths=[a.repo/'Library/ROBOT_MODEL/BRUCE_KINEMATICS_AOT.py',a.repo/'Library/ROBOT_MODEL/BRUCE_DYNAMICS_AOT.py']
    ks,ds=[source(p) for p in paths];rng=np.random.default_rng(2291)
    q0=np.array(json.loads(a.initial.read_text())['native_joint_positions']);errors=[];samples=[]
    from scipy.spatial.transform import Rotation
    for i in range(24):
        q=q0+rng.normal(0,.025,10);dq=rng.normal(0,.2,10)
        R=Rotation.from_rotvec(rng.normal(0,.03,3)).as_matrix();p=np.array([.01,0.,.44]);w=rng.normal(0,.05,3);v=rng.normal(0,.05,3)
        ka,kb=kin.legFK(*q,*dq),ks['legFK'](*q,*dq)
        da,db=dyn.robotID(R,p,w,v,*q,*dq),ds['robotID'](R,p,w,v,*q,*dq)
        ke=[float(np.max(abs(x-y))) for x,y in zip(ka,kb)]
        de=[float(np.max(abs(x-y))) for x,y in zip(da,db)]
        errors.append(ke+de);samples.append(np.r_[q,dq,R.ravel(),p,w,v])
    values=np.array(errors);a.out.mkdir(parents=True,exist_ok=False)
    paths+=[Path(kin.__file__),Path(dyn.__file__),a.repo/'Settings/BRUCE_macros.py',a.repo/'Util/math_function.py']
    report=dict(hardware_actuated=False,shared_memory_attached=False,serial_opened=False,samples=len(errors),
        kinematics_max_abs_error=float(values[:,:34].max()),dynamics_max_abs_error=float(values[:,34:].max()),
        dynamics_field_max_abs_error=dict(zip(('H','CG','AG','dAGdq','COM_position','COM_velocity','angular_momentum'),values[:,34:].max(axis=0).tolist())),
        source_binary_math_parity=bool(values.max()<1e-8),
        sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (a.out/'model_parity.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.out/'model_parity_samples.npz',samples=np.array(samples),errors=values)
    print(json.dumps({k:v for k,v in report.items() if k!='sha256'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('repo','out','initial'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
