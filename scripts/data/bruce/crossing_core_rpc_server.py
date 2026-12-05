"""Pure controller computation over stdin/stdout; NEVER imports robot I/O.

The desktop advances a simulated plant. This process can run on Khadas to
exercise its actual numerical solver. Wall-clock RPC latency is recorded by
the client separately from the simulated local actuator latency.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,json,struct,sys,time
from pathlib import Path
import numpy as np


def exact(stream,size):
    chunks=[]
    while size:
        chunk=stream.read(size)
        if not chunk:raise EOFError
        chunks.append(chunk);size-=len(chunk)
    return b''.join(chunks)


def main():
    root=Path(__file__).resolve().parent;os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    from five_cm_crossing_core import FiveCmCrossingCore
    source=sys.stdin.buffer;dest=sys.stdout.buffer
    length=struct.unpack('<I',exact(source,4))[0]
    if length>100000:raise ValueError('Oversized controller configuration')
    init=json.loads(exact(source,length));core=FiveCmCrossingCore(np.asarray(init['row']),init['profile'])
    adaptive=bool(init['profile'].get('adaptive_static_load',False))
    names=['five_cm_crossing_core.py','model_based_crossing.py','reusable_wbc_qp.py','bear_force_reference.py','bruce_hardware_frames.py','crossing_standing_preparation.py']
    if adaptive:names.append('static_load_estimator.py')
    meta=json.dumps(dict(hostname=os.uname().nodename,motor_access=False,
        source_sha256={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names})).encode()
    dest.write(struct.pack('<I',len(meta))+meta);dest.flush()
    try:
        for _ in range(10000):
            request=np.frombuffer(exact(source,(46 if adaptive else 36)*8),dtype='<f8')
            if not np.isfinite(request).all():raise ValueError('Nonfinite controller input')
            clock=request[0];r=request[1:34];contact=request[34:36].astype(bool)
            state=dict(base_pos=r[:3],base_quat=r[3:7],base_vel=r[17:20],base_ang=r[20:23],
                dof_pos=np.r_[np.zeros(6),r[7:17]],dof_vel=np.r_[np.zeros(6),r[23:33]],contact=contact)
            if adaptive:state['motor_torque_sensor_Nm']=request[36:46]
            tick=time.perf_counter_ns();drive=core.command(state,clock);duration=(time.perf_counter_ns()-tick)*1e-6
            p=core.reference;d=core.wbc.debug
            ref=np.r_[p[0],p[1],p[2],p[3],np.asarray(p[4]).reshape(-1),np.asarray(p[5]).reshape(-1),np.asarray(p[6]).reshape(-1),[k in p[7] for k in range(2)]]
            diag=np.r_[d['phase'],d['com'],d['velocity'],d['com_target'],[k in d['stance'] for k in range(2)],d['feet'].reshape(-1),d['foot_targets'].reshape(-1)]
            reply=np.r_[drive,core.torque,ref,diag,-1. if core.motion_start is None else core.motion_start]
            if adaptive:reply=np.r_[reply,core.load.scale]
            reply=np.r_[reply,duration]
            dest.write(reply.astype('<f8').tobytes());dest.flush()
    except EOFError:pass


if __name__=='__main__':main()
