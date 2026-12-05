"""Benchmark a CPU crossing with native-coordinate feedback; no hardware I/O."""
import argparse,gc,json,os,sys,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--read-live-feedback',action='store_true',help='Time real shared-memory reads, but control recorded inputs only; never write actuator commands')
    a=p.parse_args();root=a.bundle.resolve();sys.path.insert(0,str(root))
    os.environ['BRUCE_URDF']=str(root/'assets/urdf/bruce_no_arms.urdf')
    from crossing_cpu_controller import CrossingCPUController
    from bruce_hardware_frames import urdf_to_native,native_to_urdf,native_jacobian
    profile=json.loads((root/'profile.json').read_text());s=np.load(root/'recorded_inputs.npz')
    ctl=CrossingCPUController(s['initial_row'],profile);times=[];gc.disable()
    mm=None
    if a.read_live_feedback:
        sys.path.append('/home/khadas/BRUCE/BRUCE-OP')
        import Startups.memory_manager as mm
        if mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:raise RuntimeError('Benchmark requires all motor enable commands off')
    for i,row in enumerate(s['state']):
        native=urdf_to_native(row[7:17]);native_v=native_jacobian(row[7:17])@row[23:33]
        start=time.perf_counter()
        if mm is not None:
            mm.ESTIMATOR_STATE.get();mm.LEG_STATE.get();mm.SENSE_STATE.get()
            if mm.LEG_COMMAND.get()['BEAR_enable'][0]!=0:raise RuntimeError('Unexpected enable during benchmark')
        q=native_to_urdf(native);v=np.linalg.solve(native_jacobian(q),native_v)
        state=dict(base_pos=row[:3],base_quat=row[3:7],base_vel=row[17:20],base_ang=row[20:23],
            dof_pos=np.r_[row[:3],np.zeros(3),q],dof_vel=np.r_[np.zeros(6),v],contact=s['contacts'][i])
        result=ctl.step(state,16.2,dt=.005)
        times.append(time.perf_counter()-start)
        if not np.isfinite(result['native_DH_joint_torque_Nm']).all():raise RuntimeError('Nonfinite torque')
    report=dict(hardware_io=False,hostname=os.uname().nodename,samples=len(times),
        includes='native encoder conversion + state assembly + WBC + nonlinear motor limits'+(' + live shared-memory reads (timing only)' if mm is not None else ''),
        feedback_used_for_controller='recorded simulation inputs; no live torque commands',
        concurrent_stack_verified_externally=False,
        excludes='actuator command write and motor closed-loop behavior',
        target_cycle_ms=5.,median_ms=float(np.percentile(times,50)*1000),p95_ms=float(np.percentile(times,95)*1000),
        p99_ms=float(np.percentile(times,99)*1000),maximum_ms=float(max(times)*1000),
        missed_5ms=sum(t>.005 for t in times),missed_10ms=sum(t>.010 for t in times),hardware_qualified=False)
    a.out.write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
