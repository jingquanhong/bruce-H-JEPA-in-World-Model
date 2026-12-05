"""Audit saved motor requests and recorded trial; no hardware imports or I/O."""
import argparse,ast,json,hashlib
from pathlib import Path
import numpy as np
from bruce_hardware_frames import NATIVE_BEAR_TO_DH as B,NATIVE_DH_TO_BEAR as D,MOTOR_TO_DH_OFFSET as O

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('bundle','trial','native_source','out'):p.add_argument('--'+name.replace('_','-'),type=Path,required=True)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 source=a.bundle/'recorded_feedback.npz';z=np.load(source);drive=z['requested_drive'];phase=z['reference'][:,0];dt=.005
 # Execute only the three arithmetic conversion functions extracted from
 # the archived native source. No driver, shared-memory or serial import.
 tree=ast.parse((a.native_source/'Startups/run_bear.py').read_text())
 selected=[]
 for n in tree.body:
  if isinstance(n,ast.FunctionDef) and n.name in ('joint_to_motor_position','joint_to_motor_velocity','joint_to_motor_iq'):
   n.decorator_list=[];selected.append(n)
 scope=dict(PI_2=np.pi/2,TORQUE2IQ=1/.35,np=np)
 exec(compile(ast.Module(body=selected,type_ignores=[]),'<native-math-only>','exec'),scope)
 q=drive[:,10:20]@B.T+O;v=drive[:,20:]@B.T;tau=drive[:,:10]@D
 sdk_p=np.array([scope['joint_to_motor_position'](*r) for r in q])[:,:,0]
 sdk_v=np.array([scope['joint_to_motor_velocity'](*r) for r in v])[:,:,0]
 sdk_i=np.array([scope['joint_to_motor_iq'](*r) for r in tau])[:,:,0]
 numerical=np.diff(drive[:,10:20],axis=0)/dt;increment=np.diff(drive[:,10:20],axis=0)
 peak_index=np.unravel_index(np.argmax(abs(numerical)),numerical.shape)
 rows=[json.loads(line) for line in (a.trial/'forward-telemetry.jsonl').read_text().splitlines()]
 clock=np.array([r['monotonic'] for r in rows]);elapsed=np.array([r['elapsed_s'] for r in rows]);contacts=np.array([r['contact'] for r in rows]);period=np.diff(clock)*1000
 native_q=np.array([r['q_native'] for r in rows]);req=np.array([r['requested_force_command'] for r in rows]);native_goal=req[:,10:20]@B.T+O
 stance=elapsed>.3
 with __import__('h5py').File(a.trial/'recording/raw.h5') as f:
  rgb=f['camera/read_end_monotonic_ns'];raw=f['state/samples'];rgb_end=int(rgb[-1])*1e-9;raw_end=int(raw[-1]['read_end_monotonic_ns'])*1e-9
 report=dict(scope='Offline checks only; no serial, shared memory, SSH, motor enable or motion',hardware_tests_performed=0,
  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),simulation_samples=len(drive),nominal_sample_period_s=dt,
  coordinate_sdk_equivalence=dict(max_position_error_rad=float(abs(sdk_p-drive[:,10:20]).max()),max_velocity_error_rad_s=float(abs(sdk_v-drive[:,20:]).max()),max_feedforward_iq_error_A=float(abs(sdk_i-drive[:,:10]/.35).max())),
  requested_position_continuity=dict(ready_for_direct_position_playback=False,max_increment_rad_per_motor=abs(increment).max(0).tolist(),max_finite_difference_rad_s_per_motor=abs(numerical).max(0).tolist(),velocity_field_peak_rad_s_per_motor=abs(drive[:,20:]).max(0).tolist(),peak_location=dict(time_s=peak_index[0]*dt,motor_id=int(peak_index[1]+1),phase_before=int(phase[peak_index[0]]),phase_after=int(phase[peak_index[0]+1])),explanation='Finite-difference of requested reference, not measured motor speed. Clipped velocity field is not a proof that position path is smooth.'),
  recorded_active_trial=dict(samples=len(rows),duration_s=float(elapsed[-1]-elapsed[0]),phases=sorted(set(r['phase'] for r in rows)),motion_start=rows[-1]['motion_start'],both_contact_fraction=float(contacts.all(1).mean()),contact_changes=int(np.any(np.diff(contacts.astype(int),axis=0),axis=1).sum()),host_interval_ms=dict(zip(('p50','p95','p99','max'),np.percentile(period,[50,95,99,100]).tolist())),effective_update_hz=float((len(rows)-1)/(clock[-1]-clock[0])),recorded_cpu_ms=dict(zip(('p50','p95','p99','max'),np.percentile([r['cpu_ms'] for r in rows],[50,95,99,100]).tolist()))),
  stance_goal_semantics=dict(max_native_position_goal_minus_measured_rad_after_blend=float(abs(native_goal[stance]-native_q[stance]).max()),interpretation='In double stance the force-reference position goals follow measured angles. This preparation was force/COM control, not tracking a predefined joint-angle path.'),
  capture_coverage=dict(active_start_monotonic_s=float(clock[0]),active_end_monotonic_s=float(clock[-1]),rgb_end_monotonic_s=rgb_end,raw_end_monotonic_s=raw_end,active_rgb_coverage=bool(rgb_end>=clock[-1]),hjepa_complete_episode=False),
  release_ready=False,remaining_hardware_unknowns=['Actual zero alignment and gravity-loaded tracking','Actual payload mass/inertia with battery/camera, arms removed','Contact chatter cause: physical unloading vs switch noise vs control-induced load shift','Real motor servo dynamics and total-current response under load','Balance-preserving trajectory tracking and terminal hold','Verified local stop/recovery after active-controller failure'])
 assert max(report['coordinate_sdk_equivalence'].values())<1e-10
 (a.out/'offline_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(3,1,figsize=(11,8),sharex=True)
 axes[0].plot(elapsed,native_q[:,3],label='right knee measured');axes[0].plot(elapsed,native_q[:,8],label='left knee measured');axes[0].set_ylabel('Native joint angle [rad]');axes[0].legend(loc='upper right');axes[0].grid(alpha=.25)
 axes[1].step(elapsed,contacts[:,0].astype(int),label='right foot contact');axes[1].step(elapsed,contacts[:,1].astype(int)+1.2,label='left foot contact (+1.2)');axes[1].set_ylabel('Contact switch');axes[1].legend(loc='upper right');axes[1].grid(alpha=.25)
 axes[2].plot(elapsed,[r['tilt_deg'] for r in rows],label='estimated tilt');axes[2].plot(elapsed,[r['phase'] for r in rows],label='planned phase (always 0)');axes[2].set_ylabel('Tilt [deg] / phase');axes[2].set_xlabel('Time after actual handover [s]');axes[2].legend();axes[2].grid(alpha=.25)
 fig.suptitle('Recorded 7-second preparation failure: no swing or forward crossing');fig.tight_layout();fig.savefig(a.out/'recorded_preparation_review.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True)
 time=np.arange(len(drive))*dt;axes[0].plot(time,drive[:,10],label='motor 1 requested raw angle');axes[0].set_ylabel('Requested angle [rad]');axes[0].legend();axes[0].grid(alpha=.25)
 axes[1].plot(time[1:],numerical[:,0],label='difference of requested angles / 5ms');axes[1].plot(time,drive[:,20],label='provided velocity field');axes[1].axhline(9,color='red',ls='--',alpha=.5,label='9 rad/s software candidate envelope');axes[1].axhline(-9,color='red',ls='--',alpha=.5);axes[1].set_ylabel('Reference rate [rad/s]');axes[1].set_xlabel('Nominal simulation time [s]');axes[1].legend();axes[1].grid(alpha=.25)
 fig.suptitle('Saved simulation request table is not a smooth position-playback trajectory');fig.tight_layout();fig.savefig(a.out/'simulation_reference_continuity.png',dpi=160);plt.close(fig)
 print(json.dumps({k:report[k] for k in ('coordinate_sdk_equivalence','recorded_active_trial','stance_goal_semantics','capture_coverage','release_ready')},ensure_ascii=False))
if __name__=='__main__':main()
