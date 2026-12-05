"""Export saved simulation motor requests; no robot access or execution."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from bruce_hardware_frames import NATIVE_DH_TO_BEAR as D,NATIVE_BEAR_TO_DH as B,MOTOR_TO_DH_OFFSET as O

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 a.out.mkdir(parents=True,exist_ok=True)
 with np.load(a.source) as z:
  drive=z['requested_drive'];reference=z['reference'];initial=z['initial_row'];state=z['state']
 if drive.ndim!=2 or drive.shape[1]!=30 or not np.isfinite(drive).all():raise ValueError('Require finite30-column motor requests')
 n=len(drive);clock=np.arange(n)*.005
 # Raw BEAR coordinates include the original hip zero offsets. They must
 # not be mistaken for URDF or legacy DH joint angles.
 q_native=drive[:,10:20]@B.T+O;dq_native=drive[:,20:]@B.T;tau_native=drive[:,:10]@D
 matrix=np.c_[clock,reference[:,0],drive[:,10:20],drive[:,20:],drive[:,:10],drive[:,:10]/.35]
 names=['simulation_time_s','planned_phase']+[f'BEAR_{j}_raw_goal_position_rad' for j in range(1,11)]+[f'BEAR_{j}_goal_velocity_rad_s' for j in range(1,11)]+[f'BEAR_{j}_feedforward_torque_request_Nm' for j in range(1,11)]+[f'BEAR_{j}_feedforward_goal_iq_request_A' for j in range(1,11)]
 np.savetxt(a.out/'simulation_motor_requests.csv',matrix,delimiter=',',header=','.join(names),comments='',fmt='%.12g')
 np.savez_compressed(a.out/'simulation_motor_requests.npz',time_s=clock,phase=reference[:,0],raw_bear_position_rad=drive[:,10:20],bear_velocity_rad_s=drive[:,20:],bear_feedforward_torque_request_Nm=drive[:,:10],native_goal_position_rad=q_native,native_goal_velocity_rad_s=dq_native,native_goal_torque_Nm=tau_native,initial_simulation_row=initial,saved_simulation_feedback=state)
 # Exact coordinate/virtual-work roundtrips, across every saved request.
 assert np.max(abs((q_native-O)@D.T-drive[:,10:20]))<1e-12
 assert np.max(abs(tau_native@B-drive[:,:10]))<1e-12
 metadata=dict(scope='Saved successful simulation controller REQUESTS; not a hardware-qualified executable motion',source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),samples=n,period_s=.005,nominal_duration_s=n*.005,hardware_actuated=False,hardware_success_verified=False,phase_counts={str(int(k)):int(v) for k,v in zip(*np.unique(reference[:,0],return_counts=True))},position_units='raw motor radians, retaining hip zero offsets; not URDF joint angles',torque_units='feedforward requested Nm before actuator current/speed/energy clipping; not measured or guaranteed applied torque',iq_conversion='SDK IQ2TORQUE=.35Nm/A; local servo contributions not included in feedforward goal_iq',feedback_required=True,coordinate_roundtrip_pass=True)
 (a.out/'provenance.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(metadata,ensure_ascii=False))
if __name__=='__main__':main()
