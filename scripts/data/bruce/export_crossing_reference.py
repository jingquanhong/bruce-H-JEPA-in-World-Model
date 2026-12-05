#!/usr/bin/env python3
"""Export a verified physical rollout in both URDF and original native coordinates.

This is a reference/analysis trajectory. It does not implement a hardware driver
or authorize open-loop motor playback.
"""
import argparse,json
from pathlib import Path
import numpy as np
import h5py
from bruce_hardware_frames import motor_state,urdf_to_native


def export(run,out):
    result=json.loads((run/'result.json').read_text());cfg=json.loads((run/'config.json').read_text())
    if not result['strict_success']:raise ValueError('Reference must be a strict physical crossing success')
    out.mkdir(parents=True,exist_ok=False);blocks=[]
    for p in sorted((run/'traces').glob('*.h5')):
        with h5py.File(p) as h:blocks.append({k:h[k][:,0] for k in h})
    data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    state=data['controller_state_substeps'].reshape(-1,33);q=state[:,7:17];dq=state[:,23:33]
    pos,vel=zip(*(motor_state(a,b) for a,b in zip(q,dq)));pos=np.array(pos);vel=np.array(vel)
    centered=pos.copy();centered[:,[0,5]]-=np.pi/2
    diag=data['controller_diagnostics_substeps'].reshape(-1,24);n=len(state)
    values=dict(time_s=np.arange(n)*.005,urdf_q_rad=q,urdf_dq_rad_s=dq,native_DH_q_rad=np.array([urdf_to_native(x) for x in q]),
        bear_absolute_q_rad=pos,bear_centered_q_rad=centered,bear_dq_rad_s=vel,
        bear_applied_torque_Nm=data['motor_torque_substeps'].reshape(-1,10),
        delayed_urdf_torque_request_Nm=data['action'].reshape(-1,10),
        base_pos_m=state[:,:3],base_quat_wxyz=state[:,3:7],base_vel_world_m_s=state[:,17:20],gyro_world_rad_s=state[:,20:23],
        contacts=data['sensor_proprio_substeps'].reshape(-1,32)[:,-2:],phase=diag[:,0],com_actual_m=diag[:,1:4],
        com_target_m=diag[:,7:10],feet_actual_m=diag[:,12:18].reshape(-1,2,3),feet_target_m=diag[:,18:24].reshape(-1,2,3),
        observed_feedback=data['controller_observed_state_substeps'].reshape(-1,33))
    np.savez_compressed(out/'trajectory_200hz.npz',**values)
    labels=['time_s']+[f'bear_{k}_{j}' for k in ['absolute_q_rad','dq_rad_s','applied_torque_Nm'] for j in range(10)]+['phase','contact_right','contact_left']
    csv=np.c_[values['time_s'],pos,vel,values['bear_applied_torque_Nm'],values['phase'],values['contacts']]
    np.savetxt(out/'motor_reference_200hz.csv',csv,delimiter=',',header=','.join(labels),comments='')
    report=dict(source_run=str(run.resolve()),samples=n,duration_s=n*.005,strict_success=True,hardware_qualified=False,
        controller='LIP COM/COP preview + floating-base inverse-dynamics WBC + bounded DCM landing correction + encoder/torque lead + gated post-landing COM recenter',
        motor_order='Right leg 5, left leg 5; original native BEAR order from actual_khadas_run_bear.py',
        important='Closed-loop successful simulation reference; not a complete hardware executable or an open-loop playback recommendation',
        peak_bear_speed_rad_s=float(abs(vel).max()),peak_bear_torque_Nm=float(abs(values['bear_applied_torque_Nm']).max()),
        peak_bear_current_A=float(abs(values['bear_applied_torque_Nm']).max()/.35),
        peak_root_control_force=float(abs(data['root_control_force']).max()),config=cfg,result=result)
    (out/'trajectory.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['config','result']},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();export(a.run,a.out)
