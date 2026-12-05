"""Read-only audit of archived basic hardware measurements, never robot I/O.

Host exchange latency is not actuator response time. Decimated IMU differences
are effective band-limited variability, not calibrated 500Hz white noise.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]


def percentiles(x):
    x=np.asarray(x);return dict(zip(('min','median','p95','p99','max'),np.percentile(x,[0,50,95,99,100]).tolist())) if len(x) else None


def one(folder):
    result=folder/'result.json';source=json.loads(result.read_text());records=source.get('records',[])
    rows=[]
    for r in records:
        if not all(k in r for k in ('imu_acceleration','imu_ang_rate','joint_velocities','monotonic','contacts')):continue
        a=np.asarray(r['imu_acceleration']);w=np.asarray(r['imu_ang_rate']);v=np.asarray(r['joint_velocities']);contacts=np.asarray(r['contacts'])
        if (a.shape!=(3,) or w.shape!=(3,) or v.shape!=(10,) or contacts.shape!=(4,)):continue
        grounded=contacts.reshape(2,2).any(1).all()
        quiet=grounded and np.max(abs(v))<.05 and np.linalg.norm(w)<.05 and abs(np.linalg.norm(a)-9.81)<.3
        rows.append((r['monotonic'],a,w,quiet))
    report=dict(folder=str(folder),source_sha256=hashlib.sha256(result.read_bytes()).hexdigest(),state_records=len(records),usable_sensor_records=len(rows),
        quiet_sensor_records=int(sum(r[3] for r in rows)),physical_obstacle_success_claim=False)
    differences=[];intervals=[]
    for a,b in zip(rows,rows[1:]):
        dt=b[0]-a[0]
        if a[3] and b[3] and 0<dt<.1:
            differences.append(np.r_[b[1]-a[1],b[2]-a[2]]/np.sqrt(2));intervals.append(dt)
    report['quiet_adjacent_pairs']=len(differences)
    if differences:
        d=np.asarray(differences);report['effective_first_difference_rms']=dict(acceleration_m_s2=np.sqrt(np.mean(d[:,:3]**2,0)).tolist(),gyro_rad_s=np.sqrt(np.mean(d[:,3:]**2,0)).tolist())
        report['state_record_dt_s']=percentiles(intervals)
    schema=folder/'motor-exchanges-schema.json';binary=folder/'motor-exchanges.bin'
    if schema.exists() and binary.exists():
        spec=json.loads(schema.read_text());dtype=np.dtype([tuple([entry[0],entry[1]]+([tuple(entry[2])] if len(entry)>2 else [])) for entry in spec['dtype']])
        if dtype.itemsize!=spec['record_bytes']:raise ValueError('Archived motor telemetry schema mismatch')
        n=binary.stat().st_size//dtype.itemsize;data=np.memmap(binary,dtype=dtype,mode='r',shape=(n,))
        valid=data['valid'].astype(bool);roundtrip=(data['read_end_monotonic_ns']-data['read_begin_monotonic_ns'])*1e-9
        report['motor_telemetry']=dict(records=n,trailing_bytes=binary.stat().st_size%dtype.itemsize,
            all_ten_valid_records=int(valid.all(1).sum()),invalid_motor_samples=int((~valid).sum()),
            host_exchange_duration_s=percentiles(roundtrip[roundtrip>=0]),
            request_period_s=percentiles(np.diff(data['read_begin_monotonic_ns'])*1e-9),
            valid_voltage_V=percentiles(data['input_voltage_V'][valid]),
            valid_abs_current_A=percentiles(abs(data['iq_A'][valid])),
            binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            individual_device_sampling_times_known=False,actuator_time_constant_identified=False)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'output/bruce_hjepa_thesis_20261204/hardware_calibration.json');a=p.parse_args()
    folders=sorted((ROOT/'output/bruce_repair_20261129/hardware').glob('*/result.json'))
    reports=[one(f.parent) for f in folders]
    identification_path=ROOT/'output/bruce_response_identification_20261129/current_loop/current_response_identification.json'
    identification=json.loads(identification_path.read_text()) if identification_path.exists() else None
    current_loop=None
    if identification is not None:
        current_loop=dict(source=str(identification_path),source_sha256=hashlib.sha256(identification_path.read_bytes()).hexdigest(),
            selected_by_standing_only=identification['selected_by_standing_only'],
            held_out_transfer_error_ratio_10ms_to_selected=identification['held_out_error_ratio_10ms_to_selected'],
            factory_torque_constant_Nm_A=.35,independent_mechanical_torque_measurement=False,
            limitations=identification['limitations'],
            simulation_usage='Main protocol keeps assumed2ms current response and2ms command delay; fitted host-current relation is2ms lag/0.25ms time constant. No single-support calibration claimed.')
    report=dict(source='Existing archived basic robot telemetry; no new SSH or motor control',sessions=reports,
        archived_current_loop_identification=current_loop,
        sensor_stationarity_criteria=dict(max_joint_speed_rad_s=.05,max_gyro_norm_rad_s=.05,max_acceleration_norm_error_m_s2=.3,both_feet_contact=True),
        uses_for_simulation='Recorded native joint pose/coordinate mapping, voltage range and measured communication envelope; explicit uncertainty retained',
        unresolved=['Actual armless robot mass/inertia not weighed','Foot switch thresholds and contact compliance not identified',
                    'Current-loop host timing fit exists; mechanical response under single support remains unidentified','External calibrated simulation RGBD is not a real Orbbec extrinsic calibration',
                    'Effective decimated IMU variability cannot validate synthetic 500Hz white-noise assumptions'],
        hardware_deployment_qualified=False)
    a.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print('Audited archived sessions',len(reports))


if __name__=='__main__':main()
