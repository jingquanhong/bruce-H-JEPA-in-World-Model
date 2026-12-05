"""Audit all saved native sensor simulations, including tuning failures."""
import argparse,csv,json
from pathlib import Path
import numpy as np


def analyze(root):
    rows=[]
    for path in sorted(root.rglob('result.json')):
        data=json.loads(path.read_text())
        if 'feedback' not in data or 'metrics' not in data:continue
        row=dict(run=str(path.parent.relative_to(root)),success=bool(data['success']),
            outcome=data['outcome'],seconds=data['time_s'],
            state_source=data['feedback']['state_source'],gate_source=data['feedback']['gate_source'],
            sensor_only=not data['feedback']['receives_base_truth'] and not data['feedback']['receives_contact_force'],
            max_motor_speed_rad_s=data['metrics']['max_motor_speed_rad_s'],
            max_tilt_deg=data['max_tilt_deg'],hardware_actuated=data['hardware_actuated'])
        trace=np.load(path.parent/'trace.npz');physics=trace['physics']
        if len(physics):
            minimum_rear=float(np.min(physics[-1,7:9]))
            far=data['obstacle']['near_face_x_m']+data['obstacle']['depth_x_m']
            row['last_heel_clearance_m']=minimum_rear-far
            truth=trace['truth_robot_state']
            row['physical_audit']=dict(no_external_support=bool(abs(physics[:,3]).max()<1e-7),
                no_obstacle_hit=not bool(physics[:,5].any()),
                both_complete_feet_over_bar=minimum_rear>far+.005,
                base_over_bar=bool(truth[-1,1]>far+.03),
                motor_speed_in_envelope=bool(physics[:,1].max()<=10),
                no_actuator_guard=not bool(physics[:,4].any()),
                continuous_three_second_hold=bool(len(physics)>=150 and np.array_equal(physics[-150:,6],np.arange(1,151))))
            if row['success'] and not all(row['physical_audit'].values()):
                raise ValueError('Inconsistent success label: '+row['run'])
            row['last_one_second_true_speed_max_m_s']=float(np.linalg.norm(truth[-500:,8:11],axis=1).max())
            row['last_one_second_true_angular_speed_max_rad_s']=float(np.linalg.norm(truth[-500:,11:14],axis=1).max())
        if row['hardware_actuated']:raise ValueError('Simulation audit unexpectedly contains hardware actuation')
        rows.append(row)
    report=dict(scope='Local free-base armless BRUCE simulation; 50cm Y x 5cm X x 4cm Z obstacle',
        hardware_actuated=False,runs=len(rows),successes=sum(row['success'] for row in rows),
        sensor_only_runs=sum(row['sensor_only'] for row in rows),
        sensor_only_successes=sum(row['sensor_only'] and row['success'] for row in rows),
        interpretation='Tuning/diagnostic history, mixed controller configurations and stress cases; counts are NOT an estimated real-world success rate',cases=rows)
    (root/'all_runs_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    fields=['run','success','outcome','seconds','state_source','gate_source','sensor_only',
        'max_motor_speed_rad_s','max_tilt_deg','last_heel_clearance_m']
    with (root/'全部尝试.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    print(json.dumps({key:report[key] for key in ('runs','successes','sensor_only_runs','sensor_only_successes')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    analyze(p.parse_args().root)
