"""Read BEAR configuration and passive telemetry; never enable or write goals.

The SDK setters and configuration/status writers are replaced with exceptions.
Only already-disabled motors are eligible for the short passive sample stream.
No native motor worker, initialization, control loop or gain update is started.
"""
import argparse,json,os,sys,time,subprocess
from pathlib import Path
import numpy as np


def main(a):
    sys.path.insert(0,str(a.repo))
    from Settings.BRUCE_macros import BEAR_port,BEAR_baudrate
    from Library.ACTUATORS.BEAR_controller import TimedBEAR
    process=subprocess.run(['fuser',BEAR_port],capture_output=True,text=True)
    if process.returncode==0:raise RuntimeError('Motor port is already in use; read-only sampler will not open it')
    def forbidden(*args,**kwargs):raise RuntimeError('Actuator register writes are forbidden in this read-only sampler')
    for name in dir(TimedBEAR):
        if name.startswith(('set_','write_cfg','write_status')) or name in ('reboot','factory_reset','save_config'):
            setattr(TimedBEAR,name,forbidden)
    ids=list(range(1,11))
    device=TimedBEAR(port=BEAR_port,baudrate=BEAR_baudrate,timeout=.005,bulk_timeout=.010)
    original_bulk=device.bulk_comm
    def read_only_bulk(m_ids,read_registers,write_registers,write_data,error_mode=0):
        if len(write_registers) or len(write_data):forbidden()
        return original_bulk(m_ids,read_registers,[],[],error_mode)
    device.bulk_comm=read_only_bulk
    values={};rows=[]
    try:
        for name in ('torque_enable','mode','p_gain_force','i_gain_force','d_gain_force',
                     'limit_iq_max','limit_position_min','limit_position_max'):
            method=getattr(device,'get_'+name,None)
            values[name]=method(*ids) if method else None
        enable=values['torque_enable']
        all_disabled=all(row is not None and row[0] is not None and float(row[0])==0. for row in enable)
        fields=['present_position','present_velocity','present_iq','input_voltage']
        if all_disabled:
            start=time.monotonic();deadline=start
            while time.monotonic()-start<a.seconds:
                begin=time.monotonic();response=device.bulk_read(ids,fields);end=time.monotonic()
                rows.append(dict(begin_monotonic_s=begin,end_monotonic_s=end,response=response))
                deadline+=.002;remaining=deadline-time.monotonic()
                if remaining>0:time.sleep(remaining)
        after=device.get_torque_enable(*ids)
    finally:
        device.ser.close()
    result=dict(scope='Read-only current BEAR register snapshot and passive telemetry; no movement, no gain writes, no initialization',
        hardware_actuated=False,register_writes=False,control_workers_started=False,
        port=BEAR_port,baudrate=BEAR_baudrate,motor_ids=ids,configuration=values,
        all_disabled_before_sampling=all_disabled,torque_enable_after=after,read_registers=fields,samples=rows,
        limitation='No operator-confirmed rigid support state. Passive position/velocity variation is not independently identified encoder noise. Request/response duration is not one-way control latency.')
    if rows:
        durations=np.array([row['end_monotonic_s']-row['begin_monotonic_s'] for row in rows])*1000
        result['bulk_round_trip_ms']=dict(zip(('median','p95','p99','max'),np.percentile(durations,[50,95,99,100]).tolist()))
        result['complete_samples']=sum(all(item is not None and item[0] is not None for item in row['response']) for row in rows)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('READ_ONLY_BEAR_RESULT='+json.dumps({key:result[key] for key in ('hardware_actuated','register_writes','all_disabled_before_sampling','bulk_round_trip_ms','complete_samples') if key in result}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seconds',type=float,default=1.)
    args=p.parse_args()
    if not 0.<args.seconds<=2.:raise ValueError('Passive sample duration is bounded at two seconds')
    main(args)
