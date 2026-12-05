"""Latched guard in the original serial worker; inspects existing replies.

Never enables a motor. On an enabled-command fault, disable all motors using
the same serial owner, then leave via SystemExit (not a recoverable loop error).
This is an experimental supervised-trial guard, not a certified safety system.
"""
import json,time
from pathlib import Path
import numpy as np


def install(manager_class,mm,folder):
    folder=Path(folder)
    original=manager_class.bulk_read_write
    def exchange(self,*args,**kwargs):
        response=original(self,*args,**kwargs)
        if not mm.LEG_COMMAND.get()['BEAR_enable'][0]:return response
        if len(args)<2:return response
        ids=list(args[0]);fields=list(args[1]);reasons=[]
        if response is None or len(response)!=len(ids):
            return response  # Original communication/error handling remains responsible.
        for motor_id,item in zip(ids,response):
            if item is None:continue
            values=item[0]
            for name,low,high in [('present_position',.0 if motor_id in (1,6) else -3.,
                    np.pi if motor_id in (1,6) else 3.),('present_velocity',-10.,10.),
                    ('present_iq',-30.5,30.5),('input_voltage',14.5,16.8)]:
                if name not in fields:continue
                value=values[fields.index(name)]
                if not np.isfinite(value) or not low<=value<=high:
                    reasons.append(dict(motor_id=motor_id,register=name,value=value,limits=[low,high]))
        if reasons:
            mm.LEG_COMMAND.set({'BEAR_enable':np.zeros(1),'damping':np.zeros(1)},opt='only')
            (folder/'operator-stop').touch()
            # This object owns the serial port: no second connection or writer.
            self.set_torque_enable(*[(i,0) for i in ids])
            (folder/'motor-operating-guard.json').write_text(json.dumps(dict(
                monotonic_ns=time.monotonic_ns(),reasons=reasons,disable_command_sent=True),indent=2)+'\n')
            raise SystemExit('Raw motor operating guard: motors disabled')
        return response
    manager_class.bulk_read_write=exchange
