"""Desktop simulation client for the motor-free controller computation server."""
import json,struct,subprocess,time
import numpy as np


def exact(stream,size):
    chunks=[]
    while size:
        data=stream.read(size)
        if not data:raise RuntimeError('Controller computation server disconnected; simulated trial stopped')
        chunks.append(data);size-=len(data)
    return b''.join(chunks)


class ControllerRPC:
    def __init__(self,command,row,profile,stderr):
        if not isinstance(command,list) or not all(isinstance(x,str) for x in command):raise ValueError('RPC command must be an argv list')
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr)
        self.adaptive=bool(profile.get('adaptive_static_load',False))
        payload=json.dumps(dict(row=np.asarray(row).tolist(),profile=profile)).encode()
        self.process.stdin.write(struct.pack('<I',len(payload))+payload);self.process.stdin.flush()
        self.metadata=json.loads(exact(self.process.stdout,struct.unpack('<I',exact(self.process.stdout,4))[0]))
        if self.metadata['motor_access'] is not False:raise RuntimeError('Computation-only server required')
        self.timings=[]

    def command(self,state,clock):
        packet=np.r_[clock,state['base_pos'],state['base_quat'],state['dof_pos'][6:16],
            state['base_vel'],state['base_ang'],state['dof_vel'][6:16],state['contact']].astype('<f8')
        if self.adaptive:packet=np.r_[packet,state['motor_torque_sensor_Nm']].astype('<f8')
        start=time.perf_counter_ns();self.process.stdin.write(packet.tobytes());self.process.stdin.flush()
        reply=np.frombuffer(exact(self.process.stdout,(97 if self.adaptive else 96)*8),dtype='<f8').copy()
        elapsed=(time.perf_counter_ns()-start)*1e-6
        if not np.isfinite(reply).all():raise RuntimeError('Nonfinite remote controller result')
        self.timings.append([clock,reply[-1],elapsed])
        self.latest_load_scale=float(reply[95]) if self.adaptive else 1.
        ref=reply[40:70]
        reference=(int(ref[0]),ref[1:4],ref[4:7],ref[7:10],ref[10:16].reshape(2,3),ref[16:22].reshape(2,3),ref[22:28].reshape(2,3),np.flatnonzero(ref[28:30]).tolist())
        d=reply[70:94]
        debug=dict(phase=int(d[0]),com=d[1:4],velocity=d[4:7],com_target=d[7:10],
            stance=np.flatnonzero(d[10:12]).tolist(),feet=d[12:18].reshape(2,3),foot_targets=d[18:24].reshape(2,3))
        return reply[:30],reply[30:40],reference,debug,None if reply[94]<0 else float(reply[94])

    def close(self):
        self.process.stdin.close()
        try:self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=5)
