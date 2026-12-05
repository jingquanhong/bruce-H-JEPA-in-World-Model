"""Latest-value, coherent private process exchange; never robot shared memory."""
import multiprocessing
import time
import numpy as np


class PrivateEstimateExchange:
    def __init__(self,template):
        context=multiprocessing.get_context('fork')
        self.keys=tuple(template)
        self.shapes=[np.asarray(template[k]).shape for k in self.keys]
        sizes=[int(np.asarray(template[k]).size) for k in self.keys]
        self.ends=np.cumsum([0]+sizes)
        self.count=int(self.ends[-1])
        self.memory=context.RawArray('d',2+self.count+20)
        self.memory[0]=-1
        self.lock=context.Lock();self.finished=context.Value('b',False)
        self.last=-1

    def put_nowait(self,item):
        sequence,_,estimate,leg_data,arrival=item
        if tuple(estimate)!=self.keys or any(np.asarray(estimate[k]).shape!=shape for k,shape in zip(self.keys,self.shapes)):
            raise ValueError('Private estimate schema changed')
        values=np.concatenate([np.asarray(estimate[k]).ravel() for k in self.keys]+[
            np.asarray(leg_data['joint_positions']),np.asarray(leg_data['joint_velocities'])])
        if not np.isfinite(values).all():raise ValueError('Nonfinite private estimate')
        with self.lock:
            destination=np.frombuffer(self.memory)
            destination[2:]=values;destination[0]=sequence;destination[1]=arrival

    def get(self):
        while True:
            with self.lock:
                source=np.frombuffer(self.memory)
                sequence=int(source[0])
                if sequence>self.last:values=source.copy()
                else:values=None
            if values is not None:
                self.last=sequence
                estimate={key:values[2+int(start):2+int(end)].reshape(shape).copy()
                    for key,shape,start,end in zip(self.keys,self.shapes,self.ends[:-1],self.ends[1:])}
                offset=2+self.count
                legs=dict(joint_positions=values[offset:offset+10].copy(),joint_velocities=values[offset+10:].copy())
                return sequence,None,estimate,legs,float(values[1])
            if self.finished.value:return None
            time.sleep(.0001)

    def put(self,item,timeout=None):
        if item is not None:raise ValueError('Use put_nowait for estimates')
        self.finished.value=True
