"""Isolated native runtime helpers. Importing this module never opens devices."""
import json,os,time
from pathlib import Path
import numpy as np


def atomic(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False));os.replace(tmp,path)


def paths():
    return Path(os.environ['BRUCE_CROSSING_BUNDLE']),Path(os.environ['BRUCE_CROSSING_SESSION'])


def observed_leg(folder,create=False):
    from Library.SHARED_MEMORY.Manager import SHMEMSEG
    segment=SHMEMSEG(robot_name='BRUCE_CROSSING',seg_name=folder.name+'_LEG',init=create)
    for key,size in (('time_stamp',1),('joint_positions',10),('joint_velocities',10)):
        segment.add_block(key,np.zeros(size))
    segment.connect_segment()
    if create:segment.set(dict(time_stamp=np.zeros(1),joint_positions=np.zeros(10),joint_velocities=np.zeros(10)))
    return segment


def check_fresh(leg,sense,maximum=.02):
    now=time.time()
    for data in (leg,sense):
        age=now-float(data['time_stamp'][0])
        if not -.02<=age<=maximum:raise RuntimeError('Stale sensor input: %.6f seconds'%age)
        if not all(np.isfinite(value).all() for value in data.values()):raise RuntimeError('Nonfinite sensor input')


def heartbeat(folder):
    if time.time()-(folder/'heartbeat').stat().st_mtime>1.:raise RuntimeError('Local supervisor heartbeat stopped')


class ObservedLegView:
    def __init__(self,original,observed):self.original=original;self.observed=observed
    def get(self):
        original=self.original.get();observed=self.observed.get()
        if not -.02<=time.time()-observed['time_stamp'][0]<=.02:raise RuntimeError('Observed leg state stopped updating')
        original.update(observed);return original


def prepare_fixed_sparse_pattern(native):
    from scipy import sparse
    import types
    def matrix(values):
        values=np.asarray(values);rows,cols=values.shape
        return sparse.csc_matrix((values.T.ravel(),np.tile(np.arange(rows),cols),np.arange(cols+1)*rows),shape=values.shape)
    class SparseView:
        csc_matrix=staticmethod(matrix)
        def __getattr__(self,key):return getattr(sparse,key)
    native.sparse=SparseView()
