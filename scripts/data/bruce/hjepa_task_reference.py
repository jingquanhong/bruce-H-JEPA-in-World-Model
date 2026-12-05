"""Convert selected H-JEPA task blocks to references for native WBC.

Pure array conversion: it does not write shared memory or control motors.
Phase timing must still be owned by the contact/balance state machine.
The old logs contain positions but not desired foot velocities, so derivatives
here are backward differences, not claimed bit-exact native command replay.
"""
import numpy as np


def task_block_to_references(block, previous_sample, base_reference, dt=.002):
    block=np.asarray(block,dtype=float)
    previous=np.asarray(previous_sample,dtype=float)
    if block.shape==(130,):block=block.reshape(10,13)
    if block.shape!=(10,13) or previous.shape!=(13,) or not np.isfinite(np.r_[block.ravel(),previous]).all():
        raise ValueError('Need one finite 10x13 task block and its preceding task sample')
    if abs(dt-.002)>1e-12 or not np.isin(block[:,0],[0.,1.,2.]).all():
        raise ValueError('Unexpected task frequency or native support phase')
    velocity=np.diff(np.vstack([previous,block])[:,7:13],axis=0)/dt
    phases=np.r_[previous[0],block[:,0]]
    active=np.stack([(phases[1:]==2)&(phases[:-1]==2),
                     (phases[1:]==1)&(phases[:-1]==1)],-1)
    if np.any((np.abs(velocity)>2.)&np.repeat(active,3,axis=1)):
        raise ValueError('Discontinuous or excessive task foot velocity')
    references=[]
    previous_phase=int(previous[0])
    for row,v in zip(block,velocity):
        phase=int(row[0])
        command={key:np.asarray(value).copy() for key,value in base_reference.items()}
        command.update(phase=np.array([phase],dtype=float),mode=np.ones(1),
            com_position=row[1:4].copy(),com_velocity=row[4:7].copy())
        for side,stance,position,speed in [('right',phase!=2,row[7:10],v[:3]),
                                          ('left',phase!=1,row[10:13],v[3:])]:
            command[side+'_foot_position']=position.copy()
            command[side+'_foot_velocity']=np.zeros(3) if stance or phase!=previous_phase else speed.copy()
            command[side+'_foot_rot_matrix']=np.eye(3)
            command[side+'_foot_ang_rate']=np.zeros(3)
        references.append(command)
        previous_phase=phase
    return references
