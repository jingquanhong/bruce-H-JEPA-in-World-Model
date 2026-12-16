"""Contact-switch masks for native WBC point forces and stance tasks.

An absent toe/heel cannot supply reaction force or a rigid contact task. Phase
selection still disables the swinging foot. No support wrench is applied here.
"""
import inspect
import numpy as np


def stance_contacts(contacts,right_stance,left_stance):
    contacts=np.asarray(contacts,dtype=float)
    if contacts.shape!=(4,) or not np.isin(contacts,[0.,1.]).all():raise ValueError('Need four observable contact bits')
    return contacts.astype(bool)&np.repeat([bool(right_stance),bool(left_stance)],2)


def mask_contact_force_bounds(lower,upper,active):
    lower=np.array(lower,copy=True);upper=np.array(upper,copy=True)
    if lower.shape!=(26,) or upper.shape!=(26,):raise ValueError('Unexpected native contact constraint layout')
    for point in np.flatnonzero(~np.asarray(active,dtype=bool)):
        row=10+5*point;lower[row]=0.;upper[row]=0.
    return lower,upper


def wrap_native_contact_tasks(cost_update,constraint_update,contact_provider,stance_pitch_weight=0.,restore_unloaded=False):
    if not np.isfinite(stance_pitch_weight) or not 0<=stance_pitch_weight<=2.:raise ValueError('Invalid stance pitch weight')
    parameters=list(inspect.signature(cost_update).parameters)
    names=['Jac3','dJac3dq','w3','Jac6','dJac6dq','w6']
    if stance_pitch_weight:names+=['Jac5','dJac5dq','w5','Rr','Rrd','wrd','Jac8','dJac8dq','w8','Rl','Rld','wld']
    if restore_unloaded:names+=['w4','Kp4','Kd4','w7','Kp7','Kd7','w5','Kp5','Kd5','w8','Kp8','Kd8']
    index={k:parameters.index(k) for k in names}
    active=[None]
    def cost(*args):
        values=list(args)
        active[0]=stance_contacts(contact_provider(),values[index['w3']]>=1.,values[index['w6']]>=1.)
        for leg,(jac,derivative) in enumerate((('Jac3','dJac3dq'),('Jac6','dJac6dq'))):
            mask=np.repeat(active[0][leg*2:leg*2+2],3)
            if not mask.all():
                values[index[jac]]=np.asarray(values[index[jac]])*mask[:,None]
                values[index[derivative]]=np.asarray(values[index[derivative]])*mask
        if restore_unloaded and values[index['w3']]>=1. and values[index['w6']]>=1.:
            # A requested double-support phase is not proof both soles carry
            # load. Retain the missing foot's grounded position task while its
            # reaction force remains zero. COM/phase gains stay unchanged.
            for leg,number in ((0,4),(1,7)):
                if not active[0][2*leg:2*leg+2].any():
                    values[index[f'w{number}']]=100.
                    values[index[f'Kp{number}']]=np.diag([500.,500.,100.])
                    values[index[f'Kd{number}']]=np.diag([10.,10.,10.])
                    values[index[f'w{number+1}']]=1.
                    values[index[f'Kp{number+1}']]=np.diag([0.,100.,300.])
                    values[index[f'Kd{number+1}']]=np.diag([0.,10.,30.])
        if stance_pitch_weight:
            for leg,(contact_weight,jac,derivative,weight,rotation,target,rate) in enumerate((
                    ('w3','Jac5','dJac5dq','w5','Rr','Rrd','wrd'),('w6','Jac8','dJac8dq','w8','Rl','Rld','wld'))):
                if values[index[contact_weight]]<1. or not active[0][2*leg:2*leg+2].any():continue
                # Close a raised toe/heel by controlling pitch about the
                # existing contact. Preserve the measured yaw target while
                # retaining yaw-rate damping; deleting that Jacobian leaves
                # the point-contact foot's yaw mode poorly constrained.
                R=np.asarray(values[index[rotation]]);yaw=np.arctan2(R[1,0],R[0,0]);c,s=np.cos(yaw),np.sin(yaw)
                values[index[target]]=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                values[index[rate]]=np.zeros(3);values[index[weight]]=stance_pitch_weight
        return cost_update(*values)
    def constraints(*args):
        if active[0] is None:raise RuntimeError('Contact task must snapshot state before constraints')
        A,l,u=constraint_update(*args)
        l,u=mask_contact_force_bounds(l,u,active[0])
        return A,l,u
    return cost,constraints
