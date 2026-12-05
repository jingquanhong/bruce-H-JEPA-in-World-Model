"""Bounded COM crouch when a terminal stance foot remains unloaded.

Only task references change. No reaction force is invented for the absent
contact, and no base pose, motor envelope, or tilt guard is changed.
"""
import numpy as np
from diagonal_detour_tasks import DiagonalDetourTasks
from native_crossing_tasks import NativeCrossingTasks


class ContactRecoveryMixin:
    def update(self,est,state,clock,**kwargs):
        command=super().update(est,state,clock,**kwargs)
        crouch=bool(getattr(self.config,'terminal_contact_crouch',False))
        press=float(getattr(self.config,'terminal_unloaded_press_m',0.))
        if not 0.<=press<=.006:raise ValueError('Unloaded-foot press outside bounded6mm envelope')
        if not crouch and press==0.:return command
        if self.plan is None or self.plan_clock<self.plan.ends[3] or int(command['phase'][0])!=0:return command
        dt=float(kwargs.get('dt',.002));contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
        if press:
            offsets=getattr(self,'terminal_press_offsets',np.zeros(2)).copy()
            for side,name in enumerate(('right','left')):
                if contacts.any() and not contacts[side]:
                    offsets[side]=min(press,offsets[side]+.01*dt)
                    command[name+'_foot_position']=command[name+'_foot_position'].copy()
                    command[name+'_foot_position'][2]-=offsets[side]
                else:offsets[side]=max(0.,offsets[side]-.001*dt)
            self.terminal_press_offsets=offsets
        if not crouch:return command
        self.recovery_unloaded_time=getattr(self,'recovery_unloaded_time',0.)+dt if contacts.any() and not contacts.all() else 0.
        previous=float(getattr(self,'recovery_crouch',0.))
        if self.recovery_unloaded_time>.02:target=.025
        elif contacts.all():target=0.
        else:target=previous
        # Down60mm/s, up10mm/s. A light contact must be loaded before
        # attempting to stand taller; switching does not step the reference.
        step=float(np.clip(target-previous,-.01*dt,.06*dt))
        self.recovery_crouch=previous+step
        command['com_position']=command['com_position'].copy();command['com_velocity']=command['com_velocity'].copy()
        command['com_position'][2]-=self.recovery_crouch;command['com_velocity'][2]-=step/dt
        self.strategy_events.append(dict(kind='terminal_contact_crouch',clock=clock,offset=self.recovery_crouch,
            contact_bits=contacts.tolist())) if not hasattr(self,'recovery_event_started') else None
        self.recovery_event_started=True
        return command


class RecoveryDiagonal(ContactRecoveryMixin,DiagonalDetourTasks):pass
class RecoveryNative(ContactRecoveryMixin,NativeCrossingTasks):pass
