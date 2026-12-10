"""Anchor actual touchdown and recover COM inside observed contact support."""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib,json,sys
from pathlib import Path
import numpy as np
import bruce_timed_capture_cross_sim as timed
from observed_contact_terminal import ObservedContactTerminal
from native_crossing_feedback import corrected_com_velocity,acceleration_com_velocity
a=timed.a


class RecoveredCrossTasks(timed.TimedCaptureCrossTasks):
    def update(self,est,state,clock,**kwargs):
        command=super().update(est,state,clock,**kwargs)
        if getattr(self,'selected_route',None)!='cross' or self.plan is None:return command
        if self.plan_clock<self.plan.ends[3] or int(command['phase'][0])!=0:return command
        contacts=np.asarray(est['foot_contacts']).reshape(2,2).any(1)
        if contacts.all() and not getattr(self,'touchdown_anchored',False):
            measured=a.e.margin.multi.anchors_from_est(est)
            self.plan.feet2=measured-self.reference_origin;self.touchdown_anchored=True
            for side,name in enumerate(('right','left')):command[name+'_foot_position']=measured[side].copy()
            with (Path(self.config.out)/'touchdown_recovery.jsonl').open('a') as f:
                f.write(json.dumps(dict(clock=clock,measured_stance_anchors=measured.tolist(),
                    reference_changed_only=True,no_physics_state_write=True))+'\n')
        if not hasattr(self,'contact_recovery'):
            self.contact_recovery=ObservedContactTerminal(self.plan.omega,self.route_height-self.reference_origin[2],self.config.stand_forward)
        c,v,acc=self.contact_recovery.sample(clock,est,self.reference_origin)
        ref=(4,c,v,acc)
        if getattr(self.config,'tracking_law','legacy')=='acceleration':
            velocity,correction=acceleration_com_velocity(ref,est['com_position']-self.reference_origin,
                est['com_velocity'],0,est['body_rot_matrix'])
        else:velocity,correction=corrected_com_velocity(ref,est['com_position']-self.reference_origin,0,est['body_rot_matrix'])
        command['com_position']=c+self.reference_origin;command['com_velocity']=velocity;self.last_correction=correction
        if getattr(self.config,'cross_contact_press',False):
            dt=float(kwargs.get('dt',.002));offsets=getattr(self,'press_offsets',np.zeros(2)).copy()
            for i,name in enumerate(('right','left')):
                offsets[i]=min(.006,offsets[i]+.01*dt) if contacts.any() and not contacts[i] else max(0.,offsets[i]-.001*dt)
                command[name+'_foot_position']=command[name+'_foot_position'].copy()
                command[name+'_foot_position'][2]-=offsets[i]
            self.press_offsets=offsets
        return command


if __name__=='__main__':
    a.AdaptiveCrossTasks=RecoveredCrossTasks;a.FAMILY='recovered_timed_cross_grid_v1'
    out=Path(sys.argv[sys.argv.index('--out')+1])
    try:a.main()
    finally:
        path=out/'result.json'
        if path.exists():
            r=relocate_recorded_paths(json.loads(path.read_text()));r['strategy'].update(actual_touchdown_reference_anchors=True,
                observed_contact_terminal=True,external_support=False)
            for source in [Path(__file__),Path(timed.__file__),Path(timed.captured.__file__)]:
                r['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r,indent=2)+'\n')
