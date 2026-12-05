"""Portable frozen 5 cm crossing law; no simulator or hardware I/O.

Feed conditioned IMU/encoder/contact state, in the same coordinates as the
qualified simulation. Output is an unbounded native motor request; a separate
supervisor/driver must enforce the physical operating limits.
"""
import inspect
import numpy as np
from model_based_crossing import WalkingWBC,CrossingPlan,CaptureLanding
from crossing_standing_preparation import StandingPreparation
from bear_force_reference import BearForceReference
from bruce_hardware_frames import native_jacobian,NATIVE_DH_TO_BEAR


class FiveCmCrossingCore:
    def __init__(self,row,profile):
        self.profile=profile
        if any(profile.get(k,False) for k in ('measured_transfer','split_forward_transfer','whole_body_ik','standing_only')):
            raise ValueError('Core supports the selected preview/WBC/force candidate only')
        if not profile.get('prepare_motion_stance') or not profile.get('firmware_force'):
            raise ValueError('Require native force mode and original-pose preparation')
        params=inspect.signature(WalkingWBC).parameters
        self.wbc=WalkingWBC(row,**{k:v for k,v in profile.items() if k in params and k not in ('row','native_frames')},native_frames=True)
        self.wbc.persistent_qp=profile['persistent_qp']
        self.wbc.com_integral_gain=profile.get('com_integral_gain',0.)
        if profile.get('vertical_com_integral',False):self.wbc.com_integral_axes=np.array([0.,0.,1.])
        transform=NATIVE_DH_TO_BEAR@native_jacobian(row[6:16])
        self.wbc.rotor_diagonal=np.asarray(profile.get('controller_rotor_diagonal',
            .00182*np.square(transform).sum(axis=0)),dtype=float)
        self.preparation=StandingPreparation(self.wbc.com0,self.wbc.feet0,
            profile.get('prepare_com_x',0.),profile['motion_com_height'],
            profile['stand_prepare_seconds'],profile['prepare_transition_seconds'],
            position_tolerance=profile.get('prepare_position_tolerance',.012))
        names=('height','swing','transfer','middle','landing_margin','clearance',
            'settle_forward_bias','swing_profile','x_delay','cop_outward_bias','second_swing')
        self.plan=CrossingPlan(self.preparation.target,self.wbc.feet0,
            far=profile['center']+profile['thickness']/2,**{k:profile[k] for k in names})
        self.capture=CaptureLanding(self.plan,profile['capture_gain'],profile['second_capture_gain'],
            profile['early_capture'],profile['first_capture_bias'],profile['capture_adapt_start'],
            profile['stand_recenter_seconds'])
        self.capture.max_correction=profile.get('capture_max_correction',.045)
        self.capture.minimum_first_y=profile.get('capture_minimum_first_y',.055)
        self.capture.adaptive_foot_width=profile.get('adaptive_foot_width',False)
        self.force=BearForceReference(profile.get('contact_landing_ik',False))
        self.load=None
        if profile.get('adaptive_static_load',False):
            from pathlib import Path
            from static_load_estimator import StaticLoadEstimator
            vertices=np.load(Path(__file__).with_name('sole_vertices.npz'))
            self.load=StaticLoadEstimator(self.wbc,[vertices['right'],vertices['left']])
        self.motion_start=None;self.previous=None;self.slope=np.zeros(10)
        self.reference=None;self.torque=None

    def command(self,state,elapsed,hold=False):
        clock=float(elapsed)
        motion=0. if self.motion_start is None else max(0.,clock-self.motion_start)
        if hold:
            reference=(0,self.wbc.com0.copy(),np.zeros(3),np.zeros(3),self.wbc.feet0.copy(),np.zeros((2,3)),np.zeros((2,3)),[0,1])
        elif self.motion_start is None:
            reference=self.preparation.sample(clock,getattr(self.wbc,'debug',None),state['contact'],
                float(1-2*np.square(state['base_quat'][1:3]).sum()))
            self.motion_start=self.preparation.motion_start
        else:
            reference=self.plan.sample(motion+self.profile['command_predict_ms']*.001)
        if not hold and self.motion_start is not None and clock>=self.motion_start:
            reference=self.capture.sample(motion+self.profile['command_predict_ms']*.001,reference,getattr(self.wbc,'debug',None))
        if self.load is not None:self.load.update(state,self.wbc,standing=reference[0]==0)
        torque=self.wbc.command(state,reference)
        if self.profile['torque_lead_ms']:
            if self.previous is not None:self.slope=.5*self.slope+.5*(torque-self.previous)/.005
            self.previous=torque.copy()
            torque=torque+np.clip(self.profile['torque_lead_ms']*.001*self.slope,-2.,2.)
        self.reference=reference;self.torque=torque.copy()
        return self.force.command(state,reference,torque,measured=self.wbc.debug)

    @property
    def phase(self):
        return 0 if self.reference is None else int(self.reference[0])
