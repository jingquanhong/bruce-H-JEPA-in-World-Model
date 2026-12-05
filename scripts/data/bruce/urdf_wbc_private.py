"""URDF inverse-dynamics alternative for offline native gait experiments.

Uses measured encoder/IMU/odometry state only. The native DCM planner is left
intact; each task becomes ten joint torques constrained by floating-base
dynamics, contact friction and motor limits. No base wrench is applied.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from native_wbc_private import NativeWBCPrivate


class URDFWBCPrivate(NativeWBCPrivate):
    def __init__(self,*args,profile=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.profile={} if profile is None else dict(profile)

    def command(self,state,plan,estimated=None):
        from model_based_crossing import WalkingWBC
        from bruce_hardware_frames import motor_state,motor_torque
        est=self.set_state(state) if estimated is None else estimated
        if not hasattr(self,'urdf'):
            row=np.zeros(22);row[:3]=state['base_pos']
            quat=state['base_quat'];row[3:6]=Rotation.from_quat(np.r_[quat[1:],quat[0]]).as_euler('xyz')
            row[6:16]=state['dof_pos'][6:16]
            self.urdf=WalkingWBC(row,com_weight=self.profile.get('com_weight',120.),swing_weight=100.,stance_weight=1000.,
                contact_aware=True,mesh_contacts=True,stance_kp=500.,
                stance_orientation_weight=10.,hip_yaw_weight=1.,predictive_speed_limit=8.,
                native_frames=True,controller_mass_scale=1.06,hard_contact=self.profile.get('hard_contact',False),
                com_damping_scale=self.profile.get('com_damping_scale',1.))
            self.urdf.persistent_qp=True
        self.urdf.body_roll_gain_scale=self.profile.get('single_roll_scale',.3) if plan['phase'][0] else self.profile.get('double_roll_scale',1.)
        self.urdf.track_stance_roll=bool(plan['phase'][0]) and self.profile.get('track_single_roll',True)
        w=self.urdf;q=w.q0.copy();q[:3]=state['base_pos'];quat=state['base_quat'];q[3:7]=np.r_[quat[1:],quat[0]]
        R=Rotation.from_quat(q[3:7]).as_matrix();velocity=np.zeros(w.model.nv)
        velocity[:3]=R.T@state['base_vel'];velocity[3:6]=R.T@state['base_ang']
        for iq,iv,slot in w.mapping:q[iq]=state['dof_pos'][6+slot];velocity[iv]=state['dof_vel'][6+slot]
        com=w.pin.centerOfMass(w.model,w.data,q,velocity).copy();com_velocity=w.data.vcom[0].copy()
        if not hasattr(self,'height_definition_offset'):self.height_definition_offset=float(com[2]-est['com_position'][2])
        # Foot/COM X,Y goals share a physical world frame. Preserve only the
        # initial height-definition offset between the two inertia models.
        target=plan['com_position'].copy();target[2]+=self.height_definition_offset
        target_velocity=plan['com_velocity'].copy()
        phase=int(plan['phase'][0]);active=1 if phase==1 else 0 if phase==2 else None
        stance=[k for k in range(2) if k!=active]
        feet=np.array([plan[k+'_foot_position'] for k in ('right','left')]);foot_velocity=np.array([plan[k+'_foot_velocity'] for k in ('right','left')])
        # In a requested double stance, an unloaded foot still needs a motor
        # task to finish touchdown. WalkingWBC phase4 already implements this
        # with actual contact checks and no fictitious airborne support force.
        hold_phase=4 if self.profile.get('contact_aware_hold',False) else 0
        reference=(1 if phase==1 else 3 if phase==2 else hold_phase,target,target_velocity,np.zeros(3),
            feet,foot_velocity,np.zeros((2,3)),stance)
        torque=w.command(state,reference);qmotor,vmotor=motor_state(state['dof_pos'][6:16],state['dof_vel'][6:16])
        drive=np.r_[motor_torque(state['dof_pos'][6:16],torque),qmotor,vmotor]
        self.steps+=1
        result=dict(qp_status='solved',contact_forces=w.debug['contact_forces'].ravel(),
            contact_semantics='URDF lower-sole support points, not native toe/heel force labels')
        return drive,est,result
