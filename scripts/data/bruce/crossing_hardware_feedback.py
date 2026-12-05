"""Read-only native-state adapter. No motor commands, noise or synthetic lag."""
import numpy as np
from scipy.spatial.transform import Rotation
from bruce_hardware_frames import native_to_urdf, native_jacobian, NATIVE_DH_TO_BEAR
from crossing_contact_estimator import ContactEstimator
from hardware_condition_profile import predict_state


class HardwareFeedback:
    def __init__(self, controller, vertices, initial_rotation):
        wbc = controller.wbc
        # Use the exact estimator implementation with pre-extracted collision
        # vertices, avoiding a mesh loader dependency on the embedded board.
        observer = object.__new__(ContactEstimator)
        observer.model = wbc.model.copy()
        observer.data = observer.model.createData()
        observer.q = wbc.q0.copy()
        observer.position = observer.q[:3].copy()
        observer.velocity = np.zeros(3)
        observer.frames = [observer.model.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
        observer.mapping = wbc.mapping
        observer.vertices = [np.asarray(x) for x in vertices]
        observer.unsupported_steps = 0
        observer.calls = 0
        self.observer = observer
        self.previous_velocity = None
        yaw = Rotation.from_matrix(initial_rotation).as_euler('xyz')[2]
        self.world_alignment = Rotation.from_euler('z', -yaw).as_matrix()

    def update(self, leg, estimate, sense, dt=.005):
        q = native_to_urdf(leg['joint_positions'])
        motor_v = NATIVE_DH_TO_BEAR @ leg['joint_velocities']
        alpha = 1-.9**(1000*dt)
        correction = np.zeros(10) if self.previous_velocity is None else (
            (1-alpha)/alpha*(motor_v-self.previous_velocity))
        self.previous_velocity = motor_v.copy()
        dq = np.linalg.solve(NATIVE_DH_TO_BEAR @ native_jacobian(q),
                             motor_v + np.clip(correction, -1., 1.))
        R = self.world_alignment @ estimate['body_rot_matrix']
        quat = Rotation.from_matrix(R).as_quat()
        state = dict(base_pos=np.zeros(3), base_vel=np.zeros(3),
            base_quat=np.r_[quat[3], quat[:3]],
            base_ang=R @ estimate['body_ang_rate'],
            dof_pos=np.r_[np.zeros(6), q], dof_vel=np.r_[np.zeros(6), dq],
            contact=np.array([np.any(sense['foot_contacts'][:2]),
                              np.any(sense['foot_contacts'][2:])]))
        state = self.observer.update(state, dt)
        return predict_state(state, .005)
