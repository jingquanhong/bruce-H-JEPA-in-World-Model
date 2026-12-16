"""IMU and rolling-sole contact odometry through the strict sensor boundary.

Uses the saved native IMU orientation equations and measured encoder velocities.
The no-slip foot Jacobian and interval-mean accelerometer fuse body velocity.
The model supplies floor alignment, never a measured simulator base pose.
"""
import numpy as np
import pinocchio as pin
from native_sensor_estimator import NativeSensorEstimator
from crossing_inertial_estimator import InertialContactEstimator


class NativeContactSensorEstimator(NativeSensorEstimator):
    def __init__(self,*args,velocity_tau_s=.02,**kwargs):
        super().__init__(*args,run_translation_kf=False,**kwargs)
        self.contact_observer=None
        self.velocity_tau_s=velocity_tau_s

    def update(self,packet,moving=False):
        # Reuse boundary validation, debounce, native orientation and velocity
        # compensation; do not compute the unused translation KF.
        state=super().update(packet,moving)
        if self.contact_observer is None:
            from rl_crossing_noarm_env import NOARM_URDF
            import bruce_expert as bx
            row=np.zeros(22);row[6:16]=state['dof_pos'][6:16]
            q0=bx.row_to_pin(row);model=bx._PIN['model'];data=model.createData()
            preliminary=InertialContactEstimator(model,q0,NOARM_URDF)
            pin.forwardKinematics(model,data,q0);pin.updateFramePlacements(model,data)
            feet=[];bottom=[]
            for k,frame in enumerate(preliminary.frames):
                pose=data.oMf[frame];feet.append(pose.translation.copy())
                bottom.append((preliminary.vertices[k]@pose.rotation.T+pose.translation)[:,2].min())
            q0[:2]=-np.mean(feet,axis=0)[:2];q0[2]=-min(bottom)+.0005
            self.contact_observer=InertialContactEstimator(model,q0,NOARM_URDF,velocity_tau_s=self.velocity_tau_s)
        # Do not pass even the unused KF world translation across this boundary.
        sensors={k:state[k] for k in ('base_quat','base_ang','base_acc','dof_pos','dof_vel','contact','foot_switches')}
        sensors['imu_specific_force_body']=np.asarray(self.last_sensor_packet['imu_acceleration'])
        result=self.contact_observer.update(sensors,dt=.002)
        result['support_points']=np.array([self.contact_observer.anchors[k][1]
            if k in self.contact_observer.anchors else np.full(3,np.nan) for k in range(2)])
        return result
