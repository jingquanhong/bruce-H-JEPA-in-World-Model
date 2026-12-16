"""Native-kinematics rolling-sole odometry, without Pinocchio or mesh loaders.

Fixed collision vertices are exported offline in the native ankle frame. All
runtime motion comes from native FK, encoders, body IMU and contact switches.
This matches the Pinocchio contact/inertial reference, including anchor rolling.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import json
from pathlib import Path
import numpy as np
from native_sensor_estimator import NativeSensorEstimator


class RollingSoleOdometry:
    def __init__(self,vertices,velocity_tau_s=.02):
        self.vertices=[np.asarray(v) for v in vertices]
        self.velocity_tau_s=velocity_tau_s
        self.position=None;self.velocity=np.zeros(3)
        self.calls=0;self.anchors={};self.absent=np.zeros(2,dtype=int)

    def reset_ground_frame(self,fk,rotation):
        """Reset contact anchors after actual grounded, stationary double support.

        The caller must establish contact first. Preserve the converged IMU
        attitude, and derive the floor from rotated sole geometry, not a saved
        simulator base pose or motions made while suspended.
        """
        feet=np.array([rotation@fk[8],rotation@fk[25]])
        bottoms=[(v@(rotation@fk[14+17*k]).T+feet[k])[:,2].min()
            for k,v in enumerate(self.vertices)]
        self.position=np.r_[-feet[:,:2].mean(0),-min(bottoms)+.0005]
        self.velocity=np.zeros(3);self.calls=0;self.anchors.clear();self.absent[:]=0
        return self.position.copy()

    def update(self,fk,dq,rotation,gyro_body,specific_force,contacts,dt=.002):
        if self.position is None:
            feet=np.array([fk[8],fk[25]])
            bottom=[(v@fk[14+17*k].T+feet[k])[:,2].min() for k,v in enumerate(self.vertices)]
            self.position=np.r_[-feet[:,:2].mean(0),-min(bottom)+.0005]
        previous=self.velocity.copy();points=[];velocities=[];heights=[];locals_=[];foot_rotations=[]
        for k,offset in enumerate((0,17)):
            ankle=fk[offset+8];Rfoot=fk[offset+14];world_rotation=rotation@Rfoot
            world_vertices=self.vertices[k]@world_rotation.T+rotation@ankle
            bottom=world_vertices[:,2].min()
            local=self.vertices[k][world_vertices[:,2]<bottom+.0002].mean(0)
            body_offset=Rfoot@local;body_point=ankle+body_offset
            leg_omega=fk[offset+15]@dq[k*5:(k+1)*5]
            point_velocity=rotation@(np.cross(gyro_body,body_point)+fk[offset+9]+np.cross(leg_omega,body_offset))
            points.append(rotation@body_point);locals_.append(local);foot_rotations.append(world_rotation)
            if contacts[k]:velocities.append(-point_velocity);heights.append(-bottom)
        if velocities:self.velocity=np.mean(velocities,axis=0)
        if self.calls:self.position+=.5*(previous+self.velocity)*dt
        if heights:self.position[2]=np.mean(heights)-.0006
        candidates=[]
        for k in range(2):
            if not contacts[k]:
                self.absent[k]+=1
                if self.absent[k]>3:self.anchors.pop(k,None)
                continue
            self.absent[k]=0
            if k not in self.anchors:
                anchor=self.position+points[k];anchor[2]=0.
            else:
                old_local,anchor=self.anchors[k]
                anchor=anchor+foot_rotations[k]@(locals_[k]-old_local)
            self.anchors[k]=(locals_[k].copy(),anchor.copy())
            candidates.append(anchor-points[k])
        if candidates:
            self.position=np.mean(candidates,axis=0);self.position[2]-=.0006
        acceleration=rotation@specific_force-np.array([0.,0.,9.81])
        prediction=previous+acceleration*dt
        blend=1-np.exp(-dt/self.velocity_tau_s) if np.any(contacts) else 0.
        self.velocity[:2]=(1-blend)*prediction[:2]+blend*self.velocity[:2]
        self.calls+=1
        return self.position.copy(),self.velocity.copy()


class CompiledRollingSoleOdometry(RollingSoleOdometry):
    def update(self,fk,dq,rotation,gyro_body,specific_force,contacts,dt=.002):
        from native_rolling_kernels import rolling_sole_step
        if self.position is None:
            feet=np.array([fk[8],fk[25]])
            bottom=[(v@fk[14+17*k].T+feet[k])[:,2].min() for k,v in enumerate(self.vertices)]
            self.position=np.r_[-feet[:,:2].mean(0),-min(bottom)+.0005]
        old_local=np.zeros((2,3));anchors=np.zeros((2,3));has_anchor=np.zeros(2,dtype=np.bool_)
        for k,(local,anchor) in self.anchors.items():
            old_local[k]=local;anchors[k]=anchor;has_anchor[k]=True
        ankles=np.array([fk[8],fk[25]]);ankle_velocity=np.array([fk[9],fk[26]])
        foot_rotation=np.array([fk[14],fk[31]])
        leg_omega=np.array([fk[15]@dq[:5],fk[32]@dq[5:]])
        self.position,self.velocity=rolling_sole_step(tuple(self.vertices),ankles,ankle_velocity,foot_rotation,
            leg_omega,rotation,gyro_body,specific_force,contacts,self.position,self.velocity,
            old_local,anchors,has_anchor,self.absent,self.calls,dt,self.velocity_tau_s)
        self.anchors={k:(old_local[k].copy(),anchors[k].copy()) for k in range(2) if has_anchor[k]}
        self.calls+=1
        return self.position.copy(),self.velocity.copy()


class NativeRollingSensorEstimator(NativeSensorEstimator):
    def __init__(self,*args,geometry,velocity_tau_s=.02,compiled_odometry=False,**kwargs):
        super().__init__(*args,run_translation_kf=False,**kwargs)
        odometry=CompiledRollingSoleOdometry if compiled_odometry else RollingSoleOdometry
        self.odometry=odometry(relocate_recorded_paths(json.loads(Path(geometry).read_text()))['vertices'],velocity_tau_s)

    def reset_ground_frame(self,align_heading=False):
        if self.last_timestamp is None:raise RuntimeError('No valid sensor packet received')
        contacts=self.switch_filter.value.reshape(2,2).any(axis=1)
        if not contacts.all():raise RuntimeError('Ground reset requires both feet in measured contact')
        packet=self.last_sensor_packet
        if (np.max(abs(self.last_native_velocity))>.05 or np.linalg.norm(self.gyro)>.10
                or abs(np.linalg.norm(packet['imu_acceleration'])-9.81)>.5):
            raise RuntimeError('Ground reset requires a stationary sensor sample')
        self.last_heading_reset_yaw_rad=0.
        if align_heading:
            yaw=float(np.arctan2(self.R[1,0],self.R[0,0]));c=np.cos(yaw);s=np.sin(yaw)
            # Change the world heading, preserving the measured gravity tilt.
            # No motor reference, simulated pose, or physical support is used.
            self.R=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])@self.R
            self.last_heading_reset_yaw_rad=yaw
        return self.odometry.reset_ground_frame(self.last_fk,self.R)

    def update(self,packet,moving=False):
        state=super().update(packet,moving)
        position,velocity=self.odometry.update(self.last_fk,self.last_native_velocity,self.R,self.gyro,
            np.asarray(self.last_sensor_packet['imu_acceleration']),state['contact'])
        state['base_pos']=position;state['base_vel']=velocity
        state['support_points']=np.array([self.odometry.anchors[k][1]
            if k in self.odometry.anchors else np.full(3,np.nan) for k in range(2)])
        return state
