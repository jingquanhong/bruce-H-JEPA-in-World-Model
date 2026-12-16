"""Proprioceptive rolling-contact odometry prototype; simulation qualification.

After initial frame alignment, update() never reads base position or velocity
from its input. IMU attitude/rate, encoders and binary foot contacts determine
the estimate. No simulator access and no hardware I/O.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pinocchio as pin
import trimesh


class ContactEstimator:
    def __init__(self,model,q_initial,urdf):
        self.model=model.copy();self.data=self.model.createData()
        self.q=q_initial.copy();self.position=self.q[:3].copy();self.velocity=np.zeros(3)
        self.frames=[self.model.getFrameId('ankle_pitch_link_'+s) for s in ('r','l')]
        import bruce_expert as bx
        self.mapping=[(self.model.joints[i].idx_q,self.model.joints[i].idx_v,bx._ROW_SLOT[self.model.names[i]])
            for i in range(2,self.model.njoints) if self.model.names[i] in bx._ROW_SLOT]
        path=Path(urdf);xml=ET.parse(path).getroot();self.vertices=[]
        for side in ('r','l'):
            points=[]
            for collision in xml.find(f"link[@name='ankle_pitch_link_{side}']").findall('collision'):
                mesh=collision.find('geometry/mesh')
                vertices=np.asarray(trimesh.load(path.parent/mesh.get('filename')).vertices)
                vertices=vertices*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                origin=collision.find('origin')
                if origin is not None:
                    vertices=vertices@pin.rpy.rpyToMatrix(np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).T
                    vertices+=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                points.append(vertices)
            self.vertices.append(np.unique(np.concatenate(points),axis=0))
        self.unsupported_steps=0;self.calls=0

    def update(self,sensors,dt=.005):
        m,d=self.model,self.data;q=self.q.copy();q[:3]=0
        q[3:7]=np.r_[sensors['base_quat'][1:],sensors['base_quat'][0]]
        R=pin.Quaternion(q[3:7]).matrix();v=np.zeros(m.nv)
        v[3:6]=R.T@sensors['base_ang']
        for iq,iv,slot in self.mapping:
            q[iq]=sensors['dof_pos'][6+slot];v[iv]=sensors['dof_vel'][6+slot]
        pin.computeJointJacobians(m,d,q);pin.updateFramePlacements(m,d)
        velocities=[];heights=[]
        for k,f in enumerate(self.frames):
            if not sensors['contact'][k]:continue
            pose=d.oMf[f];world=self.vertices[k]@pose.rotation.T+pose.translation
            bottom=world[:,2].min()
            local=self.vertices[k][world[:,2]<bottom+.0002].mean(0)
            offset=pose.rotation@local
            J=pin.getFrameJacobian(m,d,f,pin.LOCAL_WORLD_ALIGNED)
            Jpoint=J[:3]-pin.skew(offset)@J[3:]
            velocities.append(-Jpoint@v);heights.append(-bottom)
        previous=self.velocity.copy()
        if velocities:
            self.velocity=np.mean(velocities,axis=0);self.unsupported_steps=0
        else:self.unsupported_steps+=1
        if self.calls:self.position+=.5*(previous+self.velocity)*dt
        if heights:self.position[2]=np.mean(heights)-.0006
        self.calls+=1
        result={k:np.array(val,copy=True) for k,val in sensors.items()}
        result['base_pos']=self.position.copy();result['base_vel']=self.velocity.copy()
        return result
