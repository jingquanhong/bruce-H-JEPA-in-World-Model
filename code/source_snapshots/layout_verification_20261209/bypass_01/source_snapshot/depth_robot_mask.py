"""URDF self-body exclusion using causal estimated pose, no renderer IDs."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


class RobotSelfMask:
    def __init__(self,urdf,joint_names,padding=.004):
        import trimesh
        path=Path(urdf);root=ET.parse(path).getroot();self.padding=padding
        self.joints=[];children=set();self.bounds={}
        for joint in root.findall('joint'):
            parent=joint.find('parent').get('link');child=joint.find('child').get('link');children.add(child)
            origin=joint.find('origin')
            xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            axis=joint.find('axis');axis=np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1.,0,0])
            index=joint_names.index(joint.get('name')) if joint.get('name') in joint_names else None
            self.joints.append((parent,child,xyz,Rotation.from_euler('xyz',rpy).as_matrix(),axis,index))
        links=[x.get('name') for x in root.findall('link')];self.root=next(x for x in links if x not in children)
        for link in root.findall('link'):
            vertices=[]
            for collision in link.findall('collision'):
                mesh=collision.find('geometry/mesh')
                if mesh is None:continue
                filename=mesh.get('filename');v=np.asarray(trimesh.load(path.parent/filename).vertices)
                v=v*np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                origin=collision.find('origin')
                if origin is not None:
                    v=v@Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix().T
                    v+=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                vertices.append(v)
            if vertices:
                v=np.concatenate(vertices);self.bounds[link.get('name')]=(v.min(0),v.max(0))

    def mask(self,points,observed_proprio):
        p=np.asarray(observed_proprio,dtype=float);points=np.asarray(points)
        if p.shape!=(35,):raise ValueError('Self mask needs estimated q/pose, not scene geometry')
        q=p[20:24];q=q/np.linalg.norm(q)
        transforms={self.root:(Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix(),p[32:35])}
        remaining=list(self.joints)
        while remaining:
            changed=False
            for joint in remaining[:]:
                parent,child,xyz,fixed,axis,index=joint
                if parent not in transforms:continue
                R,t=transforms[parent];child_t=t+R@xyz;child_R=R@fixed
                if index is not None:child_R=child_R@Rotation.from_rotvec(axis*p[index]).as_matrix()
                transforms[child]=(child_R,child_t);remaining.remove(joint);changed=True
            if not changed:raise ValueError('Disconnected URDF tree')
        mask=np.zeros(len(points),dtype=bool)
        for name,(lo,hi) in self.bounds.items():
            R,t=transforms[name];local=(points-t)@R
            mask|=((local>=lo-self.padding)&(local<=hi+self.padding)).all(1)
        return mask
