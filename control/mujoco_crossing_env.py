"""Free-base MuJoCo adapter for the same native estimator/WBC trial protocol.

This is a separate physics engine, not playback or kinematic pose assignment.
Only reset writes the free joint. During step, all applied free-joint forces
are exactly zero and ten leg torques pass through the same actuator model.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
import torch
import mujoco
from scipy.spatial.transform import Rotation


def numbers(x):return ' '.join(map(str,np.asarray(x).ravel()))


def build_model(urdf,spec,friction,out):
    import trimesh
    out=Path(out);out.mkdir(parents=True,exist_ok=True);urdf=Path(urdf)
    tree=ET.parse(urdf).getroot()
    for mesh in tree.findall('.//mesh'):mesh.set('filename',str((urdf.parent/mesh.get('filename')).resolve()))
    extension=ET.SubElement(tree,'mujoco')
    ET.SubElement(extension,'compiler',fusestatic='false',discardvisual='false',balanceinertia='true')
    fixed=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
    converted=out/'urdf_converted.xml';mujoco.mj_saveLastXML(str(converted),fixed)
    xml=ET.parse(converted).getroot();world=xml.find('worldbody');body=world.find('body')
    # MuJoCo's default 20ms soft-contact time permits several millimetres of
    # penetration under this robot. Keep compliance explicit and independently
    # sweep it; this is a physical contact assumption, not external support.
    contact_time=float(os.environ.get('BRUCE_MUJOCO_CONTACT_TIME','.005'))
    if not .002<=contact_time<=.03:raise ValueError('Invalid offline contact-compliance sensitivity setting')
    default=xml.find('default')
    if default is None:default=ET.SubElement(xml,'default')
    geom_default=default.find('geom')
    if geom_default is None:geom_default=ET.SubElement(default,'geom')
    geom_default.set('solref',f'{contact_time} 1');geom_default.set('solimp','.95 .99 .001')
    import json
    (out/'contact_assumptions.json').write_text(json.dumps(dict(time_constant_s=contact_time,
        damping_ratio=1.,impedance=[.95,.99,.001],hardware_calibrated=False,
        purpose='Declared finite contact compliance; independent sensitivity sweep, no base support'),indent=2)+'\n')
    ET.SubElement(body,'freejoint',name='floating_root')
    option=xml.find('option')
    if option is None:option=ET.SubElement(xml,'option')
    option.set('timestep','.0005');option.set('gravity','0 0 -9.81');option.set('integrator','implicitfast')
    ET.SubElement(world,'geom',name='floor',type='plane',size='2 2 .1',rgba='.55 .6 .65 1',
        friction=f'{friction} .005 .0001')
    assets=xml.find('asset')
    if assets is None:assets=ET.SubElement(xml,'asset')
    for i,part in enumerate(spec['parts']):
        properties=dict(name=f'obstacle_{i}',rgba='.85 .18 .12 1',friction=f'{friction} .005 .0001')
        if part['kind']=='box':
            ET.SubElement(world,'geom',type='box',pos=numbers(part['position']),size=numbers(np.asarray(part['size'])/2),**properties)
        else:
            path=out/f'obstacle_{i}.stl';trimesh.convex.convex_hull(np.asarray(part['vertices'])).export(path)
            ET.SubElement(assets,'mesh',name=f'obstacle_mesh_{i}',file=str(path.resolve()))
            ET.SubElement(world,'geom',type='mesh',mesh=f'obstacle_mesh_{i}',**properties)
    position=np.array([1.,-1.4,.8]);forward=np.array([.15,0,.25])-position;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(forward,right)
    Rcv=np.stack([right,down,forward],axis=1);Rgl=Rcv@np.diag([1,-1,-1])
    quat=Rotation.from_matrix(Rgl).as_quat();quat=np.r_[quat[3],quat[:3]]
    ET.SubElement(world,'camera',name='external_rgbd',pos=numbers(position),quat=numbers(quat),fovy='45')
    ET.SubElement(world,'light',pos='0 -1 3',dir='0 0 -1',diffuse='.8 .8 .8')
    contact=ET.SubElement(xml,'contact')
    for side in ('r','l'):
        # Same two overlapping hip CAD assemblies excluded at neutral pose by
        # Genesis. This is not a blanket self-collision disable.
        ET.SubElement(contact,'exclude',body1='hip_yaw_link_'+side,body2='hip_roll_link_'+side)
    path=out/'free_base_scene.xml';ET.ElementTree(xml).write(path,encoding='unicode')
    model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
    if model.nq!=17 or model.nv!=16:raise ValueError('MuJoCo import must have floating root and ten joints')
    transform=np.eye(4);transform[:3,:3]=Rcv;transform[:3,3]=position
    return model,data,transform


class Camera:
    def __init__(self,env,world_from_cv):
        self.env=env;self.renderer=mujoco.Renderer(env.model,height=480,width=640)
        self.extrinsics=np.linalg.inv(world_from_cv)
        f=480/(2*np.tan(np.radians(45/2)));self.intrinsics=np.array([[f,0,320],[0,f,240],[0,0,1.]])
        self.writer=None

    def render(self,force_render=False,depth=False,**kwargs):
        self.renderer.disable_depth_rendering();self.renderer.update_scene(self.env.data,camera='external_rgbd')
        rgb=self.renderer.render().copy();d=None
        if depth:
            self.renderer.enable_depth_rendering();d=self.renderer.render().copy();self.renderer.disable_depth_rendering()
        if self.writer is not None:self.writer.append_data(rgb)
        return rgb,d,None,None

    def start_recording(self,save_to_filename,fps=50):
        import imageio.v2 as imageio
        self.writer=imageio.get_writer(save_to_filename,fps=fps,codec='libx264',macro_block_size=None)

    def stop_recording(self):
        if self.writer is not None:self.writer.close();self.writer=None
        if getattr(self.env,'viewer',None) is not None:
            try:self.env.viewer.close()
            except Exception:pass
            self.env.viewer=None
        self.renderer.close()


class Robot:
    def __init__(self,env,joint_names):
        self.env=env;self.model=env.model;self.data=env.data
        ids=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in joint_names]
        if min(ids)<0:raise ValueError('URDF joint identity mismatch')
        self.qidx=np.array([self.model.jnt_qposadr[i] for i in ids]);self.vidx=np.array([self.model.jnt_dofadr[i] for i in ids])
        self.body_ids=list(range(1,self.model.nbody))
        self.links=[SimpleNamespace(name=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,i),idx=i) for i in self.body_ids]
        self.n_links=len(self.links)

    def tensor(self,x):return torch.as_tensor(np.asarray(x).copy(),dtype=torch.float32)
    def get_qpos(self):return self.tensor(np.r_[self.data.qpos[:7],self.data.qpos[self.qidx]][None])
    def get_dofs_position(self):return self.tensor(np.r_[np.zeros(6),self.data.qpos[self.qidx]][None])
    def get_dofs_velocity(self):return self.tensor(np.r_[self.data.qvel[:6],self.data.qvel[self.vidx]][None])
    def get_vel(self):return self.tensor(self.data.qvel[:3][None])
    def get_ang(self):
        q=self.data.qpos[3:7];R=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
        return self.tensor((R@self.data.qvel[3:6])[None])
    def get_links_pos(self,links_idx_local=None,**kwargs):
        ids=self.body_ids if links_idx_local is None else [self.body_ids[i] for i in links_idx_local]
        return self.tensor(self.data.xpos[ids][None])
    def get_links_quat(self,links_idx_local=None):
        ids=self.body_ids if links_idx_local is None else [self.body_ids[i] for i in links_idx_local]
        return self.tensor(self.data.xquat[ids][None])
    def get_links_mass(self):return self.tensor(self.model.body_mass[self.body_ids])
    def set_dofs_armature(self,value,dofs_idx_local=None):self.model.dof_armature[self.vidx]=np.asarray(value)
    def set_mass(self,mass):
        qpos=self.data.qpos.copy();qvel=self.data.qvel.copy();clock=float(self.data.time)
        ratio=float(mass)/self.model.body_mass.sum()
        self.model.body_mass[1:]*=ratio;self.model.body_inertia[1:]*=ratio;mujoco.mj_setConst(self.model,self.data)
        self.data.qpos[:]=qpos;self.data.qvel[:]=qvel;self.data.time=clock;mujoco.mj_forward(self.model,self.data)
    def get_dofs_control_force(self):return self.tensor(self.data.qfrc_applied[None])
    def get_links_net_contact_force(self):return self.tensor(self.env.contact_forces[None])


class MujocoCrossingEnv:
    def __init__(self,n_envs=1,height=.04,center=.105,thickness=.05,friction=.8,seed=0,max_steps=900,
        camera=False,obstacle_spec=None,obstacle_asset_dir=None,lateral_workspace=.24,**kwargs):
        if n_envs!=1:raise ValueError('This validation adapter supports one independent robot')
        from rl_crossing_noarm_env import NOARM_URDF
        from obstacle_shapes import shape_spec
        import bruce_expert as bx
        from crossing_verified_env import foot_corners
        self.device=torch.device('cpu');self.n=1;self.height=height;self.center=center;self.thickness=thickness;self.max_steps=max_steps
        if not .24<=lateral_workspace<=.8:raise ValueError('Invalid declared lateral workspace')
        self.lateral_workspace=float(lateral_workspace)
        spec=obstacle_spec or shape_spec('box',height,thickness,center-thickness/2)
        if obstacle_asset_dir is None:raise ValueError('MuJoCo model assets require a run directory')
        self.model,self.data,transform=build_model(NOARM_URDF,spec,friction,obstacle_asset_dir)
        names=[n for n,i in sorted(bx._ROW_SLOT.items(),key=lambda t:t[1]) if i<10]
        self.robot=Robot(self,names);self.foot_ids=[next(i for i,l in enumerate(self.robot.links) if l.name=='ankle_pitch_link_'+s) for s in ('r','l')]
        self.joint_ids=np.arange(6,16);self.corners=np.asarray(foot_corners());self.action=torch.zeros((1,10))
        self.camera=Camera(self,transform) if camera else None
        self.nominal=torch.zeros(10);self.initial=torch.tensor(np.r_[0,0,.4,1.,0,0,0,np.zeros(10)],dtype=torch.float32)
        self.lower=torch.full((10,),-3.);self.upper=torch.full((10,),3.)
        from koala_actuator import KoalaActuator
        self.actuators=KoalaActuator(1,self.device,torch.zeros((1,10)),self.lower,self.upper)
        self.obstacle_ids={mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,f'obstacle_{i}') for i in range(len(spec['parts']))}
        self.contact_forces=np.zeros((self.robot.n_links,3));self.hit=torch.zeros(1,dtype=torch.bool)
        self.detour_route_audit=None
        if os.environ.get('BRUCE_AUDIT_DETOUR_ROUTE')=='1':
            from bypass_route_audit import BypassRouteAudit
            self.detour_route_audit=BypassRouteAudit(spec)
        self.hold=torch.zeros(1,dtype=torch.long);self.elapsed=0;self.last={};self.force_command=torch.zeros((1,30))
        self.push_time=float(os.environ.get('BRUCE_PUSH_TIME_S','0'))
        self.push_duration=float(os.environ.get('BRUCE_PUSH_DURATION_S','.15'))
        self.push_fx=float(os.environ.get('BRUCE_PUSH_FX','0'))
        self.push_fy=float(os.environ.get('BRUCE_PUSH_FY','0'))
        self.viewer=None
        if os.environ.get('BRUCE_LIVE_VIEW')=='1':
            import importlib
            self.viewer=importlib.import_module('mujoco.viewer').launch_passive(self.model,self.data)

    def reset(self,ids):
        self.data.qpos[:7]=self.initial[:7].numpy();self.data.qpos[self.robot.qidx]=self.initial[7:].numpy()
        self.data.qvel[:]=0;self.data.qfrc_applied[:]=0;mujoco.mj_forward(self.model,self.data)
        self.elapsed=0;self.hold.zero_();self.hit.zero_();self.update_contacts()
        if self.viewer is not None and self.viewer.is_running():self.viewer.sync()
        return self.action

    def observe(self):return self.action

    def bounds_numpy(self):
        lower=[];upper=[]
        for k,i in enumerate(self.foot_ids):
            body=self.robot.body_ids[i];q=self.data.xquat[body]
            R=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
            p=self.corners[k]@R.T+self.data.xpos[body];lower.append(p.min(0));upper.append(p.max(0))
        return np.asarray(lower),np.asarray(upper)

    def geometry(self):
        lower,upper=self.bounds_numpy()
        return torch.tensor(lower[None],dtype=torch.float32),torch.tensor(upper[None],dtype=torch.float32),None

    def update_contacts(self):
        self.contact_forces[:]=0;links=np.zeros(self.robot.n_links,dtype=bool);hit=False
        for i in range(self.data.ncon):
            c=self.data.contact[i];g1=int(c.geom1);g2=int(c.geom2)
            b1=int(self.model.geom_bodyid[g1]);b2=int(self.model.geom_bodyid[g2])
            if (g1 in self.obstacle_ids and b2>0) or (g2 in self.obstacle_ids and b1>0):
                hit=True;links[(b2 if b2>0 else b1)-1]=True
            force=np.zeros(6);mujoco.mj_contactForce(self.model,self.data,i,force)
            for body in (b1,b2):
                if body>0:self.contact_forces[body-1,2]+=abs(force[0]*c.frame[2])
        return hit,links

    def step(self,action):
        speeds=[];torques=[];envelopes=[];current=np.zeros(10);links=np.zeros(self.robot.n_links,dtype=bool)
        for tick in range(20):
            if tick%2==0:self.external_torque_controller()
            q=self.robot.get_dofs_position()[:,6:];dq=self.robot.get_dofs_velocity()[:,6:]
            motor_q,vm,_=self.actuators.native_maps(q);motor_q[:,[0,5]]+=np.pi/2
            motor_v=(vm@dq[...,None]).squeeze(-1);reference=self.force_command
            requested=reference[:,:10]+.35*(10*(reference[:,10:20]-motor_q)+reference[:,20:30]-motor_v)
            tau=(vm.transpose(-1,-2)@requested[...,None]).squeeze(-1).clamp(-10.5,10.5)
            applied,speed,torque,envelope=self.actuators.apply(tau,dq,.001,q)
            self.data.qfrc_applied[:]=0;self.data.qfrc_applied[self.robot.vidx]=applied[0].numpy()
            if self.push_time>0 and self.push_time<=self.data.time<self.push_time+self.push_duration:
                self.data.xfrc_applied[1,0]=self.push_fx;self.data.xfrc_applied[1,1]=self.push_fy
            else:
                self.data.xfrc_applied[1,:3]=0.
            mujoco.mj_step(self.model,self.data,nstep=2)
            if self.detour_route_audit is not None:self.detour_route_audit.observe(*self.bounds_numpy())
            hit,now=self.update_contacts();self.hit|=hit;links|=now
            speeds.append(speed);torques.append(torque);envelopes.append(envelope)
            current=np.maximum(current,abs(torque[0].numpy())/.35)
        self.elapsed+=1;lo,hi,_=self.geometry();qpos=self.robot.get_qpos();quat=qpos[:,3:7]
        up=1-2*(quat[:,1]**2+quat[:,2]**2);pos=qpos[:,:3]
        q=self.robot.get_dofs_position()[:,6:];dq=self.robot.get_dofs_velocity()[:,6:]
        speed=torch.stack(speeds,1);fault=self.actuators.guard(q,dq)|(speed.abs().amax((1,2))>10)
        fell=(pos[:,2]<.23)|(up<.70)|(abs(pos[:,1])>self.lateral_workspace)|(lo[:,:,1].amin(1)<-self.lateral_workspace-.005)|(hi[:,:,1].amax(1)>self.lateral_workspace+.005)|fault
        far=self.center+self.thickness/2
        fell|=(pos[:,0]<-.28)|(pos[:,0]>far+.39)|~torch.isfinite(qpos).all(1)
        goal=(lo[:,:,0].amin(1)>far+.005)&(pos[:,0]>far+.03)
        contacts=torch.tensor(self.contact_forces[self.foot_ids,2]>3)[None]
        stable=goal&(up>.98)&(self.robot.get_vel().norm(dim=1)<.10)&(self.robot.get_ang().norm(dim=1)<.35)&contacts.all(1)&~self.hit&~fell
        self.hold=torch.where(stable,self.hold+1,torch.zeros_like(self.hold));success=self.hold>=getattr(self,'required_hold_steps',150)
        done=fell|success|(self.elapsed>=self.max_steps)
        self.last=dict(motor_velocity_substeps=speed,motor_torque_substeps=torch.stack(torques,1),
            motor_envelope_substeps=torch.stack(envelopes,1),motor_current_peak=torch.tensor(current[None],dtype=torch.float32),
            root_control_force=torch.tensor(self.data.qfrc_applied[:6][None],dtype=torch.float32),
            actuator_operating_guard_fault=fault,obstacle_contact_links=torch.tensor(links[None]),hold=self.hold.clone(),success=success)
        if self.viewer is not None and self.viewer.is_running():self.viewer.sync()
        return self.action,torch.zeros(1),done,self.last
