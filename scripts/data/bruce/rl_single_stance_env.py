"""Parallel Genesis environment for single-foot balance (one-leg stance).

Task: lift the LEFT foot a few cm off the ground and hold it there while the
RIGHT foot supports the whole body: upright torso, base height kept, no fall.
Physics/controller identical to StepUpEnv (real URDF, BEAR torque limits,
WBC feedforward + PD residual). Observation schema matches the 72-d actor.
"""
import xml.etree.ElementTree as ET
import numpy as np
import torch
import genesis as gs
import bruce_env as be
import bruce_expert as bx
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
from standing_wbc import WholeBodyController
from rl_crossing_env import inverse_rotate


class SingleStanceEnv:
    dt = .02
    # swing foot = left (index 1); support = right (index 0)
    SWING = 1
    SUPPORT = 0

    def __init__(self, n_envs=256, seed=0, swing_z=.04, hold_seconds=2.0,
                 friction=.9, body_height=.4, camera=False):
        try:
            gs.init(backend=gs.gpu, seed=seed, logging_level='warning')
        except Exception:
            pass
        self.n = n_envs
        self.device = gs.device
        self.swing_z = float(swing_z)          # target lift height of swing foot (m)
        self.hold_steps = int(hold_seconds/self.dt)
        self.scene = gs.Scene(show_viewer=False, show_FPS=False,
                              sim_options=gs.options.SimOptions(dt=.005, substeps=10),
                              rigid_options=gs.options.RigidOptions(dt=.0005))
        self.floor = self.scene.add_entity(morph=gs.morphs.Plane(),
                                           material=gs.materials.Rigid(friction=friction))
        self.robot = self.scene.add_entity(
            morph=gs.morphs.URDF(file=str(be.DEFAULT_URDF), default_armature=0.),
            material=gs.materials.Rigid(friction=friction))
        self.camera = self.scene.add_camera(
            res=(640, 480), pos=(1.15, -1.5, 0.85), lookat=(0.0, 0.0, 0.26),
            fov=42, GUI=False) if camera else None
        self.scene.build(n_envs=n_envs)
        self.robot.set_dofs_armature(np.full(10, .00182), dofs_idx_local=np.arange(6, 16))
        self.robot.set_dofs_kp(np.zeros(22)); self.robot.set_dofs_kv(np.zeros(22))
        limits = np.r_[np.zeros(6), np.full(10, 10.5), np.ones(6)]
        self.robot.set_dofs_force_range(-limits, limits)
        self.foot_ids = [next(i for i, l in enumerate(self.robot.links) if l.name == name)
                         for name in be.ANKLE_LINKS]
        self.joint_ids = np.arange(6, 22)
        self.row = bx._pose({'r': (0, .025), 'l': (0, .025)}, 0.0, body_height)
        self.nominal = torch.tensor(self.row[6:], device=self.device, dtype=torch.float32)
        self.initial = torch.tensor(np.r_[self.row[:3], [1., 0, 0, 0], self.row[6:]],
                                    device=self.device, dtype=torch.float32)
        names = [name for name, slot in sorted(bx._ROW_SLOT.items(), key=lambda it: it[1])]
        xml = ET.parse(be.DEFAULT_URDF).getroot()
        byname = {j.get('name'): j for j in xml.findall('joint')}
        self.lower = torch.tensor([float(byname[n].find('limit').get('lower')) for n in names],
                                  device=self.device)
        self.upper = torch.tensor([float(byname[n].find('limit').get('upper')) for n in names],
                                  device=self.device)
        self.scales = torch.tensor([.15, .65, .35, .8, .55]*2, device=self.device)
        self.kp = torch.tensor([50.]*10 + [15.]*6, device=self.device)
        self.kd = torch.tensor([1.5]*10 + [.6]*6, device=self.device)
        self.motor_r = torch.tensor(BEAR_TO_JOINT_RIGHT, device=self.device, dtype=torch.float32)
        self.motor_l = torch.tensor(BEAR_TO_JOINT_LEFT, device=self.device, dtype=torch.float32)
        state = dict(base_pos=self.row[:3], base_quat=np.array([1., 0, 0, 0]),
                     base_vel=np.zeros(3), base_ang=np.zeros(3),
                     dof_pos=np.r_[self.row[:6], self.row[6:]], dof_vel=np.zeros(22))
        c = WholeBodyController(self.row); c.command(state, self.row)
        self.ff = torch.tensor(c.full_command, device=self.device, dtype=torch.float32)
        self.action = torch.zeros((n_envs, 10), device=self.device)
        self.elapsed = torch.zeros(n_envs, device=self.device, dtype=torch.int32)
        self.hold = torch.zeros(n_envs, device=self.device, dtype=torch.int32)
        self.total_episodes = 0
        self.total_success = 0
        self.base_h = float(self.row[2])
        self.sole = bx.SOLE
        self.reset(torch.arange(n_envs, device=self.device)); self.observe()
        self.obs_dim = self.obs.shape[1]

    def reset(self, ids):
        if not len(ids): return
        q = self.initial.expand(len(ids), -1).clone()
        q[:, 7:17] += .008*torch.randn((len(ids), 10), device=self.device)
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        self.action[ids] = 0.; self.elapsed[ids] = 0; self.hold[ids] = 0

    def observe(self):
        q = self.robot.get_dofs_position()[:, 6:]
        dq = self.robot.get_dofs_velocity()[:, 6:]
        qpos = self.robot.get_qpos(); pos = qpos[:, :3]; quat = qpos[:, 3:7]
        vel = self.robot.get_links_vel(links_idx_local=[0], relative=False)[:, 0]
        ang = self.robot.get_links_ang(links_idx_local=[0])[:, 0]
        foot = self.robot.get_links_pos(links_idx_local=self.foot_ids, relative=False)
        fv = self.robot.get_links_vel(links_idx_local=self.foot_ids, relative=False)
        force = self.robot.get_links_net_contact_force()[:, self.foot_ids]
        contact = force[:, :, 2] > 3.
        phase = self.elapsed.float()*self.dt*2*torch.pi*1.5
        sw_z = foot[:, self.SWING, 2]
        goal = torch.stack((self.swing_z - sw_z,
                            contact[:, self.SUPPORT].float(),
                            self.base_h - pos[:, 2]), dim=1)
        self.obs = torch.cat((quat, pos[:, 2:3], inverse_rotate(quat, vel),
                              inverse_rotate(quat, ang)*.25, q-self.nominal, dq*.1,
                              (foot-pos[:, None, :]).flatten(1), fv.flatten(1)*.5,
                              contact.float(), goal, self.action,
                              torch.sin(phase)[:, None], torch.cos(phase)[:, None]),
                             dim=1).clamp(-20, 20)
        self.state = (pos, quat, vel, ang, q, dq, foot, fv, contact)
        return self.obs

    @torch.no_grad()
    def step(self, action):
        previous = self.action.clone()
        self.action = .5*self.action + .5*action.clamp(-2., 2.)
        target = self.nominal.expand(self.n, -1).clone()
        target[:, :10] += self.action*self.scales
        target = torch.minimum(torch.maximum(target, self.lower+.01), self.upper-.01)
        effort = torch.zeros(self.n, device=self.device)
        for _ in range(4):
            q = self.robot.get_dofs_position()[:, 6:]
            dq = self.robot.get_dofs_velocity()[:, 6:]
            tau = self.ff + self.kp*(target-q) - self.kd*dq
            legs = tau[:, :10].clamp(-10.5, 10.5)
            motors = torch.cat((legs[:, :5]@self.motor_r, legs[:, 5:]@self.motor_l), dim=1)
            scale = (10.46/(motors.abs().amax(1, keepdim=True)+1e-6)).clamp(max=1.)
            tau = torch.cat((legs*scale, tau[:, 10:].clamp(-1., 1.)), dim=1)
            self.robot.control_dofs_force(tau, dofs_idx_local=self.joint_ids)
            self.scene.step()
            effort += tau.square().sum(1)*.25
        self.elapsed += 1
        self.observe()
        pos, quat, vel, ang, q, dq, foot, fv, contact = self.state
        up = 1 - 2*(quat[:, 1].square()+quat[:, 2].square())
        sw_z = foot[:, self.SWING, 2]              # swing ankle z
        st_z = foot[:, self.SUPPORT, 2]            # support ankle z
        st_contact = contact[:, self.SUPPORT]
        sw_contact = contact[:, self.SWING]
        base_h = pos[:, 2]
        # 摆动脚离地高度（相对自身站立时的 sole）
        lift = sw_z - (self.sole)                  # >0 means off ground
        lift_target = self.swing_z
        # 成功：摆脚离地(>2cm，不限上限——参考视频是抬膝较高的踏步)，
        # 支撑脚接触，躯干直立，保持足够久。
        foot_up = (lift > 0.02) & (~sw_contact)
        good = foot_up & st_contact & (up > .93) & (base_h > self.base_h-.05) & \
               (pos[:, 0].abs() < .12) & (pos[:, 1].abs() < .10)
        self.hold = torch.where(good, self.hold+1, torch.zeros_like(self.hold))
        success = self.hold >= self.hold_steps
        fell = (up < .6) | (base_h < .25) | (pos[:, 1].abs() > .3)

        r = torch.zeros(self.n, device=self.device)
        # 摆脚离地奖励：目标 0.03..0.09，超高惩罚（甩太高会破坏平衡）
        r += 3.0*torch.exp(-((lift.clamp(min=0.)-.06)/.04).square())
        r -= 2.0*(lift-.12).clamp(min=0.)                 # 超过12cm惩罚
        r -= 3.0*sw_contact.float()                      # 摆脚不许落地
        # 支撑脚稳定接地
        r += 2.0*st_contact.float()
        r -= 1.0*(st_z - self.sole).abs()
        # 躯干直立
        r += 2.0*up - 4.0*(1-up).square()*10
        # 基座高度与位置
        r -= 5.0*(base_h-self.base_h).square()
        r -= 3.0*(pos[:, 0].square()+pos[:, 1].square())
        # 速度/角速度抑制
        r -= .05*vel[:, :2].square().sum(1) - .02*ang.square().sum(1)
        # 成功/失败
        r += 8.0*good.float() + 50.0*success.float()
        r -= 10.0*fell.float()
        r -= .003*(self.action-previous).square().sum(1) + .00005*effort

        done = fell | success | (self.elapsed >= 400)
        ids = done.nonzero().flatten()
        self.total_episodes += len(ids)
        self.total_success += int(success.sum().item())
        info = dict(episodes=len(ids), successes=int(success.sum().item()),
                    one_foot=int((~sw_contact & st_contact).sum().item()),
                    reward_sum=float(r.sum().item()),
                    duration_sum=float(self.dt*self.elapsed[ids].float().sum().item()) if len(ids) else 0.,
                    timeouts=int((self.elapsed[ids] >= 400).sum().item()) if len(ids) else 0,
                    max_x=float(pos[:, 0].max().item()),
                    max_lift=float(lift.max().item()), hold=int(self.hold.max().item()),
                    fell=int(fell.sum().item()))
        if len(ids):
            self.reset(ids)
        return self.obs.clone(), r, done, info
