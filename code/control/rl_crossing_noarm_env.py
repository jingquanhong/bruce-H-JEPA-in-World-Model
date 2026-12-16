"""无臂版跨越环境（50cm 长 x 8cm 厚 x 8cm 高障碍）。

与 rl_crossing_env.CrossingEnv 的区别：加载 bruce_no_arms.urdf（无臂，10 腿关节），
所有 dof 维度从 22 -> 16（base 6 + 腿 10），WBC 前馈只取腿力矩前 10 维。

必须在 import bruce_expert 之前设置 BRUCE_URDF 指向无臂模型，使 Pinocchio
模型（bx._PIN / WholeBodyController）与 Genesis 仿真模型一致地无臂。
"""
import os
from pathlib import Path

_NOARM_URDF = (Path(__file__).resolve().parents[1] / "BRUCE-OP-main" / "Simulation"
               / "models" / "bruce" / "urdf" / "bruce_no_arms.urdf")
if not _NOARM_URDF.exists():
    raise SystemExit(f"缺少无臂模型: {_NOARM_URDF}")
os.environ["BRUCE_URDF"] = str(_NOARM_URDF)

import argparse
import json
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

import bruce_expert as bx
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
from standing_wbc import WholeBodyController

NOARM_URDF = str(_NOARM_URDF)
NQ = 16           # base 6 + 腿关节 10
NJ = 10           # 腿关节数


def inverse_rotate(q, v):
    xyz = q[..., 1:]
    uv = torch.cross(xyz, v, dim=-1)
    return v - 2 * (q[..., :1] * uv - torch.cross(xyz, uv, dim=-1))


class CrossingEnvNoArm:
    dt = .02

    def __init__(self, n_envs=256, seed=0, height=.08, center=.14, thickness=.08,
                 friction=.85, body_height=.4, reward_version=2, goal_reset_prob=0.,
                 camera=False, max_steps=400, render_env_idx=None, control_substep_dt=.005,
                 obstacle_spec=None,obstacle_asset_dir=None):
        import genesis as gs
        backend_name=os.environ.get('BRUCE_SIM_BACKEND','gpu')
        if backend_name not in ('gpu','cpu'):
            raise ValueError('BRUCE_SIM_BACKEND must be gpu or cpu')
        gs.init(backend=gs.cpu if backend_name=='cpu' else gs.gpu, seed=seed, logging_level='warning')
        self.n = n_envs
        self.device = gs.device
        self.height = height
        self.center = center
        self.thickness = thickness
        self.reward_version = reward_version
        self.goal_reset_prob = goal_reset_prob
        self.max_steps = int(max_steps)
        self.row = bx._pose({'r': (0, .025), 'l': (0, .025)}, -.035, body_height)
        self.scene = gs.Scene(show_viewer=False, show_FPS=False,
                              sim_options=gs.options.SimOptions(dt=control_substep_dt, substeps=int(round(control_substep_dt/.0005))),
                              rigid_options=gs.options.RigidOptions(dt=.0005),
                              vis_options=gs.options.VisOptions(rendered_envs_idx=[render_env_idx])
                              if render_env_idx is not None else gs.options.VisOptions())
        self.floor = self.scene.add_entity(morph=gs.morphs.Plane(),
                                           material=gs.materials.Rigid(friction=friction))
        # 障碍：长 0.5m(y) x 厚 thickness(x) x 高 height(z)
        if obstacle_spec is None:
            self.box = self.scene.add_entity(
                morph=gs.morphs.Box(pos=(center, 0, height / 2), size=(thickness, .5, height), fixed=True),
                material=gs.materials.Rigid(friction=friction),
                surface=gs.surfaces.Default(color=(.85, .18, .12))
                if render_env_idx is not None else gs.surfaces.Default())
            self.obstacle_entities=[self.box]
        else:
            from obstacle_shapes import add_obstacles,validate_envelope
            validate_envelope(obstacle_spec,center-thickness/2,thickness,height)
            if obstacle_asset_dir is None:raise ValueError('Shape assets need an explicit output directory')
            self.obstacle_entities=add_obstacles(self.scene,obstacle_spec,friction,obstacle_asset_dir)
            self.box=self.obstacle_entities[0]
        self.robot = self.scene.add_entity(
            morph=gs.morphs.URDF(file=NOARM_URDF, default_armature=0.),
            material=gs.materials.Rigid(friction=friction))
        self.camera = self.scene.add_camera(
            res=(640, 480), pos=(1.0, -1.4, 0.8), lookat=(0.15, 0.0, 0.25),
            fov=45, GUI=False) if camera else None
        self.scene.build(n_envs=n_envs)
        self.robot.set_dofs_armature(np.full(NJ, .00182), dofs_idx_local=np.arange(6, 16))
        self.robot.set_dofs_kp(np.zeros(NQ))
        self.robot.set_dofs_kv(np.zeros(NQ))
        limits = np.r_[np.zeros(6), np.full(NJ, 10.5)]
        self.robot.set_dofs_force_range(-limits, limits)
        self.foot_ids = [next(i for i, l in enumerate(self.robot.links)
                              if l.name == name) for name in ("ankle_pitch_link_r", "ankle_pitch_link_l")]
        self.joint_ids = np.arange(6, 16)
        self.nominal = torch.tensor(self.row[6:16], device=self.device, dtype=torch.float32)
        self.initial = torch.tensor(np.r_[self.row[:3], [1., 0, 0, 0], self.row[6:16]],
                                    device=self.device, dtype=torch.float32)
        leg_names = [n for n, s in sorted(bx._ROW_SLOT.items(), key=lambda it: it[1]) if s < NJ]
        xml = ET.parse(NOARM_URDF).getroot()
        byname = {j.get('name'): j for j in xml.findall('joint')}
        self.lower = torch.tensor([float(byname[n].find('limit').get('lower')) for n in leg_names],
                                  device=self.device)
        self.upper = torch.tensor([float(byname[n].find('limit').get('upper')) for n in leg_names],
                                  device=self.device)
        self.scales = torch.tensor([.15, .65, .35, .8, .55] * 2, device=self.device)
        self.kp = torch.tensor([50.] * NJ, device=self.device)
        self.kd = torch.tensor([1.5] * NJ, device=self.device)
        self.motor_r = torch.tensor(BEAR_TO_JOINT_RIGHT, device=self.device, dtype=torch.float32)
        self.motor_l = torch.tensor(BEAR_TO_JOINT_LEFT, device=self.device, dtype=torch.float32)
        state = dict(base_pos=self.row[:3], base_quat=np.array([1., 0, 0, 0]),
                     base_vel=np.zeros(3), base_ang=np.zeros(3),
                     dof_pos=np.r_[self.row[:6], self.row[6:16]], dof_vel=np.zeros(NQ))
        c = WholeBodyController(self.row)
        c.command(state, self.row)
        self.ff = torch.tensor(c.full_command[:NJ], device=self.device, dtype=torch.float32)
        self.action = torch.zeros((n_envs, NJ), device=self.device)
        self.elapsed = torch.zeros(n_envs, device=self.device, dtype=torch.int32)
        self.hold = torch.zeros(n_envs, device=self.device, dtype=torch.int32)
        self.hit = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
        self.full_start = torch.ones(n_envs, device=self.device, dtype=torch.bool)
        self.ep_reward = torch.zeros(n_envs, device=self.device)
        self.total_episodes = 0
        self.total_screen_success = 0
        self.reset(torch.arange(n_envs, device=self.device))
        self.observe()
        self.obs_dim = self.obs.shape[1]

    def reset(self, ids):
        if not len(ids):
            return
        q = self.initial.expand(len(ids), -1).clone()
        q[:, 7:17] += .008 * torch.randn((len(ids), NJ), device=self.device)
        near_goal = torch.rand(len(ids), device=self.device) < self.goal_reset_prob
        q[:, 0] += near_goal * (self.center + self.thickness / 2 + .1 - float(self.row[0]))
        self.full_start[ids] = ~near_goal
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        self.action[ids] = 0.
        self.elapsed[ids] = 0
        self.hold[ids] = 0
        self.hit[ids] = False
        self.ep_reward[ids] = 0.

    def observe(self):
        qpos = self.robot.get_qpos()
        q = self.robot.get_dofs_position()[:, 6:]
        dq = self.robot.get_dofs_velocity()[:, 6:]
        pos = qpos[:, :3]
        quat = qpos[:, 3:7]
        vel = self.robot.get_links_vel(links_idx_local=[0], relative=False)[:, 0]
        ang = self.robot.get_links_ang(links_idx_local=[0])[:, 0]
        foot = self.robot.get_links_pos(links_idx_local=self.foot_ids, relative=False)
        fv = self.robot.get_links_vel(links_idx_local=self.foot_ids, relative=False)
        force = self.robot.get_links_net_contact_force()[:, self.foot_ids]
        contact = force[:, :, 2] > 3.
        phase = self.elapsed.float() * self.dt * 2 * torch.pi * 1.5
        goal = torch.stack((self.center - pos[:, 0], torch.full_like(phase, self.height),
                            self.center + self.thickness / 2 + .1 - pos[:, 0]), dim=1)
        self.obs = torch.cat((quat, pos[:, 2:3], inverse_rotate(quat, vel), inverse_rotate(quat, ang) * .25,
                              q - self.nominal, dq * .1, (foot - pos[:, None, :]).flatten(1),
                              fv.flatten(1) * .5, contact.float(), goal, self.action,
                              torch.sin(phase)[:, None], torch.cos(phase)[:, None]), dim=1).clamp(-20, 20)
        self.state = (pos, quat, vel, ang, q, dq, foot, fv, contact)
        return self.obs

    @torch.no_grad()
    def step(self, action):
        old_pos = self.state[0][:, 0].clone()
        old_min = self.state[6][:, :, 0].min(1).values.clone()
        old_foot_z = self.state[6][:, :, 2].clone()
        previous = self.action.clone()
        self.action = .5 * self.action + .5 * action.clamp(-2., 2.)
        target = self.nominal.expand(self.n, -1).clone()
        target[:, :NJ] += self.action * self.scales
        target = torch.minimum(torch.maximum(target, self.lower + .01), self.upper - .01)
        contacts_now = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        effort = torch.zeros(self.n, device=self.device)
        for _ in range(4):
            q = self.robot.get_dofs_position()[:, 6:]
            dq = self.robot.get_dofs_velocity()[:, 6:]
            tau = self.ff + self.kp * (target - q) - self.kd * dq
            legs = tau.clamp(-10.5, 10.5)
            motors = torch.cat((legs[:, :5] @ self.motor_r, legs[:, 5:] @ self.motor_l), dim=1)
            scale = (10.46 / (motors.abs().amax(1, keepdim=True) + 1e-6)).clamp(max=1.)
            tau = legs * scale
            self.robot.control_dofs_force(tau, dofs_idx_local=self.joint_ids)
            self.scene.step()
            for obstacle in self.obstacle_entities:
                c = self.robot.get_contacts(with_entity=obstacle, is_padded=True)
                contacts_now |= c['valid_mask'].any(1)
            effort += tau.square().sum(1) * .25
        self.hit |= contacts_now
        self.elapsed += 1
        self.observe()
        pos, quat, vel, ang, q, dq, foot, fv, contact = self.state
        up = 1 - 2 * (quat[:, 1].square() + quat[:, 2].square())
        fell = (pos[:, 2] < .23) | (up < .65) | (pos[:, 1].abs() > .32) | \
               (pos[:, 0] < -.25) | (pos[:, 0] > 1.) | (foot[:, :, 1].abs().amax(1) > .24)
        timeout = self.elapsed >= self.max_steps

        foot_clear = foot[:, :, 0].min(1).values > self.center + self.thickness / 2 + .0435
        goal_reached = foot_clear & (pos[:, 0] > self.center + self.thickness / 2 + .065)
        desired = ((self.center + self.thickness / 2 + .1 - pos[:, 0]) * 2).clamp(-.1, .20)
        # 站稳判据：跨过后直立、慢速、双脚落地（用脚 z 高度判断，比接触力阈值更鲁棒）
        feet_low = foot[:, :, 2].amax(1) < float(self.row[2]) - .30  # 双脚踝都不高于站立踝
        good = goal_reached & (up > .90) & (vel.norm(dim=1) < .25) & feet_low & (~self.hit)
        self.hold = torch.where(good, self.hold + 1, torch.zeros_like(self.hold))
        terminal_success = self.hold >= 25
        screen_success = terminal_success & self.full_start

        goal_x = self.center + self.thickness / 2 + .1
        # ---- 主奖励：前进速度跟踪（未过线时必须前进，原地会持续亏分）----
        # 未越过目标线：要求 vx -> 0.18；已越过：要求停下来 vx -> 0
        target_vx = torch.where(pos[:, 0] > goal_x, torch.zeros_like(pos[:, 0]),
                                torch.full_like(pos[:, 0], 0.18))
        reward = 2.0 * torch.exp(-((vel[:, 0] - target_vx).square()) / .05)
        # 前向位移差分奖励（辅助）
        reward += 15 * (pos[:, 0] - old_pos).clamp(-.02, .02)
        # 双脚前进差分奖励
        reward += 6 * (foot[:, :, 0].min(1).values.clamp(max=goal_x + .035)
                       - old_min.clamp(max=goal_x + .035)).clamp(-.03, .03)
        clean_goal = goal_reached & (~self.hit)
        reward += clean_goal.float() * (.5 + .10 * torch.exp(-vel.square().sum(1) / .025))
        # 跨过后站稳奖励
        past_line = pos[:, 0] > goal_x
        settle = past_line & (up > .9)
        reward += settle.float() * (1.5 * torch.exp(-vel.square().sum(1) / .02) + .3 * up)
        fell |= pos[:, 0] > goal_x + .35
        # 姿态/能耗正则（弱化，避免压过前进信号）
        reward += .01 * up + .02 * torch.exp(-((pos[:, 2] - float(self.row[2])) / .08).square())
        reward -= .01 * vel[:, 1].square() + .005 * ang.square().sum(1)
        reward -= .003 * (self.action - previous).square().sum(1) + .00005 * effort
        reward -= .01 * (fv[:, :, :2].square().sum(2) * contact).sum(1)
        reward -= .25 * contacts_now.float() + 3 * fell.float()
        reward += 40 * terminal_success.float()

        self.ep_reward += reward
        done = fell | timeout | terminal_success
        ids = done.nonzero().flatten()
        info = dict(episodes=int(len(ids)),
                    screen_successes=int(screen_success.sum().item()),
                    curriculum_successes=int((terminal_success & ~self.full_start).sum().item()),
                    reward_sum=float(self.ep_reward[ids].sum().item()) if len(ids) else 0.,
                    duration_sum=float(self.elapsed[ids].sum().item()) * self.dt if len(ids) else 0.,
                    max_x=float(pos[:, 0].max().item()), mean_x=float(pos[:, 0].mean().item()),
                    timeouts=int((timeout & ~fell).sum().item()))
        self.total_episodes += info['episodes']
        self.total_screen_success += info['screen_successes']
        self.reset(ids)
        if len(ids):
            self.observe()
        return self.obs, reward, done, info


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--envs', type=int, default=128)
    p.add_argument('--steps', type=int, default=100)
    args = p.parse_args()
    torch.set_num_threads(1)
    env = CrossingEnvNoArm(args.envs)
    start = time.perf_counter()
    for i in range(args.steps):
        _, r, d, info = env.step(torch.zeros((args.envs, NJ), device=env.device))
        if i % 20 == 0:
            print(i, float(r.mean()), info, flush=True)
    print(json.dumps(dict(envs=args.envs, steps=args.steps,
                          seconds=time.perf_counter() - start, obs_dim=env.obs_dim,
                          screen_successes=env.total_screen_success)), flush=True)
