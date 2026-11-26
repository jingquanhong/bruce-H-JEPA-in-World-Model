"""Parallel Genesis environment for single-foot step-up onto a platform.

Tasks: approach -> lift one foot above the platform -> place it on top ->
shift CoM over the support foot -> bring the second foot up -> stand stable.
Dense staged rewards give a learning gradient (no sparse-reward standstill).
"""
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch
import genesis as gs
import bruce_env as be
import bruce_expert as bx
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
from standing_wbc import WholeBodyController
from rl_crossing_env import inverse_rotate


class StepUpEnv:
    dt = .02

    def __init__(self, n_envs=256, seed=0, height=.10, front=.14, depth=.40,
                 friction=.9, body_height=.4, width=.5, reward_version=1, camera=False,
                 start_x=None):
        try:
            gs.init(backend=gs.gpu, seed=seed, logging_level='warning')
        except Exception:
            pass  # Genesis 已初始化（同一进程内建第二个环境）
        self.n = n_envs
        self.device = gs.device
        self.height = height
        self.front = front
        self.depth = depth
        self.width = width
        self.reward_version = reward_version
        # start_x: 起始基座 x。参考视频是贴近台阶抬腿踏步，默认仍用远处起点；
        # 传 start_x=front-0.08 可让机器人贴近台阶前沿、原地抬腿上台。
        self.start_x = float(self.front - 0.08) if start_x is None else float(start_x)
        self.row = bx._pose({'r': (0, .025), 'l': (0, .025)}, self.start_x, body_height)
        self.scene = gs.Scene(show_viewer=False, show_FPS=False,
                              sim_options=gs.options.SimOptions(dt=.005, substeps=10),
                              rigid_options=gs.options.RigidOptions(dt=.0005))
        self.floor = self.scene.add_entity(morph=gs.morphs.Plane(),
                                           material=gs.materials.Rigid(friction=friction))
        # 平台：前沿 front，后沿 front+depth，顶面 height
        self.box = self.scene.add_entity(
            morph=gs.morphs.Box(pos=(front + depth/2, 0, height/2),
                                size=(depth, width, height), fixed=True),
            material=gs.materials.Rigid(friction=friction))
        self.robot = self.scene.add_entity(
            morph=gs.morphs.URDF(file=str(be.DEFAULT_URDF), default_armature=0.),
            material=gs.materials.Rigid(friction=friction))
        self.camera = self.scene.add_camera(
            res=(640, 480), pos=(1.15, -1.5, 0.85),
            lookat=(0.14, 0.0, 0.26), fov=42, GUI=False) if camera else None
        self.scene.build(n_envs=n_envs)
        self.robot.set_dofs_armature(np.full(10, .00182), dofs_idx_local=np.arange(6, 16))
        self.robot.set_dofs_kp(np.zeros(22)); self.robot.set_dofs_kv(np.zeros(22))
        limits = np.r_[np.zeros(6), np.full(10, 10.5), np.ones(6)]
        self.robot.set_dofs_force_range(-limits, limits)
        self.foot_ids = [next(i for i, l in enumerate(self.robot.links) if l.name == name)
                         for name in be.ANKLE_LINKS]
        self.joint_ids = np.arange(6, 22)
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
        self.hit = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
        self.ever_foot_on = torch.zeros(n_envs, device=self.device, dtype=torch.bool)
        self.total_episodes = 0
        self.total_success = 0
        self.reset(torch.arange(n_envs, device=self.device)); self.observe()
        self.obs_dim = self.obs.shape[1]

    def reset(self, ids):
        if not len(ids): return
        q = self.initial.expand(len(ids), -1).clone()
        q[:, 7:17] += .01*torch.randn((len(ids), 10), device=self.device)
        self.robot.set_qpos(q, envs_idx=ids, zero_velocity=True)
        self.action[ids] = 0.; self.elapsed[ids] = 0; self.hold[ids] = 0
        self.hit[ids] = False; self.ever_foot_on[ids] = False; self.step_ep_reward = 0

    def observe(self):
        qpos = self.robot.get_qpos(); q = self.robot.get_dofs_position()[:, 6:]
        dq = self.robot.get_dofs_velocity()[:, 6:]
        pos = qpos[:, :3]; quat = qpos[:, 3:7]
        vel = self.robot.get_links_vel(links_idx_local=[0], relative=False)[:, 0]
        ang = self.robot.get_links_ang(links_idx_local=[0])[:, 0]
        foot = self.robot.get_links_pos(links_idx_local=self.foot_ids, relative=False)
        fv = self.robot.get_links_vel(links_idx_local=self.foot_ids, relative=False)
        force = self.robot.get_links_net_contact_force()[:, self.foot_ids]
        contact = force[:, :, 2] > 3.
        phase = self.elapsed.float()*self.dt*2*torch.pi*1.5
        goal = torch.stack((self.front-pos[:, 0],
                            torch.full_like(phase, self.height),
                            self.front+self.depth/2-pos[:, 0]), dim=1)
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
        old_pos = self.state[0][:, 0].clone()
        old_foot = self.state[6].clone()
        old_foot_z = old_foot[:, :, 2].clone()
        old_min_x = old_foot[:, :, 0].min(1).values.clone()
        previous = self.action.clone()
        self.action = .5*self.action + .5*action.clamp(-2., 2.)
        target = self.nominal.expand(self.n, -1).clone()
        target[:, :10] += self.action*self.scales
        target = torch.minimum(torch.maximum(target, self.lower+.01), self.upper-.01)
        contacts_now = torch.zeros(self.n, device=self.device, dtype=torch.bool)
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
            c = self.robot.get_contacts(with_entity=self.box, is_padded=True)
            contacts_now |= c['valid_mask'].any(1)
            effort += tau.square().sum(1)*.25
        self.hit |= contacts_now
        self.elapsed += 1
        self.observe()
        pos, quat, vel, ang, q, dq, foot, fv, contact = self.state
        up = 1 - 2*(quat[:, 1].square()+quat[:, 2].square())
        ankle_x = foot[:, :, 0]; ankle_z = foot[:, :, 2]
        sole = bx.SOLE
        # 脚是否在台面上
        on_x = (ankle_x >= self.front-.02) & (ankle_x <= self.front+self.depth+.02)
        on_top = on_x & (ankle_z >= self.height+sole-.03) & (ankle_z <= self.height+sole+.04)
        n_on = on_top.float().sum(1)
        both_on = n_on >= 2
        one_on = n_on >= 1
        self.ever_foot_on |= one_on
        # 质心是否上台
        com_over = pos[:, 0] > self.front+.03
        # 成功：双脚上台 + 质心在上 + 竖直 + 慢 + 稳定
        # 注意：step-up 时脚必须接触平台顶面，不能用 (~self.hit) 排除接触，
        # 否则成功判据永远为 False（历史 bug）。
        # 放宽 vel 阈值：双脚踏上台面完成 step-up 动作是核心；站立速度可略大。
        if self.reward_version >= 6:
            # v6 参考形态：基座留地面、双脚踏上台面即算成功（对齐基座外力辅助视频的动作）
            base_ok = pos[:, 0] < self.front + 0.06   # 基座不冲上台
            good = both_on & base_ok & (up > .88) & (vel.norm(dim=1) < .35)
        else:
            good = both_on & com_over & (up > .88) & (vel.norm(dim=1) < .35)
        self.hold = torch.where(good, self.hold+1, torch.zeros_like(self.hold))
        success = self.hold >= 3     # 0.06s：双脚同时踏上台面即算完成 step-up 动作
        fell = (pos[:, 2] < .18) | (up < .6) | (pos[:, 1].abs() > .35) | \
               (pos[:, 0] < -.3) | (pos[:, 0] > self.front+self.depth+.5)
        timeout = self.elapsed >= 400   # 8s

        # ---- 分阶段稠密奖励 ----
        r = torch.zeros(self.n, device=self.device)
        # 接近台阶前沿：质心 x 向 front 靠近（势场）
        r += .5*torch.exp(-((pos[:, 0]-self.front)/.12).square())
        r -= .15*(self.front-pos[:, 0]).clamp(min=0, max=.5)
        # 抬脚高度：鼓励任一脚达到台面高度（差分+势场）
        foot_z_max = ankle_z.max(1).values
        r += 1.2*torch.sigmoid((foot_z_max-(self.height+sole-.01))*20)
        r += 1.5*((foot_z_max-(self.height+sole-.01)).clamp(min=0, max=.12))
        # 脚越过前沿：脚 x 超 front
        foot_x_max = ankle_x.max(1).values
        r += .8*((foot_x_max-self.front).clamp(min=0, max=.15))
        # 单脚上台奖励（关键中间里程碑）
        r += 3.0*one_on.float()
        r += 2.0*((old_foot_z-(self.height+sole)).abs().min(1).values -
                  (ankle_z-(self.height+sole)).abs().min(1).values).clamp(-.03, .03)
        # 单脚在台上时，鼓励把基座抬高到台面站立高度（支撑转移的前提）
        # 双脚上台需要基座从 ~0.40 抬到 ~0.45；没有这一项策略永远蹲在台前。
        z_target = self.height + (float(self.row[2]) - sole)   # 台面站立时的基座高
        single_support = one_on & (~both_on)
        r += single_support.float() * (2.0*(pos[:, 2]-z_target).clamp(max=0) +
                                       3.0*torch.sigmoid((pos[:, 2]-(z_target-.03))*30))
        # 关键：单脚在台上时，奖励"另一只脚"抬向台面高度并越过长沿跟上。
        # 这是第二脚踏上的直接梯度，解决 one=64/64 但 both=0 的瓶颈。
        off_top_z = torch.where(on_top, torch.zeros_like(ankle_z), ankle_z)
        other_z_max = off_top_z.max(1).values
        r += single_support.float() * (4.0*torch.sigmoid((other_z_max-(self.height+sole-.02))*25) +
                                       2.0*other_z_max.clamp(max=self.height+sole))
        # 重心上台（支撑转移）
        r += 2.0*com_over.float() + .5*torch.sigmoid((pos[:, 0]-self.front)*10)
        # 双脚上台 + 站稳
        r += 4.0*both_on.float()
        r += 3.0*good.float()
        r += 30.0*success.float()
        # 惩罚
        r -= 8.0*fell.float()
        # 不惩罚平台接触：step-up 必须踩上平台；只用脚底高度/姿态约束保证是踩顶面而非撞立面
        # 惩罚水平速度：全程轻微，双脚上台后强烈（防止上台后继续往前冲、站不稳）
        r -= .01*vel[:, 0].square() + .01*vel[:, 1].square() + .004*ang.square().sum(1)
        r -= both_on.float()*(1.5*vel[:, 0].square() + 1.0*vel[:, 1].square())
        r -= .003*(self.action-previous).square().sum(1) + .00005*effort
        r += .01*up

        # ---- v6：钉在原地的踏步（基座外力辅助视频的形态，纯关节逼近）----
        if self.reward_version >= 6:
            tilt = (1-up).clamp(min=0)
            r -= 8.0*tilt + 1.0*(1-up)          # 强烈直立
            r += 2.0*torch.exp(-((up-1.0)/.02).square())
            # 基座钉在起点附近（不前冲、不上台）
            dx = (pos[:, 0] - self.start_x)
            r -= 6.0*dx.clamp(min=0).square() - 2.0*dx.abs()
            r -= 1.0*vel[:, 0].square()
            # 支撑脚在髋正下方（竖直支撑，参考的关键特征）：
            # 较低的脚应靠近基座 x
            low_id = ankle_z.argmin(1)
            support_x = ankle_x.gather(1, low_id[:, None]).squeeze(1)
            r -= 3.0*(support_x - pos[:, 0]).square().clamp(max=.09)
            # 摆动脚收膝高抬：脚 z 高，且脚 x 不要离基座太远（收腿而非前伸）
            high_id = ankle_z.argmax(1)
            swing_x = ankle_x.gather(1, high_id[:, None]).squeeze(1)
            swing_z = ankle_z.gather(1, high_id[:, None]).squeeze(1)
            r += 2.5*swing_z.clamp(max=self.height+sole+.06)
            r += 1.5*torch.exp(-((swing_z-(self.height+sole+.01))/.04).square())
            r -= 1.5*(swing_x - (pos[:, 0]+.10)).square().clamp(max=.09)
            # 成功落脚在台面
            r += 5.0*one_on.float() + 6.0*both_on.float()
            r -= .03*ang.square().sum(1)
        elif self.reward_version >= 5:
            # v5：更强的参考形态——躯干接近直立(up>0.95)，基座基本原地
            tilt = (1-up).clamp(min=0)          # up=cos(倾角)，tilt 越大越倾斜
            r -= 6.0*tilt                        # 重罚任何倾斜（比 v4 强很多）
            r += 1.0*torch.exp(-((up-1.0)/.03).square())  # 直立额外奖励
            # 基座不能冲过台阶前沿太多（保持在台面上但不过冲）
            over = (pos[:, 0] - (self.front+.06)).clamp(min=0)
            r -= 4.0*over
            r -= 1.5*vel[:, 0].clamp(min=0).square()
            # 摆动腿高抬过台面（收膝踏步形态）
            swing_z = ankle_z.max(1).values
            swing_x = ankle_x.gather(1, ankle_z.argmax(1, keepdim=True)).squeeze(1)
            r += 2.0*swing_z.clamp(max=self.height+sole+.05)
            r += 1.2*torch.exp(-((swing_x-(self.front+.02))/.05).square())
            r -= .03*ang.square().sum(1)
        elif self.reward_version >= 4:
            # 躯干直立：up 接近 1，重罚前倾/后仰
            r += .15*up - .30*(1-up).square()*10
            # 基座尽量待在台阶前沿附近，不前冲（目标就在起始点前方一点）
            target_x = self.start_x + .05
            r -= .25*(pos[:, 0]-target_x).square().clamp(max=.25)
            r -= .20*vel[:, 0].clamp(min=0).square()
            # 摆动腿高抬过台面：脚 z 越高越好（到台面高度），但脚 x 别伸太远（收膝踏步）
            swing_z = ankle_z.max(1).values
            swing_x = ankle_x.gather(1, ankle_z.argmax(1, keepdim=True)).squeeze(1)
            r += 2.5*swing_z.clamp(max=self.height+sole+.05)
            # 脚抬到前沿正上方（x 接近前沿）比伸到远处更符合参考
            r += 1.0*torch.exp(-((swing_x-(self.front+.02))/.06).square())
            # 支撑腿稳定：至少一脚在低处支撑
            r += .1*(ankle_z.min(1).values < self.height*0.5).float()
            # 姿态角速度惩罚（身体别晃）
            r -= .02*ang.square().sum(1)

        done = fell | timeout | success
        ids = done.nonzero().flatten()
        info = dict(episodes=int(len(ids)),
                    successes=int(success[ids].sum().item()) if len(ids) else 0,
                    one_foot=int(one_on[ids].sum().item()) if len(ids) else 0,
                    fell=int(fell[ids].sum().item()) if len(ids) else 0,
                    duration_sum=float(self.elapsed[ids].sum().item())*self.dt if len(ids) else 0.,
                    timeouts=int((timeout[ids] & ~fell[ids]).sum().item()) if len(ids) else 0,
                    max_x=float(pos[:, 0].max().item()),
                    mean_x=float(pos[:, 0].mean().item()),
                    max_foot_z=float(foot_z_max.max().item()),
                    reward_sum=float(r[ids].sum().item()) if len(ids) else 0.)
        self.total_episodes += info['episodes']
        self.total_success += info['successes']
        self.reset(ids)
        if len(ids): self.observe()
        return self.obs, r, done, info
