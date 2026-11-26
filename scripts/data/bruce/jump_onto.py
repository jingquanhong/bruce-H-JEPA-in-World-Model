#!/usr/bin/env python3
"""BRUCE 双足跳上固定障碍物顶面。

复现 arXiv:2304.00536《Design of a Jumping Control Framework with Heuristic
Landing for Bipedal Robots》的四阶段：

  ① 离线质心动量轨迹优化  -> jump_traj_opt.py（论文 Sec. III）
  ② 腾空动量反馈落脚修正  -> jump_core.landing_targets（论文 Eq. 18-22）
  ③ 腾空关节 PD           -> jump_core.flight_pd（论文 Eq. 23）
  ④ 全身 QP 低层           -> support_wbc.SupportController（论文 Eq. 24-25 同构：
                              接触扳手为规划变量、摩擦棱锥、扭矩/电流上限、关节限位前瞻）

仿真正确不等于实物可执行：本脚本的 autonomous_success 恒为 False。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import pinocchio as pin

import bruce_env as be
import bruce_expert as bx
from qualification import (BEAR_TO_JOINT_LEFT, BEAR_TO_JOINT_RIGHT,
                           motor_current_from_joint_torque)
from qp_solver import solve_interior
from support_wbc import SupportController
from flight_wbc import FlightController

_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "output" / "bruce_jump_paper_20261116"))
import jump_core  # noqa: E402  论文组件单一来源，避免复制公式
import jump_traj_opt as jt  # noqa: E402  论文阶段①（离线质心动量轨迹优化）


# --------------------------------------------------------------------------
# 平台几何
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Platform:
    """固定平台（障碍物顶面）。"""

    cx: float          # 平台中心 x
    top: float         # 顶面高度 z
    depth: float       # x 向深度
    width: float       # y 向宽度
    friction: float = 1.0

    @property
    def x_front(self):
        return self.cx - self.depth / 2

    @property
    def x_back(self):
        return self.cx + self.depth / 2

    @property
    def half(self):
        return (self.depth / 2, self.width / 2, self.top / 2)

    @property
    def pos(self):
        return (self.cx, 0.0, self.top / 2)

    def ankle_x_window(self):
        """双脚踝原点 x 的可落区间：脚跟不出前沿、脚尖不出后沿。"""
        lo = self.x_front + bx.HEEL
        hi = self.x_back - bx.TOE
        return lo, hi

    def contains_sole(self, ankle_x, ankle_z, tol=0.005):
        """脚底（踝原点 - SOLE）是否完整落在顶面内。"""
        sole_z = ankle_z - bx.SOLE
        lo, hi = self.ankle_x_window()
        return bool(lo - tol <= ankle_x <= hi + tol
                    and abs(sole_z - self.top) <= tol)


# 站立姿态：基座相对支撑面的悬高（bruce_expert 标定值）
H_CROUCH = 0.35        # 深蹲（膝角约 -1.58 rad），跳跃起跳前的蓄力姿态
H_STAND = 0.46         # 直腿站立
LEG = bx.L1 + bx.L2    # 腿长 0.4048 m
MASS = bx.MASS         # 4.524 kg

# 腿部关节限位（URDF 实测，行布局 slot 顺序：右腿0-4 左腿5-9）
#   slot 0/5 hip_yaw, 1/6 hip_pitch, 2/7 hip_roll, 3/8 knee, 4/9 ankle
LEG_LIMIT_LO = np.array([-.785, -.4, -.785, -2.5, -1.5] * 2)
LEG_LIMIT_HI = np.array([.785, 2.5, .785, 0.0, 1.5] * 2)


def ankle_z_for(surface_z):
    """支撑面高度 -> 踝原点高度（踝原点到脚底 SOLE）。"""
    return surface_z + bx.SOLE


def standing_row(ankle_x, surface_z, height=H_CROUCH):
    """双脚站在支撑面上的 22 维目标行。

    基座 x 相对踝原点前移 HIP_X（与 bruce_expert._pose 同一约定）。
    """
    base_x = ankle_x - bx.HIP_X
    base_z = surface_z + height
    return bx._pose({'r': (ankle_x, ankle_z_for(surface_z)),
                     'l': (ankle_x, ankle_z_for(surface_z))},
                    base_x, base_z)


def make_scene(platform: Platform, *, backend='gpu', camera=False, seed=0):
    """建场：地面 + 固定平台 + BRUCE。"""
    return be.BruceScene(
        backend=backend, seed=seed, camera=camera,
        control_mode='joint_only',
        box_specs=[dict(half=platform.half, pos=platform.pos,
                        friction=platform.friction, fixed=True)])


def platform_box_spec(platform: Platform):
    return dict(half=platform.half, pos=platform.pos,
                friction=platform.friction, fixed=True)


# --------------------------------------------------------------------------
# 状态读取辅助
# --------------------------------------------------------------------------
def centroidal_state(controller, state):
    """质心位置/速度 + 质心角动量（论文 Eq. 18-22 的动量输入）。"""
    import pinocchio as pin
    m, d = controller.model, controller.data
    q = controller.q0.copy()
    q[:3] = state['base_pos']
    q[3:7] = np.r_[state['base_quat'][1:], state['base_quat'][0]]
    R = pin.Quaternion(q[3:7]).matrix()
    v = np.zeros(m.nv)
    v[:3], v[3:6] = R.T @ state['base_vel'], R.T @ state['base_ang']
    for iq, iv, slot in controller.mapping:
        q[iq] = state['dof_pos'][6 + slot]
        v[iv] = state['dof_vel'][6 + slot]
    pin.computeAllTerms(m, d, q, v)
    pin.centerOfMass(m, d, q, v)
    com = d.com[0].copy()
    vcom = d.vcom[0].copy()
    momentum = pin.computeCentroidalMomentum(m, d, q, v)
    # 质心惯量矩阵：把角动量拆成「整机刚体项 I_y*ω_y」和「腿相对运动的轨道项」，
    # 用来判断腾空前翻到底是躯干自转太快还是腿带着的角动量倒给了躯干。
    pin.ccrba(m, d, q, v)
    return dict(com=com, vcom=vcom,
                omega=np.asarray(state['base_ang'], dtype=float).copy(),
                Igy=float(d.Ig.inertia[1, 1]),
                linear_momentum=momentum.linear.copy(),
                angular_momentum=momentum.angular.copy())


def contact_forces(scene):
    """地面/平台的法向接触力总和（按踝 link 归属）。"""
    total = 0.0
    per_link = {}
    contacts = scene.get_contacts()
    if contacts is None:
        return total, per_link
    for i, (ga, gb) in enumerate(zip(contacts['geom_a'], contacts['geom_b'])):
        if int(ga) == 0:
            geom, force = int(gb), contacts['force_b'][i]
        elif int(gb) == 0:
            geom, force = int(ga), contacts['force_a'][i]
        else:
            continue
        name = scene.geom_link.get(geom)
        fz = max(float(force[2]), 0.0)
        if name in be.ANKLE_LINKS:
            idx = be.ANKLE_LINKS.index(name)
            per_link[idx] = per_link.get(idx, 0.0) + fz
            total += fz
    return total, per_link


def platform_contact_forces(scene, platform):
    """落在平台顶面的接触力（法向 z 分量）。"""
    total = 0.0
    contacts = scene.get_contacts()
    if contacts is None:
        return total
    for i, (ga, gb) in enumerate(zip(contacts['geom_a'], contacts['geom_b'])):
        if int(ga) == 0:
            geom, force = int(gb), contacts['force_b'][i]
        elif int(gb) == 0:
            geom, force = int(ga), contacts['force_a'][i]
        else:
            continue
        name = scene.geom_link.get(geom)
        if name in be.ANKLE_LINKS:
            total += max(float(force[2]), 0.0)
    return total


# --------------------------------------------------------------------------
# 静态站立自检（S1）
# --------------------------------------------------------------------------
def run_static(args):
    platform = Platform(cx=args.platform_cx, top=args.platform_h,
                        depth=args.platform_depth, width=args.platform_width)
    lo, hi = platform.ankle_x_window()
    ankle_x = float(np.clip(args.ankle_x, lo, hi))
    scene = make_scene(platform, backend=args.backend, camera=args.camera)

    row = standing_row(ankle_x, platform.top, height=args.stand_height)
    scene.reset_robot(row[2], row[6:], row[0], row[1])
    scene.set_friction(1.0)
    scene.set_gains(np.zeros(22), np.zeros(22))
    bounds = np.r_[np.zeros(6), np.full(10, 10.5), np.ones(6)]
    scene.robot.set_dofs_force_range(-bounds, bounds)

    controller = SupportController(row, com_weight=10000., swing_weight=1000.,
                                   attitude_weight=50., solver_backend='clarabel')
    com0 = controller.com0.copy()
    feet0 = np.array([p.translation.copy() for p in controller.feet0])

    history = []
    peak_torque = peak_current = 0.0
    for i in range(int(args.duration / 0.005)):
        t = i * 0.005
        state = scene.read_state()
        feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
        command = controller.command(state, com0, feet0, [0, 1])
        scene.robot.control_dofs_force(command, dofs_idx_local=np.arange(6, 22))
        for _ in range(args.substeps):
            scene.step()
            actual = be.to_np(scene.robot.get_dofs_control_force())
            peak_torque = max(peak_torque, float(np.abs(actual[6:16]).max()))
            peak_current = max(peak_current,
                               float(np.abs(motor_current_from_joint_torque(actual[6:16])).max()))
        if i % 20 == 0:
            history.append(dict(t=t, base=state['base_pos'].tolist(),
                                feet=feet.tolist(),
                                force=float(sum(state['foot_force']))))

    state = scene.read_state()
    feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
    box = scene.box_pos(scene.boxes[0])
    soles = [float(f[2] - bx.SOLE) for f in feet]
    checks = {
        'feet_on_platform_top': all(abs(s - platform.top) < 0.006 for s in soles),
        'ankle_x_in_window': all(lo - 1e-3 <= f[0] <= hi + 1e-3 for f in feet),
        'base_height_stable': abs(state['base_pos'][2] - row[2]) < 0.02,
        'platform_not_moved': bool(np.linalg.norm(box - np.array(platform.pos)) < 1e-6),
        'torque_within_limit': peak_torque <= 10.5 + 1e-6,
        'current_within_limit': peak_current <= 29.99 + 1e-6,
        'upright': bool(be.quat_to_mat(state['base_quat'])[2, 2] > 0.98),
    }
    report = dict(mode='static', platform=asdict(platform),
                  ankle_x_window=[lo, hi], ankle_x=ankle_x,
                  reference_row=row.tolist(),
                  final_base=state['base_pos'].tolist(),
                  final_feet=feet.tolist(),
                  final_soles_z=soles,
                  box_pos=box.tolist(),
                  peak_torque_nm=peak_torque, peak_current_a=peak_current,
                  checks=checks, passed=all(checks.values()),
                  history=history)
    print(json_dump({k: v for k, v in report.items() if k != 'history'}, indent=2))
    if args.json:
        Path(args.json).write_text(json_dump(report, indent=2))
    return 0 if report['passed'] else 1


def json_dump(obj, **kwargs):
    """numpy 标量（np.bool_ / np.float64）需要先转成 python 原生类型。"""
    return json.dumps(obj, ensure_ascii=False,
                      default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
                      **kwargs)


# --------------------------------------------------------------------------
# 论文四阶段的实时执行
# --------------------------------------------------------------------------
TORQUE_LIMIT = 10.5          # 腿关节力矩上限（N·m）
CURRENT_LIMIT = 29.99        # 电机电流上限（A）
ARM_TORQUE_LIMIT = 1.0       # 臂关节力矩上限（N·m）


def _joint_torque_limits():
    return np.r_[np.full(10, TORQUE_LIMIT), np.full(6, ARM_TORQUE_LIMIT)]


def _current_map():
    """16 维关节力矩 -> 电机电流的线性映射（腿用 BEAR 变换/0.35，臂按同量纲保守估计）。"""
    from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
    m = np.zeros((16, 16))
    m[0:5, 0:5] = BEAR_TO_JOINT_RIGHT.T / 0.35
    m[5:10, 5:10] = BEAR_TO_JOINT_LEFT.T / 0.35
    m[10:16, 10:16] = np.eye(6) / 0.35
    return m


def _enforce_limits(command):
    """按实机口径再做一次限幅：关节力矩 + 电机电流。

    低层 QP 内部用的是 `motor_map @ dyn`（BEAR_TO_JOINT 矩阵左乘），而资格判定
    用的是 `torque @ BEAR_TO_JOINT`（右乘，即转置方向）。矩阵不对称，两者的聚合
    量不同，只靠 QP 内部限幅会让实测电流峰值越界。这里统一到判定口径。
    """
    command = np.asarray(command, dtype=float).copy()
    command[:10] = np.clip(command[:10], -TORQUE_LIMIT, TORQUE_LIMIT)
    command[10:] = np.clip(command[10:], -ARM_TORQUE_LIMIT, ARM_TORQUE_LIMIT)
    peak = float(np.abs(motor_current_from_joint_torque(command[:10])).max())
    if peak > CURRENT_LIMIT:
        command[:10] *= CURRENT_LIMIT / peak
    return command


class FlightAttitudeController(FlightController):
    """腾空段：浮动基逆动力学 + 躯干姿态任务（论文 Eq. 24-25 同构）。

    与 `flight_wbc.FlightController` 的差别只在于把硬编码参数开放出来：
    原实现的姿态权重 5000、姿态增益 100/20 与 0.08 s 关节限位外推在弹道腾空
    （关节速度 20~26 rad/s、限位余量很小）下会让内点法 QP 直接不可行。
    这里仍然坚持「不可行就报错」，不用上一帧的解兜底。
    """

    def __init__(self, reference, *, attitude_weight=800., attitude_kp=40.,
                 attitude_kd=10., joint_weight=1., knee_weight=3.,
                 horizon=0.0):
        super().__init__(reference, solver_backend='clarabel')
        self.attitude_w = float(attitude_weight)
        self.attitude_kp = float(attitude_kp)
        self.attitude_kd = float(attitude_kd)
        self.joint_weight = float(joint_weight)
        self.knee_weight = float(knee_weight)
        self.horizon = float(horizon)

    def command_flight(self, state, target, vref=None):
        """腾空段浮动基逆动力学。

        `vref` 是 16 维的关节参考速度（None = 关节速度目标为 0）。必须给：
        关节任务写成 `100*(q_ref-q) - 20*(v-v_ref)`。若把速度项写成 `-20*v`，
        推蹬末段腿的相对角速度（~7 rad/s）会被硬压到零，腿带着的角动量
        （起飞时 Ly≈+0.5 kg·m²/s）只能倒给躯干 -> 腾空前翻。
        """
        m, d = self.model, self.data
        if vref is None:
            vref = np.zeros(16)
        q = self.q0.copy()
        q[:3] = state['base_pos']
        q[3:7] = np.r_[state['base_quat'][1:], state['base_quat'][0]]
        R = pin.Quaternion(q[3:7]).matrix()
        v = np.zeros(m.nv)
        v[:3] = R.T @ state['base_vel']
        v[3:6] = R.T @ state['base_ang']
        desired = np.zeros(m.nv)
        weights = np.full(m.nv, .01)
        weights[:3] = 0.
        weights[3:6] = self.attitude_w
        desired[3:6] = self.attitude_kp * pin.log3(R.T) - self.attitude_kd * v[3:6]
        bounds = np.full(m.nv, 10.5)
        bounds[:6] = 0.
        motor_map = np.zeros((10, m.nv))
        for iq, iv, slot in self.mapping:
            q[iq] = state['dof_pos'][6 + slot]
            v[iv] = state['dof_vel'][6 + slot]
            desired[iv] = 100 * (target[slot] - q[iq]) - 20 * (v[iv] - vref[slot])
            weights[iv] = self.knee_weight if slot in (3, 8) else self.joint_weight
            if slot >= 10:
                bounds[iv] = 1.
                weights[iv] = .1
            else:
                start = 0 if slot < 5 else 5
                transform = (BEAR_TO_JOINT_RIGHT if slot < 5
                             else BEAR_TO_JOINT_LEFT)
                motor_map[start:start + 5, iv] = transform.T[:, slot - start]
        pin.computeAllTerms(m, d, q, v)
        M = np.triu(d.M) + np.triu(d.M, 1).T
        for _, iv, slot in self.mapping:
            if slot < 10:
                M[iv, iv] += .00182
        bias = d.nle.copy()
        A = np.r_[M, motor_map @ M]
        lower = np.r_[-bounds - bias, -10.4965 - motor_map @ bias]
        upper = np.r_[bounds - bias, 10.4965 - motor_map @ bias]
        if self.horizon > 0.0:
            for iq, iv, slot in self.mapping:
                row = np.zeros((1, m.nv))
                row[0, iv] = 1.
                lo = 2 * (m.lowerPositionLimit[iq] + .01 - q[iq]
                          - self.horizon * v[iv]) / self.horizon ** 2
                hi = 2 * (m.upperPositionLimit[iq] - .01 - q[iq]
                          - self.horizon * v[iv]) / self.horizon ** 2
                A = np.r_[A, row]
                lower = np.r_[lower, lo]
                upper = np.r_[upper, hi]
        x = solve_interior(np.diag(2 * weights), -2 * weights * desired,
                           A, lower, upper)
        residual = max(float(np.max(lower - A @ x)), float(np.max(A @ x - upper)))
        if residual > .001:
            raise RuntimeError(f'flight dynamics residual {residual}')
        torque = M @ x + bias
        command = np.empty(16)
        for _, iv, slot in self.mapping:
            command[slot] = torque[iv]
        self.debug = dict(qdd=x.tolist(),
                          predicted_body_angular_acc=x[3:6].tolist(),
                          constraint_residual=residual)
        return command


class FlightPlan:
    """腾空段的落脚预测与脚位时序（论文 Sec. IV 的落脚启发式）。

    起飞瞬间用**实测质心速度**做弹道外推（基座速度被躯干自转污染，不能直接用），
    得到触地时刻的基座位姿，再换算成双脚踝原点的名义落点；腾空期间脚位从起跳位
    平滑插值到落点，中间叠一条 sin^2 的收腿（tuck）弧线避免腿伸直到 IK 奇异，
    最后由论文 Eq. 18-22 的动量反馈对落点做在线修正。
    """

    def __init__(self, ref, spec, design, platform, com, vcom, foot0,
                 base=None, lift=0.06, gravity=9.81):
        self.platform = platform
        self.gravity = gravity
        self.lift = lift
        self.foot0 = np.asarray(foot0, dtype=float).copy()
        phases = list(ref['phase'])
        land_i = [i for i, p in enumerate(phases) if p == jt.PHASE_LAND]
        i0 = land_i[0] if land_i else 0
        com_ref = np.asarray(ref['com'], dtype=float)
        base_ref = np.asarray(ref['base'], dtype=float)
        self.com0 = np.asarray(com, dtype=float).copy()
        self.vcom0 = np.asarray(vcom, dtype=float).copy()
        # 「基座 - 质心」偏置：弹道外推用质心，转成基座时要加回来。
        # 优先用起飞瞬间的实测值；参考轨迹的偏置取自触地帧，几厘米的差异会
        # 让弹道外推的飞行时间和落点整体偏移。
        if base is not None:
            self.offset = np.asarray(base, dtype=float) - self.com0
        else:
            self.offset = base_ref[i0] - com_ref[i0]
        # 触地时的**基座**高度 = 平台顶面 + 触地腿伸展高度（基座量纲）
        self.z_land = platform.top + design['landing_height']
        self.duration = max(self._landing_time(), 0.05)
        self.base_land = self._base_at(self.duration)
        ankle_x = self.base_land[0] + bx.HIP_X
        self.nominal = np.array([[ankle_x, -bx.FOOT_Y, platform.top + bx.SOLE],
                                 [ankle_x, bx.FOOT_Y, platform.top + bx.SOLE]])
        # 起跳构型下脚相对基座的偏置：腾空期保持不变，保证腿长始终可达
        self.off0 = self.foot0 - (self.com0 + self.offset)

    def _com_at(self, dt):
        t = np.asarray(dt, dtype=float)
        return self.com0 + self.vcom0 * t + np.array([0., 0., -0.5 * self.gravity]) * t ** 2

    def _base_at(self, dt):
        return self._com_at(dt) + self.offset

    def _landing_time(self):
        """基座 z 落回触地高度（下降沿）所需的飞行时间。"""
        z0 = self.com0[2] + self.offset[2]
        vz = self.vcom0[2]
        target = self.z_land
        disc = vz * vz + 2.0 * self.gravity * (target - z0)
        if disc <= 0.0:
            return 0.05
        return (vz + np.sqrt(disc)) / self.gravity

    def foot_target(self, u, corrected, tuck=None):
        """腾空期的双脚踝原点世界目标（锚定在弹道基座上）。

        `u` 是归一化飞行时间（0 = 起跳，1 = 触地），`corrected` 是论文 Eq. 18-22
        动量反馈修正后的落点。

        目标锚在**弹道基座**而不是世界固定点：腾空时真实基座在 0.4~0.55 m 高处，
        若把脚目标按世界坐标从起跳位插值到落点，腿的伸出量会超出可达范围
        （IK 退化到完全伸直），关节参考随即发散，躯干被腿部反作用力矩掀翻。
        锚定基座后，腾空期间腿相对躯干的构型基本不变（整体近似刚体，角动量
        守恒 -> 姿态自稳），落地前再平滑过渡到（动量修正后的）落点。

        `tuck` 非空时启用「先收腿、再伸腿」三段脚位，`tuck = (back, up, u1, u2)`：
          * 0    ~ u1：脚相对基座向后（-x）并抬起（+z），膝折叠；
          * u1   ~ u2：保持收腿姿态；
          * u2   ~ 1  ：伸腿去够（动量修正后的）落点。
        物理依据：起飞瞬间系统自带低头方向（+y）角动量，腾空段角动量守恒 ->
        躯干以 ~5 rad/s 前翻。腿向后收时髋对腿施加低头方向的力矩，腿对躯干的
        反作用力矩是抬头方向，可把这段角动量从躯干转移到腿上，先稳住躯干再伸腿。
        一路向前伸腿等于把角动量继续推给躯干，前翻更快。
        """
        u = float(np.clip(u, 0.0, 1.0))
        base = self._base_at(u * self.duration)
        land_off = np.asarray(corrected, dtype=float) - self.base_land
        if tuck is not None:
            back, up, u1, u2 = tuck
            delta = np.array([[-back, 0.0, up], [-back, 0.0, up]])
            if u <= u1:
                off = self.off0 + delta * bx.smooth(u / max(u1, 1e-6))
            elif u <= u2:
                off = self.off0 + delta
            else:
                s = bx.smooth((u - u2) / max(1.0 - u2, 1e-6))
                off = (self.off0 + delta) + (land_off - self.off0 - delta) * s
        else:
            s = u * u * (3.0 - 2.0 * u)
            off = self.off0 + (land_off - self.off0) * s
        # 收腿：中途把脚抬起来，给腿留出余量
        off[:, 2] += self.lift * np.sin(np.pi * u) ** 2
        return base + off


def _platform_geom_range(scene):
    """平台箱体的 global geom 区间（用于区分「地面接触」与「平台接触」）。"""
    box = scene.boxes[0]
    return int(getattr(box, 'geom_start', -1)), int(getattr(box, 'geom_end', -1))


def _surface_forces(scene, plat_range):
    """分别统计地面与平台顶面的法向力（按踝 link 归属左右脚）。

    Genesis 的接触对里，地面是 geom 0，平台是另一个 geom；机器人自身 geom 由
    `scene.geom_link` 标识。返回 (ground_fz[2], platform_fz[2])。
    """
    ground = np.zeros(2)
    plat = np.zeros(2)
    contacts = scene.get_contacts()
    if contacts is None:
        return ground, plat
    lo, hi = plat_range
    for i, (ga, gb) in enumerate(zip(contacts['geom_a'], contacts['geom_b'])):
        ga, gb = int(ga), int(gb)
        robot_geom = force = None
        surface = None
        if ga in scene.geom_link:
            if gb == 0:
                robot_geom, force, surface = ga, contacts['force_a'][i], 'ground'
            elif lo <= gb < hi:
                robot_geom, force, surface = ga, contacts['force_a'][i], 'platform'
        elif gb in scene.geom_link:
            if ga == 0:
                robot_geom, force, surface = gb, contacts['force_b'][i], 'ground'
            elif lo <= ga < hi:
                robot_geom, force, surface = gb, contacts['force_b'][i], 'platform'
        if robot_geom is None:
            continue
        name = scene.geom_link[robot_geom]
        if name not in be.ANKLE_LINKS:
            continue
        fz = abs(float(force[2]))
        idx = be.ANKLE_LINKS.index(name)
        if surface == 'platform':
            plat[idx] += fz
        else:
            ground[idx] += fz
    return ground, plat


def _platform_side_contact(scene, plat_range):
    """小腿/膝部是否碰到了平台立面（非踝部 geom 的平台接触）。"""
    lo, hi = plat_range
    contacts = scene.get_contacts()
    if contacts is None:
        return False
    for i, (ga, gb) in enumerate(zip(contacts['geom_a'], contacts['geom_b'])):
        ga, gb = int(ga), int(gb)
        if ga in scene.geom_link and lo <= gb < hi:
            if scene.geom_link[ga] not in be.ANKLE_LINKS:
                return True
        if gb in scene.geom_link and lo <= ga < hi:
            if scene.geom_link[gb] not in be.ANKLE_LINKS:
                return True
    return False


def _flight_qref(state, feet_world, row):
    """按目标脚位反解 16 维关节角（论文 Eq. 23 的 q_ref）。

    脚位在世界系给出；先转到躯干系再做平面 IK，踝关节角再减去躯干俯仰角，
    这样落地时脚掌与平台顶面保持水平。
    """
    R = be.quat_to_mat(state['base_quat'])
    pitch = float(np.arctan2(R[0, 2], R[2, 2]))
    out = row.copy()
    for k, (offset, y) in enumerate(((6, -bx.FOOT_Y), (11, bx.FOOT_Y))):
        target = np.asarray(feet_world[k], dtype=float)
        local = R.T @ (target - state['base_pos'])
        hip, knee, ankle = bx.ik(local[0] - bx.HIP_X, local[2] - bx.HIP_Z)
        out[offset:offset + 5] = [0., hip, 0., knee, ankle - pitch]
    return out[6:]


def _pd_hold(state, q_ref, kp=200., kd=12.):
    """低层 QP 不可行时的兜底：关节 PD 保持（力矩限幅）。"""
    q = np.asarray(state['dof_pos'][6:], dtype=float)
    dq = np.asarray(state['dof_vel'][6:], dtype=float)
    gains = np.r_[np.full(10, kp), np.full(6, 20.)]
    damp = np.r_[np.full(10, kd), np.full(6, 2.5)]
    tau = gains * (np.asarray(q_ref) - q) - damp * dq
    return np.clip(tau, -TORQUE_LIMIT, ARM_TORQUE_LIMIT)


def _landing_gains(args):
    """论文 Eq. 18-22 的动量反馈增益（符号靠实机标定，这里取保守小增益）。"""
    return jump_core.LandingGains(linear_x=args.gain_linear_x,
                                  linear_y=args.gain_linear_y,
                                  angular_pitch=args.gain_angular_pitch,
                                  angular_roll=args.gain_angular_roll,
                                  widen_y=args.gain_widen_y)


def _run_attempt(scene, kin, spec, ref, platform, args, recorder, tag):
    """跑一次跳跃尝试（论文四阶段状态机），返回该次尝试的指标。"""
    design = ref['design']
    dt = 0.005
    plat_range = _platform_geom_range(scene)
    takeoff_ankle_x = spec.takeoff_ankle_x
    landing_x = spec.landing_ankle_x
    ankle_z_plat = platform.top + bx.SOLE

    # ---- 初始（蓄力）构型：与离线参考同一 FK，质心 x 与踝原点的偏置一致 ----
    com0_x = takeoff_ankle_x + design['stance_com_offset']
    base_x0, com0, row0 = jt._fk_state(kin, spec.crouch_height, takeoff_ankle_x,
                                       0.0, com0_x)
    scene.reset_robot(row0[2], row0[6:], row0[0], row0[1])

    # ---- 平台站姿（落地后的目标）----
    base_x_rest = kin.solve_base_x(landing_x + spec.landing_stance_offset,
                                   platform.top + spec.crouch_height,
                                   landing_x, ankle_z_plat)
    land_row = kin.row(base_x_rest, platform.top + spec.crouch_height,
                       landing_x, ankle_z_plat)

    push_ctl = SupportController(row0, com_weight=3000., swing_weight=100.,
                                 attitude_weight=args.push_attitude_weight,
                                 solver_backend='clarabel')
    # 推蹬段的质心约束形式：硬等式会把姿态调节的余量全部吃掉，
    # 软约束（权重可调）允许低层在质心跟踪与躯干姿态之间分配力矩预算。
    push_ctl.hard_com = bool(args.push_hard_com)
    push_ctl.com_kp = np.full(3, args.push_com_kp)
    push_ctl.com_kd = np.full(3, args.push_com_kd)
    # 软质心下按轴分配跟踪预算：增大 x 轴权重可在放开质心硬约束后保住水平速度
    push_ctl.com_axis_weight = np.array([args.push_com_axis_x, 1.0, 1.0])
    push_ctl.attitude_kp = args.push_attitude_kp
    push_ctl.attitude_kd = args.push_attitude_kd
    # 质心角动量目标：推蹬段把躯干自转压住（纯质心硬约束会让姿态被牺牲掉）
    push_ctl.momentum_weight = args.push_momentum_weight
    # 质心角动量目标：推蹬期靠地面反作用力矩主动抵消「低头方向」角动量。
    # 起飞时 L_y≈+0.6 kg·m²/s（低头方向），腾空段守恒 -> 躯干以 5 rad/s 前翻。
    # 把目标设为 0 相当于让脚掌前端下压（抬头力矩），把这段角动量在离地前抵消掉。
    push_ctl.momentum_target = np.array([0.0, args.push_momentum_target_y, 0.0])
    # 弹道推蹬下腿伸展速度 20~26 rad/s，低层的 0.1 s 关节限位外推不成立，
    # 改用参考轨迹自身的关节限位余量作硬判据（离线阶段① 已算）。
    push_ctl.limit_horizon = 0.0
    land_ctl = SupportController(land_row, com_weight=3000., swing_weight=100.,
                                 attitude_weight=100., solver_backend='clarabel')
    land_ctl.hard_com = False
    land_ctl.limit_horizon = 0.0
    # 腾空段：浮动基逆动力学 + 躯干姿态任务（纯关节 PD 无法抑制躯干自转）
    flight_ctl = FlightAttitudeController(
        row0, attitude_weight=args.flight_attitude_weight,
        attitude_kp=args.flight_wbc_kp, attitude_kd=args.flight_wbc_kd,
        joint_weight=args.flight_joint_weight,
        knee_weight=args.flight_knee_weight, horizon=args.flight_horizon)
    feet_push = np.array([p.translation.copy() for p in push_ctl.feet0])
    feet_land = np.array([p.translation.copy() for p in land_ctl.feet0])

    # ---- 参考轨迹索引 ----
    phases = list(ref['phase'])
    push_i = [i for i, p in enumerate(phases) if p == jt.PHASE_PUSH]
    land_i = [i for i, p in enumerate(phases) if p == jt.PHASE_LAND]
    com_ref = np.asarray(ref['com'])
    vel_ref = np.asarray(ref['com_vel'])
    acc_ref = np.asarray(ref['com_acc'])
    base_ref = np.asarray(ref['base'])
    pitch_ref = np.asarray(ref.get('base_pitch_ref', [0.0] * len(phases)))
    n_push, n_land = len(push_i), len(land_i)
    t_push0 = spec.prep_time
    t_push_ref = ref['t'][push_i[-1]] - ref['t'][push_i[0]]

    # ---- 论文②的落脚修正（Eq. 18-22）----
    nominal = np.array([[landing_x, -bx.FOOT_Y, ankle_z_plat],
                        [landing_x, bx.FOOT_Y, ankle_z_plat]])
    bounds_lo = np.asarray(ref['landing_bounds']['lower'], dtype=float)
    bounds_hi = np.asarray(ref['landing_bounds']['upper'], dtype=float)
    min_width = float(ref['landing_bounds']['minimum_width'])
    gains = _landing_gains(args)
    current_map = _current_map()
    kp_flight = np.r_[np.full(10, args.flight_kp), np.full(6, 8.)]
    kd_flight = np.r_[np.full(10, args.flight_kd), np.full(6, 0.4)]
    torque_limits = _joint_torque_limits()

    phase = 'prepare'
    stop = 'duration_complete'
    takeoff_t = touchdown_t = None
    anchor = np.zeros(3)
    land_anchor = np.zeros(3)
    last_feet_target = nominal.copy()
    peak_torque = peak_current = 0.0
    apex = 0.0
    min_up = 1.0
    n_wbc_fail = 0
    fail_reasons = []
    n_correction_rejected = 0
    n_flight_fail = 0
    plan = None
    cs_last = None
    q_ref_prev = None
    q_ref_prev_t = 0.0
    takeoff_pitch = takeoff_pitch_rate = None
    takeoff_vcom = None
    q_ref_log = None
    pd_scale = None
    ang_acc_log = None
    q_takeoff = row0[6:].copy()
    history = []

    for i in range(int(args.duration / dt)):
        t = i * dt
        state = scene.read_state()
        ground_fz, plat_fz = _surface_forces(scene, plat_range)
        feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
        R = be.quat_to_mat(state['base_quat'])
        up = float(R[2, 2])
        apex = max(apex, float(state['base_pos'][2]))
        min_up = min(min_up, up)

        # ---------- 阶段切换 ----------
        if phase == 'prepare' and t >= t_push0:
            phase = 'push'
            cs = centroidal_state(push_ctl, state)
            anchor = np.asarray(cs['com']) - com_ref[push_i[0]]
        if phase == 'push' and (np.min(feet[:, 2]) > 0.045
                                or (ground_fz.sum() < 1.0
                                    and state['base_vel'][2] > 0.5)):
            phase = 'flight'
            takeoff_t = t
            # 起飞瞬间用实测质心速度做弹道外推（基座速度被躯干自转污染）
            cs = centroidal_state(push_ctl, state)
            plan = FlightPlan(ref, spec, design, platform, cs['com'], cs['vcom'],
                              feet, base=state['base_pos'], lift=args.flight_lift)
            nominal = plan.nominal.copy()
            cs_last = cs
            takeoff_pitch = float(np.arctan2(R[0, 2], R[2, 2]))
            takeoff_pitch_rate = float(state['base_ang'][1])
            q_takeoff = np.asarray(state['dof_pos'][6:], dtype=float).copy()
            dq_takeoff = np.asarray(state['dof_vel'][6:], dtype=float).copy()
            takeoff_vcom = np.asarray(cs['vcom'], dtype=float).copy()
        if phase == 'flight' and plat_fz.sum() > args.touchdown_force:
            phase = 'landing'
            touchdown_t = t
            cs = centroidal_state(push_ctl, state)
            land_anchor = np.asarray(cs['com']) - com_ref[land_i[0]]
        if phase == 'flight' and ground_fz.sum() > args.touchdown_force:
            stop = 'missed_platform'
            fail_reasons.append('落地在平台之外的地面')
            if not getattr(args, 'record_full', False): break
        if (phase == 'flight' and state['base_pos'][2] < platform.top + 0.12
                and platform.x_front - 0.03 < float(np.mean(feet[:, 0])) < platform.x_back):
            stop = 'platform_edge_hit'
            fail_reasons.append('撞到平台立面')
            if not getattr(args, 'record_full', False): break

        # ---------- 阶段控制 ----------
        command = None
        try:
            if phase == 'prepare':
                com_t = np.asarray(com0, dtype=float).copy()
                command = push_ctl.command(state, com_t, feet_push, [0, 1])
            elif phase == 'push':
                k = min(int(round((t - t_push0) / dt)), n_push - 1)
                i_ref = push_i[k]
                # 论文 Sec.III：把解析算出的躯干反向 pitch 作为姿态目标，
                # 让腿部蹬伸的角动量被躯干反向旋转抵消，而不是靠接触力矩硬扛。
                attitude_ref = None
                if args.use_angular_comp:
                    p_ref = float(pitch_ref[i_ref])
                    cp, sp_ = math.cos(p_ref), math.sin(p_ref)
                    attitude_ref = np.array([[cp, 0.0, sp_],
                                             [0.0, 1.0, 0.0],
                                             [-sp_, 0.0, cp]])
                command = push_ctl.command(state, com_ref[i_ref] + anchor,
                                           feet_push, [0, 1],
                                           vel_ref[i_ref], acc_ref[i_ref],
                                           attitude_ref=attitude_ref)
                cs_last = centroidal_state(push_ctl, state)
                if t - t_push0 > t_push_ref + args.push_timeout:
                    stop = 'no_takeoff'
                    fail_reasons.append('推蹬超时未离地')
                    if not getattr(args, 'record_full', False): break
            elif phase == 'flight':
                cs = centroidal_state(push_ctl, state)
                cs_last = cs
                try:
                    last_feet_target = jump_core.landing_targets(
                        nominal, cs['linear_momentum'], cs['angular_momentum'],
                        gains, bounds_lo, bounds_hi, min_width)
                except ValueError:
                    # 饱和后双脚间距被破坏 -> 拒绝本帧修正，保持上次落点
                    n_correction_rejected += 1
                # 脚位随飞行时间从起跳位平滑走向（动量修正后的）落点，
                # 中途叠收腿弧线：固定追一个够不到的落点会把腿拉成伸直并掀翻躯干
                if args.flight_ref == 'hold':
                    # 锁住起跳构型：腿与躯干近似刚体，腾空期只靠角动量守恒保持姿态
                    q_ref = q_takeoff.copy()
                    dq_ref = np.zeros(16)
                    vref = dq_takeoff.copy()
                elif args.flight_ref == 'ballistic':
                    # 弹道续速：位置参考也按起飞关节速度继续走（限位内）。
                    # 物理依据：起飞时低头方向角动量 L_y 几乎全部锁在髋俯仰上
                    # (c_Ly(hip_pitch)=-0.0385/rad·s)，腾空段若把腿急刹住，
                    # 这部分角动量只能倒给躯干 -> 前翻 4~6 rad/s。
                    # 让腿继续按起飞速度伸展，角动量就继续留在腿上。
                    dt_b = t - takeoff_t
                    q_ref = q_takeoff + dq_takeoff * dt_b
                    q_ref[:10] = np.clip(q_ref[:10],
                                         LEG_LIMIT_LO + .02,
                                         LEG_LIMIT_HI - .02)
                    dq_ref = dq_takeoff.copy()
                    vref = dq_takeoff.copy()
                else:
                    u = (t - takeoff_t) / max(plan.duration, 1e-3)
                    tuck = None
                    if args.flight_ref == 'tuck':
                        tuck = (args.flight_tuck_back, args.flight_tuck_up,
                                args.flight_tuck_u1, args.flight_tuck_u2)
                    target_world = plan.foot_target(u, last_feet_target, tuck=tuck)
                    # 姿态反馈：躯干前倾时把脚目标往后拉，用腿的反作用把躯干拉回来
                    pitch = float(np.arctan2(R[0, 2], R[2, 2]))
                    pitch_rate = float(state['base_ang'][1])
                    target_world[:, 0] -= (args.flight_attitude_kp * pitch
                                           + args.flight_attitude_kd * pitch_rate)
                    q_ref = _flight_qref(state, target_world, row0)
                    # 速度参考用差分给出：纯位置 PD 在腾空段阻尼不足会把腿甩出去
                    if q_ref_prev is None:
                        dq_ref = np.zeros(16)
                    else:
                        dq_ref = (q_ref - q_ref_prev) / max(t - q_ref_prev_t, 1e-6)
                    q_ref_prev = q_ref.copy()
                    q_ref_prev_t = t
                    vref = dq_ref
                if args.flight_vref == 'zero':
                    vref = np.zeros(16)
                q_ref_log = np.asarray(q_ref, dtype=float).copy()
                command = None
                if args.flight_mode == 'wbc':
                    try:
                        command = flight_ctl.command_flight(state, q_ref, vref=vref)
                        ang_acc_log = flight_ctl.debug['predicted_body_angular_acc']
                    except RuntimeError as exc:
                        n_flight_fail += 1
                        fail_reasons.append(f'腾空WBC不可行:{exc}')
                        command = None
                if command is None:
                    pd = jump_core.flight_pd(state['dof_pos'][6:], state['dof_vel'][6:],
                                             q_ref, dq_ref, kp_flight, kd_flight,
                                             torque_limits, current_map,
                                             np.full(16, CURRENT_LIMIT))
                    command = pd['torque']
                    pd_scale = float(pd['scale'])
            else:
                k = min(int(round((t - touchdown_t) / dt)), n_land - 1)
                i_ref = land_i[k]
                command = land_ctl.command(state, com_ref[i_ref] + land_anchor,
                                           feet_land, [0, 1],
                                           vel_ref[i_ref], acc_ref[i_ref])
        except RuntimeError as exc:
            n_wbc_fail += 1
            fail_reasons.append(f'低层QP不可行:{exc}')
            q_hold = row0[6:].copy()
            if phase in ('landing',):
                q_hold = land_row[6:].copy()
            elif phase == 'push':
                b = base_ref[min(push_i[0] + int(round((t - t_push0) / dt)),
                                 len(base_ref) - 1)]
                q_hold = kin.row(b[0], b[2], takeoff_ankle_x, bx.SOLE)[6:]
            command = _pd_hold(state, q_hold)
            if n_wbc_fail > args.max_qp_failures:
                stop = 'wbc_infeasible'
                if not getattr(args, 'record_full', False): break

        # 统一按实机口径限幅（关节力矩 + 电机电流）
        command = _enforce_limits(command)

        # ---------- 执行 ----------
        scene.robot.control_dofs_force(command, dofs_idx_local=np.arange(6, 22))
        actual = np.zeros(22)
        for _ in range(args.substeps):
            scene.step()
            actual = be.to_np(scene.robot.get_dofs_control_force())
            peak_torque = max(peak_torque, float(np.abs(actual[6:16]).max()))
            peak_current = max(peak_current, float(np.abs(
                motor_current_from_joint_torque(actual[6:16])).max()))
            if recorder is not None:
                recorder.physics_step(t, actual, int(plat_fz.sum() > 0))
        if recorder is not None:
            # 记录契约：观测 50 Hz（每 4 个控制步一次），动作 200 Hz；
            # 4 个动作凑齐才落一行，视频按 25 Hz 抽帧。
            if i % 4 == 0:
                recorder.observation(t, state, phase)
            recorder.action(command, actual)

        if i % 4 == 0:
            history.append(dict(t=t, phase=phase,
                                base=state['base_pos'].tolist(),
                                quat=state['base_quat'].tolist(),
                                velocity=state['base_vel'].tolist(),
                                feet=feet.tolist(),
                                ground_fz=ground_fz.tolist(),
                                platform_fz=plat_fz.tolist(),
                                com=(None if cs_last is None else cs_last['com'].tolist()),
                                vcom=(None if cs_last is None else cs_last['vcom'].tolist()),
                                angular_momentum=(None if cs_last is None
                                                  else cs_last['angular_momentum'].tolist()),
                                omega=(None if cs_last is None
                                       else cs_last['omega'].tolist()),
                                Igy=(None if cs_last is None else cs_last['Igy']),
                                q=state['dof_pos'][6:].tolist(),
                                dq=state['dof_vel'][6:].tolist(),
                                q_ref=(None if q_ref_log is None else q_ref_log.tolist()),
                                pd_scale=pd_scale,
                                ang_acc=(None if ang_acc_log is None
                                         else np.asarray(ang_acc_log).tolist()),
                                command=np.asarray(command).tolist()))

        end = scene.read_state()
        if end['base_pos'][2] < 0.16 or up < 0.5:
            stop = 'loss_of_balance'
            fail_reasons.append('失衡/跌倒')
            if not getattr(args, 'record_full', False): break

    final = scene.read_state()
    feet_final = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
    soles = [float(f[2] - bx.SOLE) for f in feet_final]
    lo, hi = platform.ankle_x_window()
    up_final = float(be.quat_to_mat(final['base_quat'])[2, 2])
    com_final = centroidal_state(land_ctl, final)
    v_com = float(np.linalg.norm(com_final['vcom']))
    hold_time = (float(args.duration) - touchdown_t) if touchdown_t is not None else 0.0
    checks = {
        'feet_on_platform_top': bool(all(abs(s - platform.top) <= 0.006 for s in soles)),
        'landing_inside_platform': bool(all(lo - 1e-3 <= f[0] <= hi + 1e-3
                                           for f in feet_final)),
        'feet_separation': bool(abs(feet_final[1][1] - feet_final[0][1]) >= 0.12),
        'platform_not_moved': bool(np.linalg.norm(
            scene.box_pos(scene.boxes[0]) - np.asarray(platform.pos)) < 1e-3),
        'torque_within_limit': bool(peak_torque <= TORQUE_LIMIT + 1e-6),
        'current_within_limit': bool(peak_current <= CURRENT_LIMIT + 1e-3),
        'stood_stable': bool(touchdown_t is not None and hold_time >= 1.0
                             and v_com < 0.1 and up_final > float(np.cos(np.deg2rad(2.0)))),
        'no_shin_contact': bool(not _platform_side_contact(scene, plat_range)),
    }
    result = dict(
        tag=tag,
        landing_gap=spec.landing_gap,
        takeoff_ankle_x=takeoff_ankle_x,
        landing_ankle_x=landing_x,
        stop=stop,
        fail_reasons=fail_reasons,
        phase_reached=phase,
        takeoff_time=takeoff_t,
        touchdown_time=touchdown_t,
        hold_seconds=hold_time,
        apex_base_z=apex,
        min_upright=min_up,
        peak_torque_nm=peak_torque,
        peak_current_a=peak_current,
        final_feet=feet_final.tolist(),
        final_soles_z=soles,
        final_base=final['base_pos'].tolist(),
        final_com_velocity=v_com,
        n_wbc_failures=n_wbc_fail,
        n_flight_wbc_failures=n_flight_fail,
        n_landing_correction_rejected=n_correction_rejected,
        predicted_landing_ankle_x=(None if plan is None else float(plan.nominal[0, 0])),
        predicted_flight_duration=(None if plan is None else float(plan.duration)),
        takeoff_pitch_deg=(None if takeoff_pitch is None else float(np.degrees(takeoff_pitch))),
        takeoff_pitch_rate_rad_s=(None if takeoff_pitch_rate is None
                                  else float(takeoff_pitch_rate)),
        takeoff_vcom=(None if takeoff_vcom is None else takeoff_vcom.tolist()),
        design={k: design[k] for k in ('takeoff_height', 'landing_height',
                                       'push_accel_z', 'stance_com_offset',
                                       'vx', 'vz', 't_push', 't_flight', 't_land')},
        checks=checks,
        candidate_screen_passed=bool(all(checks.values())),
        autonomous_success=False,
        history=history,
    )
    return result


def run_jump(args):
    """扫一组「平台间隙」，每次尝试都录视频/HDF5/指标（成功失败都录）。"""
    from crossing_recorder import CrossingRecorder
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    kin = jt.Kinematics()
    platform = Platform(cx=args.platform_cx, top=args.platform_h,
                        depth=args.platform_depth, width=args.platform_width)
    scene = make_scene(platform, backend=args.backend, camera=True)
    scene.set_friction(args.foot_friction)
    scene.set_gains(np.zeros(22), np.zeros(22))
    bounds = np.r_[np.zeros(6), np.full(10, TORQUE_LIMIT), np.ones(6)]
    scene.robot.set_dofs_force_range(-bounds, bounds)
    if scene.camera is not None:
        try:
            scene.camera.set_pos((1.05, -1.15, 0.52))
            scene.camera.set_lookat((0.12, 0.0, 0.22))
        except Exception:
            pass

    results = []
    for index, gap in enumerate(args.gaps):
        # 平台位置固定，通过改变起跳位置来改变「脚尖到平台前沿」的间隙
        takeoff_ankle_x = platform.x_front - bx.TOE - gap
        spec = jt.JumpSpec(platform_top=platform.top,
                           platform_depth=platform.depth,
                           platform_width=platform.width,
                           takeoff_ankle_x=takeoff_ankle_x,
                           landing_gap=gap,
                           crouch_height=args.crouch_height)
        overrides = {}
        if args.scan_push_accels:
            overrides['scan_push_accels'] = tuple(args.scan_push_accels)
        if args.scan_stance_offsets:
            overrides['scan_stance_offsets'] = tuple(args.scan_stance_offsets)
        if args.scan_takeoff_heights:
            overrides['scan_takeoff_heights'] = tuple(args.scan_takeoff_heights)
        if args.scan_landing_heights:
            overrides['scan_landing_heights'] = tuple(args.scan_landing_heights)
        if overrides:
            spec = replace(spec, **overrides)
        row0 = kin.row(0.0, spec.crouch_height, spec.takeoff_ankle_x, bx.SOLE)
        poly = jt.sole_polygon(kin, row0)
        poly_rel = dict(x_lo=poly['x_lo'] - spec.takeoff_ankle_x,
                        x_hi=poly['x_hi'] - spec.takeoff_ankle_x,
                        y_lo=poly['y_lo'], y_hi=poly['y_hi'])
        design = jt.plan_design(spec, kin, jt.DesignSpace(kin, spec), poly_rel,
                                wbc=not args.no_wbc_screen,
                                wbc_top_k=args.wbc_top_k)
        if design is None:
            results.append(dict(landing_gap=gap, stop='no_design',
                                candidate_screen_passed=False))
            print(f'[gap={gap:.3f}] 离线阶段①：无可行设计', flush=True)
            continue
        ref = jt.build_reference(spec, kin, design,
                                 angular_gain=(args.angular_comp_gain
                                               if args.use_angular_comp else 0.0))
        recorder = CrossingRecorder(out, index, scene, scene.boxes[0])
        result = _run_attempt(scene, kin, spec, ref, platform, args, recorder,
                              tag=f'gap{gap:.3f}')
        recorder.finish(result)
        results.append(result)
        print(f'[gap={gap:.3f}] stop={result["stop"]} '
              f'takeoff={result["takeoff_time"]} touchdown={result["touchdown_time"]} '
              f'apex={result["apex_base_z"]:.3f} tau={result["peak_torque_nm"]:.2f} '
              f'I={result["peak_current_a"]:.1f} '
              f'takeoff_pitch={result["takeoff_pitch_deg"]} '
              f'pitch_rate={result["takeoff_pitch_rate_rad_s"]} '
              f'vcom={result["takeoff_vcom"]} '
              f'design={ {k: round(float(v), 4) for k, v in result["design"].items()} } '
              f'checks={ {k: v for k, v in result["checks"].items() if not v} }', flush=True)

    metrics = dict(
        platform=asdict(platform),
        platform_x_window=list(platform.ankle_x_window()),
        attempts=results,
        n_attempts=len(results),
        n_passed=sum(1 for r in results if r.get('candidate_screen_passed')),
        autonomous_success=False,
        note=('仿真正确不等于实物可执行；autonomous_success 恒为 False。'
              '所有尝试均为实验记录，成功/失败都保留视频与 HDF5。'),
    )
    (out / 'metrics.json').write_text(json_dump(metrics, indent=2))
    print(json_dump({k: v for k, v in metrics.items() if k != 'attempts'}, indent=2))
    return 0


def build_parser():
    """构造命令行解析器（供 CLI 与外部扫描脚本共用同一套默认值）。"""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('static', 'jump'), default='static')
    p.add_argument('--platform-cx', type=float, default=0.15)
    p.add_argument('--platform-h', type=float, default=0.05)
    p.add_argument('--platform-depth', type=float, default=0.15)
    p.add_argument('--platform-width', type=float, default=0.30)
    p.add_argument('--ankle-x', type=float, default=0.14)
    p.add_argument('--stand-height', type=float, default=H_CROUCH)
    p.add_argument('--duration', type=float, default=1.5)
    p.add_argument('--substeps', type=int, default=10)
    p.add_argument('--backend', choices=('cpu', 'gpu'), default='gpu')
    p.add_argument('--camera', action='store_true')
    p.add_argument('--json')
    # ---- jump 模式 ----
    p.add_argument('--out', type=Path, default=None, help='jump 模式的产出目录')
    p.add_argument('--gaps', type=float, nargs='*',
                   default=[0.0, 0.02, 0.04, 0.05, 0.08, 0.12],
                   help='脚尖到平台前沿的间隙扫描（m）')
    p.add_argument('--crouch-height', type=float, default=H_CROUCH)
    p.add_argument('--foot-friction', type=float, default=1.0)
    p.add_argument('--release-height', type=float, default=0.43,
                   help='推蹬段基座高度超过该值即判定离地')
    p.add_argument('--touchdown-force', type=float, default=4.0,
                   help='平台法向力超过该值判定触地（N）')
    p.add_argument('--push-timeout', type=float, default=0.20,
                   help='推蹬超时（s）')
    p.add_argument('--max-qp-failures', type=int, default=40)
    p.add_argument('--record-full', action='store_true',
                   help='事故后不提前中止，继续仿真到 duration 结束（仅用于录制完整演示视频；事故仍如实记录）')
    p.add_argument('--flight-kp', type=float, default=65.0)
    p.add_argument('--flight-kd', type=float, default=1.2)
    p.add_argument('--flight-mode', choices=('pd', 'wbc', 'hold'), default='pd',
                   help='腾空段控制律：pd=论文 Eq.23 关节 PD；wbc=浮动基逆动力学+姿态任务；'
                        'hold=锁住起跳构型（腿躯干近似刚体，用于诊断）')
    p.add_argument('--flight-ref', choices=('traj', 'hold', 'tuck', 'ballistic'), default='traj',
                   help='腾空段关节参考来源：traj=按弹道脚位 IK 反解；'
                        'hold=锁住起跳构型（整体近似刚体，角动量守恒保姿态）；'
                        'tuck=先收腿卸掉躯干角动量、再伸腿够平台')
    p.add_argument('--flight-tuck-back', type=float, default=0.06,
                   help='tuck 模式收腿时脚相对基座的后移量（m）')
    p.add_argument('--flight-tuck-up', type=float, default=0.08,
                   help='tuck 模式收腿时脚相对基座的抬升量（m）')
    p.add_argument('--flight-tuck-u1', type=float, default=0.25,
                   help='tuck 模式收腿完成的归一化飞行时刻')
    p.add_argument('--flight-tuck-u2', type=float, default=0.55,
                   help='tuck 模式开始伸腿的归一化飞行时刻')
    p.add_argument('--flight-vref', choices=('track', 'zero'), default='track',
                   help='腾空 WBC 关节速度参考：track=跟踪参考速度（保持腿在推蹬'
                        '末段的相对角速度，避免角动量倒给躯干）；zero=速度目标为 0')
    p.add_argument('--flight-attitude-weight', type=float, default=800.0,
                   help='腾空 WBC 躯干姿态任务权重')
    p.add_argument('--flight-wbc-kp', type=float, default=40.0,
                   help='腾空 WBC 躯干姿态比例增益（rad/s^2 per rad）')
    p.add_argument('--flight-wbc-kd', type=float, default=10.0,
                   help='腾空 WBC 躯干姿态阻尼增益（1/s）')
    p.add_argument('--flight-joint-weight', type=float, default=1.0,
                   help='腾空 WBC 关节跟踪任务权重')
    p.add_argument('--flight-knee-weight', type=float, default=3.0,
                   help='腾空 WBC 膝/踝关节跟踪任务权重')
    p.add_argument('--flight-horizon', type=float, default=0.0,
                   help='腾空 WBC 关节限位外推时长（s），0 = 不外推')
    p.add_argument('--flight-lift', type=float, default=0.06,
                   help='腾空段收腿弧线的最大抬脚高度（m）')
    p.add_argument('--flight-attitude-kp', type=float, default=0.0,
                   help='腾空段脚位姿态反馈比例增益（m/rad）')
    p.add_argument('--flight-attitude-kd', type=float, default=0.0,
                   help='腾空段脚位姿态反馈微分增益（m/(rad/s)）')
    p.add_argument('--push-attitude-weight', type=float, default=100.0,
                   help='推蹬段姿态任务权重')
    p.add_argument('--push-momentum-weight', type=float, default=0.0,
                   help='推蹬段质心角动量跟踪权重（0 = 关闭该任务）')
    p.add_argument('--push-momentum-target-y', type=float, default=0.0,
                   help='推蹬段质心角动量目标（机体系 y 分量）：0 = 离地前抵消低头角动量')
    p.add_argument('--push-hard-com', type=int, default=1,
                   help='推蹬段质心加速度是否用硬等式约束（0=软约束，姿态可优先）')
    p.add_argument('--push-com-kp', type=float, default=100.0,
                   help='推蹬段质心位置反馈比例增益')
    p.add_argument('--push-com-kd', type=float, default=20.0,
                   help='推蹬段质心速度反馈微分增益')
    p.add_argument('--push-com-axis-x', type=float, default=1.0,
                   help='软质心下 x 轴跟踪权重倍数（>1 保水平速度 vx）')
    p.add_argument('--push-attitude-kp', type=float, default=40.0,
                   help='推蹬段躯干姿态任务的比例增益')
    p.add_argument('--push-attitude-kd', type=float, default=12.0,
                   help='推蹬段躯干姿态任务的微分增益')
    p.add_argument('--scan-push-accels', type=float, nargs='*', default=None,
                   help='覆盖离线阶段①的推蹬加速度搜索网格')
    p.add_argument('--scan-stance-offsets', type=float, nargs='*', default=None,
                   help='覆盖离线阶段①的站立质心偏置搜索网格')
    p.add_argument('--scan-takeoff-heights', type=float, nargs='*', default=None,
                   help='覆盖离线阶段①的起跳高度搜索网格')
    p.add_argument('--scan-landing-heights', type=float, nargs='*', default=None,
                   help='覆盖离线阶段①的触地高度搜索网格')
    p.add_argument('--gain-linear-x', type=float, default=0.010)
    p.add_argument('--gain-linear-y', type=float, default=0.0)
    p.add_argument('--gain-angular-pitch', type=float, default=0.002)
    p.add_argument('--gain-angular-roll', type=float, default=0.0)
    # ---- 论文 Sec.III 角动量补偿（默认关闭，打开后走解析版躯干反向旋转）----
    p.add_argument('--use-angular-comp', action='store_true',
                   help='启用论文 Sec.III 的推蹬段角动量补偿：离线解析算腿部蹬伸角动量，'
                        '令躯干反向旋转抵消，作为低层姿态参考')
    p.add_argument('--angular-comp-gain', type=float, default=1.0,
                   help='角动量补偿强度，1.0=完全抵消，<1 保守')
    p.add_argument('--gain-widen-y', type=float, default=0.0)
    p.add_argument('--wbc-top-k', type=int, default=8)
    p.add_argument('--no-wbc-screen', action='store_true')
    return p


def main():
    p = build_parser()
    args = p.parse_args()
    if args.mode == 'static':
        return run_static(args)
    if args.out is None:
        p.error('jump 模式需要 --out')
    return run_jump(args)


if __name__ == '__main__':
    raise SystemExit(main())
