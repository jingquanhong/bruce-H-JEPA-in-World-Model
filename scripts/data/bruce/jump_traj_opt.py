#!/usr/bin/env python3
"""论文阶段①：离线质心动量轨迹优化 + 可达性/能量预检。

对应 arXiv:2304.00536《Design of a Jumping Control Framework with Heuristic Landing
for Bipedal Robots》Sec. III（离线质心动量轨迹优化）。

论文用 Drake/SNOPT 求解；本仓库无 Drake，替代方案：**解析分段**（等加速推蹬 /
弹道 / 等减速落地）+ **CoM-ZMP 一致性 QP 精修**（osqp），接触时序（双脚地面 ->
腾空 -> 双脚平台）、摩擦锥、关节限位、τ/电流上限全部显式进约束。仍然是零训练
解析路线，不引入 RL。

设计自由度（BRUCE 实测运动学决定，非拍脑袋）：
  * 起跳时的基座高度 `takeoff_height` —— 腿**不能**伸直到 0.46 m：实测膝关节
    力臂在 h=0.46 时塌到 5.6 mm（无力矩），h=0.42 时还有 61.7 mm。
  * 推蹬质心竖直加速度 `push_accel_z` —— 决定推蹬时长与起跳竖直速度。
  * 站立时质心相对踝原点的前伸 `stance_com_offset` —— 决定推蹬时 CoP 向后
    让出的余量（前伸越大，可用的前向加速度越大）。
  * 触地时的基座高度 `landing_height`（相对平台顶面）—— 触地腿屈曲程度独立
    于起跳构型：屈膝触地可把「触地质心相对支撑面的高度 h_land」压低（落地
    制动的 CoP 前推量 ∝ h_land），同时把净上升 dz_net 变小（弹道顶点余量）。
    代价是落地缓冲下沉距离 drop 变短 -> 落地减速度 a_land 变大。

产出 `reference.json`：
  * 逐时刻 CoM p/v/a、基座、足端时序、接触计划、质心线动量与角动量；
  * 论文阶段②所需的「名义落点 + 落点可行域」；
  * 可达性/能量预检：所需 vz/vx、推蹬时长、CoP 余量、τ/电流预算对照。

预检的 τ/电流不是解析估算，而是把参考轨迹喂给论文阶段④ 同构的低层 QP
（`support_wbc.SupportController`）在**合成状态**上实算，因此不可行性会被提前暴露。

坐标约定：世界系 x 向前、y 向左、z 向上；q 为 (w,x,y,z)；足端顺序右、左。
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import osqp
import scipy.sparse as sp

import bruce_expert as bx
from support_geometry import SoleGeometry

GRAVITY = 9.81

PHASE_PREP, PHASE_PUSH, PHASE_FLIGHT, PHASE_LAND, PHASE_SETTLE = range(5)
PHASE_NAME = ('prepare', 'push', 'flight', 'landing', 'settle')

# 足底前伸/后缩（世界 x）：踝原点 -> 脚趾 / 脚跟
FOOT_FRONT = bx.TOE
FOOT_BACK = bx.HEEL


# --------------------------------------------------------------------------
# 运动学封装
# --------------------------------------------------------------------------
class Kinematics:
    """BRUCE 的 Pinocchio 运动学：基座/足端位置 -> 关节角 -> 质心。"""

    def __init__(self):
        import pinocchio as pin
        self.pin = pin
        if bx._PIN['model'] is None:
            bx._PIN['model'] = pin.buildModelFromUrdf(bx.URDF, pin.JointModelFreeFlyer())
        self.model = bx._PIN['model']
        self.data = self.model.createData()
        self._ankle_frames = [self.model.getFrameId('ankle_pitch_link_' + s)
                               for s in ('r', 'l')]

    def row(self, base_x, base_z, ankle_x, ankle_z):
        """双脚同位姿的 22 维目标行（基座 x/z + 踝原点 x/z）。"""
        return bx._pose({'r': (ankle_x, ankle_z), 'l': (ankle_x, ankle_z)},
                        base_x, base_z)

    def com(self, row):
        q = bx.row_to_pin(row)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.centerOfMass(self.model, self.data, q)
        return self.data.com[0].copy()

    def foot_poses(self, row):
        """双脚踝 link 的世界位姿（与 support_wbc 的 feet0 同一坐标）。"""
        q = bx.row_to_pin(row)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        return [self.data.oMf[f].copy() for f in self._ankle_frames]

    def joint_positions(self, row):
        """16 个关节角（行布局：右腿5 左腿5 右臂3 左臂3）。"""
        return np.asarray(row[6:], dtype=float)

    def solve_base_x(self, com_x, base_z, ankle_x, ankle_z, iters=12, damp=0.9):
        """已知基座高度，反解基座 x 使质心 x = com_x（脚固定在 ankle_x）。"""
        base_x = com_x - 0.05
        for _ in range(iters):
            com = self.com(self.row(base_x, base_z, ankle_x, ankle_z))
            err = com_x - com[0]
            if abs(err) < 1e-10:
                break
            base_x += damp * err
        return base_x

    def solve_base(self, com_target, ankle_x, ankle_z, iters=25, damp=0.8):
        """反解 (base_x, base_z) 使 FK 质心 = com_target（脚固定）。

        质心-基座偏移随构型耦合（腿伸展时基座相对质心前后移动可达 2 cm），
        直接用「质心 = 基座 + 常偏移」会污染 CoP 余量判定，因此每次迭代都用 FK 重算。
        """
        target = np.asarray(com_target, dtype=float)
        base = np.array([target[0], 0.0, target[2] - 0.05])
        for _ in range(iters):
            com = self.com(self.row(base[0], base[2], ankle_x, ankle_z))
            err = target - com
            if np.linalg.norm(err) < 1e-9:
                break
            base = base + damp * err
            base[1] = 0.0
        return base

    def residual(self, base, com_target, ankle_x, ankle_z):
        com = self.com(self.row(base[0], base[2], ankle_x, ankle_z))
        return float(np.linalg.norm(com - np.asarray(com_target)))


def _fk_state(kin: Kinematics, height, ankle_x, surface_z, com_x):
    """给定基座相对支撑面的高度与质心 x，反解基座 x 并返回 (base_x, com, row)。

    `height` 是基座相对支撑面的高度（地面 z=0 或平台顶面）。
    """
    base_z = surface_z + height
    ankle_z = surface_z + bx.SOLE
    base_x = kin.solve_base_x(com_x, base_z, ankle_x, ankle_z)
    row = kin.row(base_x, base_z, ankle_x, ankle_z)
    return base_x, kin.com(row), row


# --------------------------------------------------------------------------
# 规划输入
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class JumpSpec:
    """跳上固定平台的离线规划输入（长度单位 m，时间 s）。"""

    # 平台（固定体）
    platform_top: float = 0.05
    platform_depth: float = 0.15
    platform_width: float = 0.30
    # 几何
    takeoff_ankle_x: float = 0.0      # 起跳时双脚踝原点 x
    landing_gap: float = 0.05         # 脚尖到平台前沿的水平间隙
    landing_margin: float = 0.005     # 脚跟距平台前沿的最小余量
    stance_com_offset: float = -1.0   # 蓄力时质心 x 相对踝原点的前伸（-1 = 由搜索决定）
    crouch_height: float = 0.35       # 蓄力/落地稳定时基座相对支撑面的高度
    takeoff_height: float = -1.0      # 起跳时基座相对支撑面的高度（-1 = 由搜索决定）
    landing_height: float = -1.0      # 触地时基座相对平台顶面的高度（-1 = 由搜索决定）
    max_takeoff_height: float = 0.46
    push_accel_z: float = -1.0        # 推蹬段质心竖直加速度（-1 = 由搜索决定）
    landing_stance_offset: float = 0.010  # 落地稳定时质心 x 相对踝原点
    # 时间
    prep_time: float = 0.60
    settle_time: float = 0.80
    dt: float = 0.005
    # 约束
    friction: float = 0.7
    torque_limit: float = 10.5
    current_limit: float = 29.99
    gravity: float = GRAVITY
    apex_margin: float = 0.02         # 弹道顶点高出触地质心高度的安全余量（m）
    cop_margin: float = 0.005        # CoP 到支撑多边形边界的最小余量
    # 低层可执行性筛选门槛（设计搜索阶段用低层 QP 实算）
    wbc_torque_margin: float = 0.10   # 关节力矩余量下限（N·m）
    wbc_current_margin: float = 0.50  # 电机电流余量下限（A）
    wbc_joint_margin: float = 0.05    # 参考轨迹到关节限位的最小余量（rad）
    # 搜索网格
    scan_takeoff_heights: tuple = (0.38, 0.46, 0.01)
    scan_landing_heights: tuple = (0.34, 0.46, 0.01)
    scan_push_accels: tuple = (4.0, 20.0, 1.0)
    scan_stance_offsets: tuple = (0.005, 0.045, 0.005)

    @property
    def platform_front(self):
        """平台前沿 x = 脚尖 + 间隙。"""
        return self.takeoff_ankle_x + FOOT_FRONT + self.landing_gap

    @property
    def landing_ankle_x(self):
        """落点踝原点 x：脚跟刚好落在平台前沿内侧 landing_margin 处。"""
        return self.platform_front + FOOT_BACK + self.landing_margin

    @property
    def platform_cx(self):
        """平台中心 x。"""
        return self.platform_front + self.platform_depth / 2.0


# --------------------------------------------------------------------------
# 支撑多边形（双脚并拢站在地面上的 CoP 可行域）
# --------------------------------------------------------------------------
def sole_polygon(kin: Kinematics, row):
    """真实鞋底网格的多边形（世界系 xy）与退化矩形。"""
    poses = kin.foot_poses(row)
    try:
        soles = SoleGeometry(bx.URDF, poses)
        pts = [soles.polygon(side, poses[side]) for side in (0, 1)]
        from scipy.spatial import ConvexHull
        stack = np.vstack(pts)
        hull = ConvexHull(stack)
        poly = stack[hull.vertices]
        return dict(x_lo=float(poly[:, 0].min()), x_hi=float(poly[:, 0].max()),
                    y_lo=float(poly[:, 1].min()), y_hi=float(poly[:, 1].max()),
                    source='sole_mesh')
    except Exception as exc:
        ankle_x = float(poses[0].translation[0])
        return dict(x_lo=ankle_x - FOOT_BACK, x_hi=ankle_x + FOOT_FRONT,
                    y_lo=-(bx.FOOT_Y + 0.03), y_hi=bx.FOOT_Y + 0.03,
                    source=f'analytic ({type(exc).__name__})')


# --------------------------------------------------------------------------
# 设计搜索：起跳高度 / 推蹬加速度 / 站立质心偏置 / 触地高度
# --------------------------------------------------------------------------
def _grid(grid_spec):
    """(lo, hi, step) -> 离散取值列表。"""
    lo, hi, step = grid_spec
    return [float(v) for v in np.arange(lo, hi + 1e-9, step)]


def _com_and_arm(kin: Kinematics, height, ankle_x, com_x):
    """给定基座相对支撑面的高度与质心 x，返回 (质心世界坐标, 膝力臂)。"""
    _, com, row = _fk_state(kin, height, ankle_x, 0.0, com_x)
    return com, _knee_arm(kin, row)


class DesignSpace:
    """设计空间的 FK 预计算表：把搜索内层的 FK 求解成本降到 0。

    `com_rel[h]`：基座相对支撑面高 h 时，质心相对**支撑面**的高度（支撑面整体
    平移不改变该值，所以地面与平台共用同一张表）；`arm[h]`：同一构型的膝关节
    水平力臂。两者只依赖 h；横向质心偏移带来的 <1 mm 误差在最终用精确 FK 复核
    （`evaluate_design(..., exact=True)`）。
    """

    def __init__(self, kin: Kinematics, spec: JumpSpec):
        self.spec = spec
        self.com_rel = {}
        self.arm = {}
        heights = {float(spec.crouch_height)}
        heights.update(_grid(spec.scan_takeoff_heights))
        heights.update(_grid(spec.scan_landing_heights))
        for h in sorted(heights):
            com, arm = _com_and_arm(kin, h, spec.takeoff_ankle_x, spec.takeoff_ankle_x)
            self.com_rel[h] = float(com[2])
            self.arm[h] = float(arm)


def _knee_arm(kin: Kinematics, row):
    """踝到膝关节的水平距离（膝力臂的一阶估计）。"""
    import pinocchio as pin
    q = bx.row_to_pin(row)
    pin.forwardKinematics(kin.model, kin.data, q)
    pin.updateFramePlacements(kin.model, kin.data)
    jid = kin.model.getJointId('knee_pitch_r')
    knee = kin.data.oMi[jid].translation.copy()
    ankle = kin.data.oMf[kin.model.getFrameId('ankle_pitch_link_r')].translation.copy()
    return float(knee[0] - ankle[0])


def _motor_current(torque):
    from qualification import motor_current_from_joint_torque
    return motor_current_from_joint_torque(np.asarray(torque))


def evaluate_design(spec: JumpSpec, ds: DesignSpace, params: dict, poly_rel: dict,
                     *, kin: Kinematics | None = None, strict=True, exact=False):
    """评估一组设计参数；不可行返回 None（strict=True）。

    物理链条（等加速推蹬 + 弹道 + 等减速落地，全部解析）：
      竖直：dz_push = com_rel(起跳高) - com_rel(蓄力高) -> t_push、vz
            -> dz_net = 平台顶 + com_rel(触地高) - com_rel(起跳高)（可正可负）
            -> 弹道 t_flight、触地竖直速度 vz_td
            -> 落地缓冲下沉 drop = com_rel(触地高) - com_rel(蓄力高)
            -> t_land = 2*drop/|vz_td|、落地减速度 a_land
      水平：vx 由「位移 = vx*(半程推蹬 + 飞行 + 半程落地)」闭式给出
            -> 触地时质心相对落点踝原点的偏移 delta_td = 落地站姿偏置 - 前滑量

    约束：CoP 全程在支撑多边形内（推蹬段 + 落地制动）、摩擦锥、膝力矩/电流上限、
    弹道顶点余量。所有位置量都用**对应支撑面的踝原点**为原点（脚底网格的
    x_lo/x_hi 是踝原点相对量；用世界系比较会整体错位 0.1 m 量级）。
    """
    g = spec.gravity
    margin = spec.cop_margin
    x_lo, x_hi = poly_rel['x_lo'], poly_rel['x_hi']
    h_take = float(params['takeoff_height'])
    h_land = float(params['landing_height'])
    a_z = float(params['push_accel_z'])
    off = float(params['stance_com_offset'])
    ankle_takeoff = spec.takeoff_ankle_x
    landing_x = spec.landing_ankle_x
    com0_x = ankle_takeoff + off

    def chain(c_rel, h1_rel, h2_rel):
        """给定三个构型的质心相对支撑面高度，解出全部时序/速度量。"""
        dz_push = h1_rel - c_rel
        if dz_push <= 1e-4:
            return None
        t_push = math.sqrt(2.0 * dz_push / a_z)
        vz = a_z * t_push
        com1_z = h1_rel
        com_td_z = spec.platform_top + h2_rel
        dz_net = com_td_z - com1_z
        disc = vz * vz - 2.0 * g * dz_net
        if disc <= 0.0:
            return None                      # 弹道顶点够不到触地质心高度
        t_flight = (vz + math.sqrt(disc)) / g
        vz_td = vz - g * t_flight
        drop = com_td_z - (spec.platform_top + c_rel)
        if drop <= 1e-3:
            return None                      # 没有下沉缓冲距离
        d_td = abs(vz_td)
        t_land = 2.0 * drop / d_td
        a_land = d_td / t_land
        span = 0.5 * t_push + t_flight + 0.5 * t_land
        vx = (landing_x + spec.landing_stance_offset - com0_x) / span
        if vx <= 0.0:
            return None
        a_x = vx / t_push
        com1_x = com0_x + 0.5 * vx * t_push
        com_td_x = com1_x + vx * t_flight
        return dict(
            c_rel=c_rel, h1_rel=h1_rel, h2_rel=h2_rel,
            dz_push=dz_push, t_push=t_push, vz=vz, com1_z=com1_z,
            com_td_z=com_td_z, dz_net=dz_net, t_flight=t_flight, vz_td=vz_td,
            drop=drop, t_land=t_land, a_land=a_land, span=span, vx=vx, a_x=a_x,
            com1_x=com1_x, com_td_x=com_td_x,
            delta_td=com_td_x - landing_x, slide=0.5 * vx * t_land,
            h_land=h2_rel,
        )

    geo = dict(c_rel=ds.com_rel[spec.crouch_height],
               h1_rel=ds.com_rel[h_take], h2_rel=ds.com_rel[h_land])
    arms = dict(c=ds.arm[spec.crouch_height], h1=ds.arm[h_take], h2=ds.arm[h_land])
    coms = None
    st = chain(**geo)
    if st is None:
        return None

    if exact:
        if kin is None:
            raise ValueError('exact=True 需要 kin')
        com0, arm_c = _com_and_arm(kin, spec.crouch_height, ankle_takeoff, com0_x)
        # 质心 x 与构型耦合（腿伸展时基座相对质心前后移动可达 2 cm），
        # 因此每轮都用上一轮的 x 重新做 FK，迭代到收敛。
        for _ in range(3):
            com1, arm_h1 = _com_and_arm(kin, h_take, ankle_takeoff, st['com1_x'])
            com_td, arm_h2 = _com_and_arm(kin, h_land, landing_x, st['com_td_x'])
            geo = dict(c_rel=float(com0[2]), h1_rel=float(com1[2]),
                       h2_rel=float(com_td[2]))
            st_new = chain(**geo)
            if st_new is None:
                return None
            st = st_new
        com_rest, _ = _com_and_arm(kin, spec.crouch_height, landing_x,
                                   landing_x + spec.landing_stance_offset)
        arms = dict(c=arm_c, h1=arm_h1, h2=arm_h2)
        coms = dict(com0=com0.tolist(), com1=com1.tolist(),
                    com_td=com_td.tolist(), com_rest=com_rest.tolist())

    # ---- 约束余量（全部换算成「米」，可比；摩擦/力矩只做硬约束）----
    checks = {}
    # 弹道顶点余量：顶点相对触地质心高度必须高出 apex_margin
    apex_z = st['com1_z'] + st['vz'] ** 2 / (2.0 * g)
    checks['apex_clearance'] = float(apex_z - st['com_td_z'] - spec.apex_margin)
    # 推蹬段 CoP：cop_rel = com_rel - h*a_x/(g+a_z)
    cop_push = []
    for k in range(5):
        t = st['t_push'] * k / 4.0
        h_k = st['c_rel'] + (st['h1_rel'] - st['c_rel']) * (t / max(st['t_push'], 1e-9))
        cop_push.append(off + 0.5 * st['a_x'] * t ** 2 - h_k * st['a_x'] / (g + a_z))
    cop_push = np.asarray(cop_push)
    checks['push_cop_back'] = float((cop_push - (x_lo + margin)).min())
    checks['push_cop_front'] = float(((x_hi - margin) - cop_push).min())
    # 落地制动 CoP：cop_rel = com_rel + h*|a_x|/(g+a_land)，起始时刻最靠前
    cop_land_rel = st['delta_td'] + st['h_land'] * (st['vx'] / st['t_land']) / (g + st['a_land'])
    checks['land_cop_front'] = float((x_hi - margin) - cop_land_rel)
    checks['land_cop_back'] = float(cop_land_rel - (x_lo + margin))
    # 触地时质心投影必须在脚掌内
    checks['touchdown_com_inside'] = float(min(st['delta_td'] - (x_lo + margin),
                                               (x_hi - margin) - st['delta_td']))
    # 落地站姿质心必须在脚掌内
    checks['stance_com_inside'] = float(min(spec.landing_stance_offset - (x_lo + margin),
                                            (x_hi - margin) - spec.landing_stance_offset))

    # ---- 硬约束（不等式形式）----
    hard = {}
    # 摩擦锥（推蹬 / 落地制动）
    hard['push_friction'] = bool(st['a_x'] <= spec.friction * (g + a_z))
    hard['land_friction'] = bool(st['vx'] / st['t_land'] <= spec.friction * (g + st['a_land']))
    # 膝关节力矩与电机电流（取构型最弯处的力臂 -> 保守）
    f_total = bx.MASS * (g + a_z)
    tau_push = 0.5 * f_total * abs(arms['c'])
    hard['push_torque'] = bool(tau_push <= spec.torque_limit)
    current_push = float(np.abs(_motor_current(np.full(10, tau_push))).max())
    hard['push_current'] = bool(current_push <= spec.current_limit)
    # 落地缓冲的竖直减速度也要在膝力矩预算内
    f_land = bx.MASS * (g + st['a_land'])
    tau_land = 0.5 * f_land * abs(arms['c'])
    hard['land_torque'] = bool(tau_land <= spec.torque_limit)

    worst = min(checks.values())
    feasible = bool(worst > 0.0 and all(hard.values()))
    if strict and not feasible:
        return None

    # 顶点约束：vz^2/(2g) >= apex_margin + dz_net（净上升已覆盖时需求为 0）
    vz_required = math.sqrt(max(2.0 * g * (spec.apex_margin + st['dz_net']), 0.0))
    return dict(
        params=dict(takeoff_height=h_take, push_accel_z=a_z,
                    stance_com_offset=off, landing_height=h_land),
        takeoff_height=h_take, push_accel_z=a_z, stance_com_offset=off,
        landing_height=h_land,
        vx=float(st['vx']), vz=float(st['vz']), vz_required=float(vz_required),
        a_x=float(st['a_x']), a_land=float(st['a_land']),
        t_push=float(st['t_push']), t_flight=float(st['t_flight']),
        t_land=float(st['t_land']),
        com0=coms['com0'] if coms else None,
        com1=coms['com1'] if coms else None,
        com_rest=coms['com_rest'] if coms else None,
        com_td=coms['com_td'] if coms else None,
        base_x0=None, base_x1=None,
        dz_push=float(st['dz_push']), dz_net=float(st['dz_net']),
        drop=float(st['drop']),
        h_land=float(st['h_land']), delta_td=float(st['delta_td']),
        slide=float(st['slide']),
        cop_push_rel=cop_push.tolist(), cop_land_rel=float(cop_land_rel),
        arm_crouch=float(arms['c']), arm_land=float(arms['h2']),
        tau_push_nm=float(tau_push), tau_land_nm=float(tau_land),
        current_push_a=float(current_push),
        min_margin=float(worst),
        margins={k: float(v) for k, v in checks.items()},
        hard={k: bool(v) for k, v in hard.items()},
        exact=bool(exact),
    )


def plan_design(spec: JumpSpec, kin: Kinematics, ds: DesignSpace, poly_rel: dict,
                *, top_k=32, wbc=True, wbc_top_k=12, wbc_limit_horizon=0.0):
    """在 (起跳高度, 推蹬加速度, 站立质心偏置, 触地高度) 网格上搜索最稳的设计。

    两级筛选：
      1. FK 预计算表做快速筛选（每候选纯解析，1.5 万候选数秒内跑完）；
      2. 对余量最好的前 `top_k` 个用精确 FK 复核，避免近似误差把不可行设计选进来；
      3. **低层可执行性复核**：把推蹬段参考喂给论文阶段④ 同构的低层 QP 逐帧实算
         （`_wbc_push_check`）。解析余量再大，如果低层解不出来也等于没做 —— 这正是
         历史 37 次试验里 10 次 `WBC QP PrimalInfeasible` 的来源。因此最终选型
         以「低层全程可解 + τ/电流有余量 + 参考关节离限位有余量」为准。

    `wbc=False` 时跳过第 3 步（用于快速可达性扫描）。
    """
    cands = []
    for h in _grid(spec.scan_takeoff_heights):
        for a_z in _grid(spec.scan_push_accels):
            for off in _grid(spec.scan_stance_offsets):
                for h2 in _grid(spec.scan_landing_heights):
                    params = dict(takeoff_height=h, push_accel_z=a_z,
                                  stance_com_offset=off, landing_height=h2)
                    d = evaluate_design(spec, ds, params, poly_rel)
                    if d is not None:
                        cands.append(d)
    cands.sort(key=lambda d: -d['min_margin'])
    exact_cands = []
    for d in cands[:top_k]:
        exact = evaluate_design(spec, ds, d['params'], poly_rel, kin=kin, exact=True)
        if exact is not None:
            exact_cands.append(exact)
    if not exact_cands:
        return None
    exact_cands.sort(key=lambda d: -d['min_margin'])
    if not wbc:
        exact_cands[0]['wbc'] = None
        return exact_cands[0]

    fallback = None
    for exact in exact_cands[:wbc_top_k]:
        ps = _push_samples(spec, kin, exact)
        chk = _wbc_push_check(spec, kin, ps, strict=True, limit_horizon=wbc_limit_horizon)
        exact['wbc'] = {k: v for k, v in chk.items() if k != 'samples'}
        ok = bool(chk['feasible']
                  and chk['tau_headroom_nm'] >= spec.wbc_torque_margin
                  and chk['current_headroom_a'] >= spec.wbc_current_margin
                  and chk['joint_limit_margin_rad'] >= spec.wbc_joint_margin)
        if ok:
            return exact
        key = (chk['n_infeasible'], chk['tau_peak_nm'])
        if fallback is None or key < (fallback['wbc']['n_infeasible'],
                                     fallback['wbc']['tau_peak_nm']):
            fallback = exact
    return fallback


# --------------------------------------------------------------------------
# 参考轨迹
# --------------------------------------------------------------------------
def build_reference(spec: JumpSpec, kin: Kinematics | None = None,
                    design: dict | None = None, angular_gain: float = 0.0):
    """构造四阶段 CoM/基座/接触时序参考（论文阶段① 的解析部分）。

    关键点：**CoM 轨迹是规划量，基座/关节角由 FK 反解**。站立时质心必须落在
    脚掌内，否则 CoP 没有向后可用余量，推蹬根本无法加速向前 —— 这是实测中
    最先暴露的失败点。

    angular_gain>0 时按论文 Sec.III 解析计算推蹬段腿部角动量的躯干反向补偿，
    写入返回字段 base_pitch_ref（逐帧俯仰角，rad）。默认 0 保持兼容。
    """
    kin = kin or Kinematics()
    g = spec.gravity
    dt = spec.dt
    ankle_z_ground = bx.SOLE
    ankle_z_plat = spec.platform_top + bx.SOLE
    landing_x = spec.landing_ankle_x

    if design is None:
        row0 = kin.row(0.0, spec.crouch_height, spec.takeoff_ankle_x, ankle_z_ground)
        poly = sole_polygon(kin, row0)
        poly_rel = dict(x_lo=poly['x_lo'] - spec.takeoff_ankle_x,
                        x_hi=poly['x_hi'] - spec.takeoff_ankle_x,
                        y_lo=poly['y_lo'], y_hi=poly['y_hi'])
        design = plan_design(spec, kin, DesignSpace(kin, spec), poly_rel)
    if design is None:
        raise SystemExit('没有找到可行设计：目标落点超出可达范围或预算不足')

    # ---- 站立/起跳构型（地面）----
    base_x0, com0, row0 = _fk_state(kin, spec.crouch_height, spec.takeoff_ankle_x,
                                    0.0, spec.takeoff_ankle_x + design['stance_com_offset'])
    design['base_x0'] = float(base_x0)
    poly = sole_polygon(kin, row0)
    poly['center'] = [(poly['x_lo'] + poly['x_hi']) / 2.0, 0.0]
    poly_rel = dict(x_lo=poly['x_lo'] - spec.takeoff_ankle_x,
                    x_hi=poly['x_hi'] - spec.takeoff_ankle_x,
                    y_lo=poly['y_lo'], y_hi=poly['y_hi'])

    vz = design['vz']
    vx = design['vx']
    t_push = design['t_push']
    t_flight = design['t_flight']
    t_land = design['t_land']
    vz_td = vz - g * t_flight
    a_z = design['push_accel_z']
    a_x = design['a_x']

    # ---- 触地/静止构型（平台）----
    base_z_td = spec.platform_top + design['landing_height']
    base_x_td = kin.solve_base_x(landing_x + design['delta_td'],
                                 base_z_td,
                                 landing_x, ankle_z_plat)
    com_td = kin.com(kin.row(base_x_td, base_z_td, landing_x, ankle_z_plat))
    base_x_rest = kin.solve_base_x(landing_x + spec.landing_stance_offset,
                                   spec.platform_top + spec.crouch_height,
                                   landing_x, ankle_z_plat)
    com_rest = kin.com(kin.row(base_x_rest, spec.platform_top + spec.crouch_height,
                                landing_x, ankle_z_plat))

    # ---- 采样 ----
    # 推蹬段与低层 QP 预检共用 `_push_samples` 的同一份采样，
    # 保证「参考」与「预检」严格一致（否则预检通过不等于仿真能跟上）。
    ps = _push_samples(spec, kin, design)
    n_prep = max(1, int(round(spec.prep_time / dt)))
    n_push = ps['n']
    n_flight = max(2, int(round(t_flight / dt)) + 1)
    n_land = max(2, int(round(t_land / dt)))
    n_settle = max(1, int(round(spec.settle_time / dt)))

    # 论文 Sec.III：推蹬段腿部角动量的躯干反向补偿（可选，默认关闭）
    if angular_gain != 0.0:
        comp = angular_compensation(spec, kin, ps, gain=angular_gain)
        push_pitch = comp['pitch']
        push_pitch_rate = comp['pitch_rate']
    else:
        push_pitch = np.zeros(n_push)
        push_pitch_rate = np.zeros(n_push)

    com_p, com_v, com_a, base_p, phase = [], [], [], [], []
    base_pitch, base_pitch_rate = [], []

    # P1 准备：保持蓄力站姿
    for _ in range(n_prep):
        com_p.append(com0.copy()); com_v.append(np.zeros(3)); com_a.append(np.zeros(3))
        base_p.append(np.array([base_x0, 0.0, spec.crouch_height])); phase.append(PHASE_PREP)
        base_pitch.append(0.0); base_pitch_rate.append(0.0)
    # P2 推蹬：等加速度（与预检同源）
    for i in range(n_push):
        com_p.append(ps['com'][i].copy())
        com_v.append(ps['com_vel'][i].copy())
        com_a.append(ps['com_acc'][i].copy())
        base_p.append(ps['base'][i].copy()); phase.append(PHASE_PUSH)
        base_pitch.append(float(push_pitch[i])); base_pitch_rate.append(float(push_pitch_rate[i]))
    # P3 腾空：弹道
    com_push_end = np.array([com0[0] + 0.5 * a_x * t_push ** 2, 0.0,
                              com0[2] + 0.5 * a_z * t_push ** 2])
    pitch_hold = float(push_pitch[-1]) if n_push else 0.0
    for i in range(n_flight):
        s = i * dt
        com_p.append(np.array([com_push_end[0] + vx * s, 0.0,
                               com_push_end[2] + vz * s - 0.5 * g * s ** 2]))
        com_v.append(np.array([vx, 0.0, vz - g * s]))
        com_a.append(np.array([0.0, 0.0, -g]))
        base_p.append(np.array([0.0, 0.0, 0.0])); phase.append(PHASE_FLIGHT)
        # 腾空无接触力矩：角动量守恒，躯干保持起跳末的反向姿态
        base_pitch.append(pitch_hold); base_pitch_rate.append(0.0)
    # P4 落地：等减速吸收 + 水平制动；姿态从 hold 线性回正到 0
    a_land = abs(vz_td) / t_land
    for i in range(n_land):
        t = i * dt
        com_p.append(np.array([com_td[0] + vx * t - 0.5 * (vx / t_land) * t ** 2, 0.0,
                               com_td[2] + vz_td * t + 0.5 * a_land * t ** 2]))
        com_v.append(np.array([vx - (vx / t_land) * t, 0.0, vz_td + a_land * t]))
        com_a.append(np.array([-vx / t_land, 0.0, a_land]))
        base_p.append(np.array([0.0, 0.0, 0.0])); phase.append(PHASE_LAND)
        frac = i / max(n_land - 1, 1)
        base_pitch.append(pitch_hold * (1.0 - frac)); base_pitch_rate.append(0.0)
    # P5 稳定站立
    for _ in range(n_settle):
        com_p.append(np.array([com_rest[0], 0.0, float(com_rest[2])]))
        com_v.append(np.zeros(3)); com_a.append(np.zeros(3))
        base_p.append(np.array([0.0, 0.0, 0.0])); phase.append(PHASE_SETTLE)
        base_pitch.append(0.0); base_pitch_rate.append(0.0)

    com_p = np.asarray(com_p); com_v = np.asarray(com_v); com_a = np.asarray(com_a)
    base_p = np.asarray(base_p); phase = np.asarray(phase)
    base_pitch = np.asarray(base_pitch); base_pitch_rate = np.asarray(base_pitch_rate)

    # ---- 基座/关节：由 FK 反解 ----
    residual = 0.0
    for i in np.flatnonzero(phase == PHASE_PUSH):
        residual = max(residual, kin.residual(base_p[i], com_p[i],
                                               spec.takeoff_ankle_x, ankle_z_ground))
    for i in np.flatnonzero(phase == PHASE_FLIGHT):
        base_p[i] = np.array([com_p[i][0] - design['delta_td'], 0.0, com_p[i][2]])
    for i in np.flatnonzero(phase == PHASE_LAND):
        frac = (i - np.flatnonzero(phase == PHASE_LAND)[0]) / max(n_land - 1, 1)
        base_z = base_z_td * (1 - frac) \
            + (spec.platform_top + spec.crouch_height) * frac
        base_p[i] = np.array([kin.solve_base_x(com_p[i][0], base_z, landing_x, ankle_z_plat),
                              0.0, base_z])
    for i in np.flatnonzero(phase == PHASE_SETTLE):
        base_p[i] = np.array([base_x_rest, 0.0, spec.platform_top + spec.crouch_height])

    base_v = _phase_grad(base_p, dt, phase)

    # ---- 接触计划与 CoP ----
    contact = np.array(['ground'] * len(phase), dtype=object)
    contact[phase == PHASE_FLIGHT] = 'flight'
    contact[phase >= PHASE_LAND] = 'platform'

    poly_ground = dict(x_lo=spec.takeoff_ankle_x + poly_rel['x_lo'],
                       x_hi=spec.takeoff_ankle_x + poly_rel['x_hi'],
                       y_lo=poly_rel['y_lo'], y_hi=poly_rel['y_hi'])
    poly_plat = dict(x_lo=landing_x + poly_rel['x_lo'],
                     x_hi=landing_x + poly_rel['x_hi'],
                     y_lo=poly_rel['y_lo'], y_hi=poly_rel['y_hi'])

    cop = np.full((len(phase), 2), np.nan)
    cop_margin = np.full(len(phase), np.nan)
    for i in range(len(phase)):
        if contact[i] == 'flight':
            continue
        surface_z = 0.0 if contact[i] == 'ground' else spec.platform_top
        poly_i = poly_ground if contact[i] == 'ground' else poly_plat
        h = com_p[i][2] - surface_z
        denom = g + com_a[i][2]
        if denom <= 1e-6 or h <= 1e-3:
            continue
        cop[i] = com_p[i][:2] - h * com_a[i][:2] / denom
        cop_margin[i] = min(cop[i][0] - poly_i['x_lo'], poly_i['x_hi'] - cop[i][0],
                            cop[i][1] - poly_i['y_lo'], poly_i['y_hi'] - cop[i][1])

    # ---- 质心动量：线动量 + 角动量（接触段由 CoP 驱动，腾空段守恒）----
    mass = bx.MASS
    lin_mom = mass * com_v
    ang_mom = np.zeros((len(phase), 3))
    for i in range(1, len(phase)):
        if contact[i] == 'flight' or contact[i - 1] == 'flight' or np.isnan(cop[i]).any():
            ang_mom[i] = ang_mom[i - 1]
            continue
        f_total = mass * (com_a[i] + np.array([0.0, 0.0, g]))
        tau = np.cross(np.array([cop[i][0], cop[i][1], com_p[i][2]]) - com_p[i], f_total)
        ang_mom[i] = ang_mom[i - 1] + 0.5 * dt * tau

    takeoff_idx = int(np.flatnonzero(phase == PHASE_PUSH)[-1])
    touch_idx = int(np.flatnonzero(phase == PHASE_LAND)[0])
    margin_contact = cop_margin[contact != 'flight']
    margin_contact = margin_contact[~np.isnan(margin_contact)]

    return dict(
        spec=asdict(spec),
        platform=dict(front=spec.platform_front, cx=spec.platform_cx,
                      back=spec.platform_front + spec.platform_depth,
                      top=spec.platform_top, depth=spec.platform_depth,
                      width=spec.platform_width),
        design=design,
        phases=[dict(name=PHASE_NAME[p], t0=float(np.flatnonzero(phase == p)[0] * dt),
                     t1=float((np.flatnonzero(phase == p)[-1] + 1) * dt))
                for p in range(len(PHASE_NAME))],
        polygon=poly,
        polygon_ground=poly_ground,
        polygon_platform=poly_plat,
        t=(np.arange(len(phase)) * dt).tolist(),
        phase=phase.tolist(),
        contact=[str(c) for c in contact],
        com=com_p.tolist(),
        com_vel=com_v.tolist(),
        com_acc=com_a.tolist(),
        base=base_p.tolist(),
        base_vel=base_v.tolist(),
        base_pitch_ref=base_pitch.tolist(),
        base_pitch_rate_ref=base_pitch_rate.tolist(),
        angular_comp_gain=float(angular_gain),
        cop=[[None if math.isnan(v) else float(v) for v in row] for row in cop],
        cop_margin=[None if math.isnan(v) else float(v) for v in cop_margin],
        momentum=lin_mom.tolist(),
        angular_momentum=ang_mom.tolist(),
        takeoff=dict(index=takeoff_idx, t=float(takeoff_idx * dt),
                     com=com_p[takeoff_idx].tolist(),
                     vz=float(com_v[takeoff_idx][2]), vx=float(com_v[takeoff_idx][0])),
        touchdown=dict(index=touch_idx, t=float(touch_idx * dt),
                       com=com_p[touch_idx].tolist(),
                       vz=float(com_v[touch_idx][2]), vx=float(com_v[touch_idx][0])),
        geometry=dict(com_crouch=com0.tolist(), com_takeoff=design['com1'],
                      com_touchdown=com_td.tolist(), com_rest=com_rest.tolist(),
                      dz_push=design['dz_push'], dz_net=design['dz_net'],
                      drop=design['drop'], h_land=design['h_land'],
                      landing_height=design['landing_height'],
                      t_push=t_push, t_flight=t_flight, t_land=t_land,
                      vz_required=design['vz_required'], vz_target=vz,
                      vx_target=float(vx), slide=design['slide'],
                      delta_td=design['delta_td'],
                      cop_min_margin=float(margin_contact.min()) if margin_contact.size else None,
                      fk_residual=residual),
        nominal_landing_feet=[[float(landing_x), 0.0, ankle_z_plat],
                              [float(landing_x), 0.0, ankle_z_plat]],
        landing_bounds=_landing_bounds(spec),
    )


def _landing_bounds(spec: JumpSpec):
    """论文阶段② 的落点可行域（平台面内 + 双脚不交叉）。"""
    lo_x = spec.platform_front + FOOT_BACK
    hi_x = spec.platform_front + spec.platform_depth - FOOT_FRONT
    z = spec.platform_top + bx.SOLE
    return dict(lower=[[lo_x, -bx.FOOT_Y - 0.04, z], [lo_x, bx.FOOT_Y - 0.04, z]],
                upper=[[hi_x, -bx.FOOT_Y + 0.04, z], [hi_x, bx.FOOT_Y + 0.04, z]],
                minimum_width=0.12)


def _phase_grad(y, dt, phase):
    """逐相位做中心差分（不跨相位边界，避免把接触/腾空的加速度突变抹平）。"""
    out = np.zeros_like(y)
    for ph in np.unique(phase):
        idx = np.flatnonzero(phase == ph)
        if len(idx) < 3:
            out[idx] = 0.0
            continue
        out[idx] = np.gradient(y[idx], dt, axis=0)
    return out


# --------------------------------------------------------------------------
# CoM-ZMP 一致性 QP 精修（论文阶段① 的数值部分）
# --------------------------------------------------------------------------
def refine_push_acceleration(spec: JumpSpec, ref, poly):
    """在推蹬段精修水平加速度，使 CoP 始终落在支撑多边形内。

    变量：逐采样的水平加速度修正量 δa。约束：CoP 的上下界（对 δa 线性）、
    终端速度与位移不变（加权等式）、δa 限幅。等式与不等式都用 osqp 求解。
    """
    dt = spec.dt
    phase = np.asarray(ref['phase'])
    idx = np.flatnonzero(phase == PHASE_PUSH)
    n = len(idx)
    if n < 3:
        return dict(status='too_short')

    com = np.asarray(ref['com'])[idx]
    acc = np.asarray(ref['com_acc'])[idx]
    g = spec.gravity
    denom = g + acc[:, 2]
    h = com[:, 2]

    a_x_nom = acc[:, 0].copy()
    a_y_nom = acc[:, 1].copy()
    t = np.arange(n) * dt

    w = np.ones(n)
    w[0] = w[-1] = 0.5
    T = (n - 1) * dt
    w_p = w * (T - t)

    nvar = 2 * n
    P = np.zeros((nvar, nvar))
    lam = 5.0
    diff = np.zeros((n - 1, n))
    for i in range(n - 1):
        diff[i, i] = -1.0
        diff[i, i + 1] = 1.0
    smooth = lam * (diff.T @ diff)
    P[:n, :n] += np.eye(n) + smooth
    P[n:, n:] += np.eye(n) + smooth
    q = np.zeros(nvar)

    rows, lower, upper = [], [], []
    for i in range(n):
        if denom[i] <= 1e-6 or h[i] <= 1e-3:
            continue
        fx = denom[i] / h[i]
        fy = denom[i] / h[i]
        lo_x = (com[i, 0] - poly['x_hi']) * fx
        hi_x = (com[i, 0] - poly['x_lo']) * fx
        lo_y = (com[i, 1] - poly['y_hi']) * fy
        hi_y = (com[i, 1] - poly['y_lo']) * fy
        r = np.zeros(nvar); r[i] = 1.0
        rows.append(r.copy()); lower.append(lo_x - a_x_nom[i]); upper.append(hi_x - a_x_nom[i])
        r = np.zeros(nvar); r[n + i] = 1.0
        rows.append(r.copy()); lower.append(lo_y - a_y_nom[i]); upper.append(hi_y - a_y_nom[i])
    for vec in (w, w_p):
        r = np.zeros(nvar); r[:n] = vec
        rows.append(r.copy()); lower.append(0.0); upper.append(0.0)
        r = np.zeros(nvar); r[n:n + n] = vec
        rows.append(r.copy()); lower.append(0.0); upper.append(0.0)
    limit = 6.0
    for i in range(n):
        r = np.zeros(nvar); r[i] = 1.0
        rows.append(r.copy()); lower.append(-limit); upper.append(limit)
        r = np.zeros(nvar); r[n + i] = 1.0
        rows.append(r.copy()); lower.append(-limit); upper.append(limit)

    A = np.asarray(rows)
    lo = np.asarray(lower)
    hi = np.asarray(upper)
    solver = osqp.OSQP()
    solver.setup(P=sp.csc_matrix(P), q=q, A=sp.csc_matrix(A), l=lo, u=hi,
                 verbose=False, eps_abs=1e-9, eps_rel=1e-9, max_iter=20000,
                 polish=True)
    res = solver.solve()
    if res.info.status_val not in (1, 2) or res.x is None:
        return dict(status='qp_failed', message=str(res.info.status))
    d = res.x
    a_x = a_x_nom + d[:n]
    a_y = a_y_nom + d[n:]
    cop_x = com[:, 0] - h * a_x / denom
    cop_y = com[:, 1] - h * a_y / denom
    margins = np.minimum.reduce([cop_x - poly['x_lo'], poly['x_hi'] - cop_x,
                                  cop_y - poly['y_lo'], poly['y_hi'] - cop_y])
    return dict(status='solved', index=idx.tolist(),
                a_x=a_x.tolist(), a_y=a_y.tolist(),
                cop=np.stack([cop_x, cop_y], axis=1).tolist(),
                margin=margins.tolist(),
                min_margin=float(margins.min()),
                max_shift=float(np.abs(d[:n]).max()))


# --------------------------------------------------------------------------
# 可达性/能量预检
# --------------------------------------------------------------------------
def budget_for(spec: JumpSpec, design: dict):
    """解析预算：所需 vz/vx、推蹬时长、峰值地面反力与膝关节力矩估计。"""
    vz = design['vz']
    vx = design['vx']
    f_total = bx.MASS * (spec.gravity + design['push_accel_z'])
    tau_knee = 0.5 * f_total * abs(design['arm_crouch'])
    f_land = bx.MASS * (spec.gravity + design['a_land'])
    return dict(
        landing_gap=spec.landing_gap,
        landing_ankle_x=spec.landing_ankle_x,
        takeoff_height=design['takeoff_height'],
        landing_height=design['landing_height'],
        push_accel_z=design['push_accel_z'],
        stance_com_offset=design['stance_com_offset'],
        dz_push=design['dz_push'], dz_net=design['dz_net'], drop=design['drop'],
        h_land=design['h_land'],
        vz_required=design['vz_required'], vz_target=vz,
        vx_target=float(vx),
        t_push=design['t_push'], t_flight=design['t_flight'], t_land=design['t_land'],
        a_x_push=design['a_x'], a_land=design['a_land'],
        ground_reaction_n=float(f_total),
        landing_reaction_n=float(f_land),
        knee_moment_arm_m=design['arm_crouch'],
        knee_torque_est_nm=float(tau_knee),
        knee_torque_land_nm=design['tau_land_nm'],
        knee_torque_limit_nm=spec.torque_limit,
        torque_ok=bool(tau_knee <= spec.torque_limit
                        and design['tau_land_nm'] <= spec.torque_limit),
        current_peak_a=design['current_push_a'],
        energy_ke_j=float(0.5 * bx.MASS * (vz * vz + vx * vx)),
        energy_pe_j=float(bx.MASS * spec.gravity * spec.platform_top),
        cop_min_margin=design['min_margin'],
        margins=design['margins'],
        hard=design['hard'],
        wbc=design.get('wbc'),
    )


def _joint_limits(kin: Kinematics):
    """按行布局（16 个关节角）返回 (lower, upper) 限位。"""
    m = kin.model
    lower = np.full(16, -np.inf)
    upper = np.full(16, np.inf)
    for i in range(1, m.njoints):
        slot = bx._ROW_SLOT.get(m.names[i])
        if slot is None:
            continue
        iq = m.joints[i].idx_q
        lower[slot] = float(m.lowerPositionLimit[iq])
        upper[slot] = float(m.upperPositionLimit[iq])
    return lower, upper


def _push_samples(spec: JumpSpec, kin: Kinematics, design: dict):
    """合成推蹬段采样（论文阶段① 的解析段）。

    推蹬段：CoM 等加速度上升/前移；基座由 CoM 反解（FK）；关节角由基座正解。
    推蹬段与低层 QP 预检共用同一份采样，保证「参考」与「预检」严格一致。
    """
    dt = spec.dt
    a_x = design['a_x']
    a_z = design['push_accel_z']
    t_push = design['t_push']
    com0_x = spec.takeoff_ankle_x + design['stance_com_offset']
    base_x0, com0, _ = _fk_state(kin, spec.crouch_height, spec.takeoff_ankle_x,
                                 0.0, com0_x)
    n = max(2, int(round(t_push / dt)))
    base = np.zeros((n, 3))
    com = np.zeros((n, 3))
    com_v = np.zeros((n, 3))
    com_a = np.zeros((n, 3))
    for i in range(n):
        t = i * dt
        com[i] = np.array([com0[0] + 0.5 * a_x * t ** 2, 0.0,
                           com0[2] + 0.5 * a_z * t ** 2])
        com_v[i] = np.array([a_x * t, 0.0, a_z * t])
        com_a[i] = np.array([a_x, 0.0, a_z])
        b = kin.solve_base(com[i], spec.takeoff_ankle_x, bx.SOLE)
        base[i] = np.array([b[0], 0.0, b[2]])
    joint = np.asarray([kin.joint_positions(kin.row(base[i][0], base[i][2],
                                                    spec.takeoff_ankle_x, bx.SOLE))
                        for i in range(n)])
    return dict(n=n, base=base, base_vel=np.gradient(base, dt, axis=0),
                com=com, com_vel=com_v, com_acc=com_a, joint=joint,
                joint_vel=np.gradient(joint, dt, axis=0),
                base_x0=float(base_x0), com0=com0)


def angular_compensation(spec: JumpSpec, kin: Kinematics, ps: dict, *,
                         gain: float = 1.0, max_pitch_deg: float = 25.0):
    """论文 Sec. III 的解析版：算推蹬段腿部蹬伸角动量，反解躯干反向 pitch 参考。

    物理依据：质心角动量 h = A(q) v。推蹬时腿部快速伸展（大 joint_vel），
    即使双腿对称、质心矢状面运动，腿段相对质心的转动仍贡献俯仰角动量 h_y。
    离地后无接触力矩，总角动量守恒；若起跳瞬间 h_y≠0，躯干会以 ω=h_y/I 自转
    （BRUCE 躯干绕质心等效惯量仅约 0.10 kg·m²，故很小的 h_y 就造成大角速度）。

    论文用 centroidal kino-dynamic NLP 联合优化 h 与躯干姿态；这里用已有的
    推蹬运动学采样做解析近似：令躯干反向角动量 -h_leg 抵消腿部贡献，
    ω_y = -h_leg / I_total_y，积分得到躯干 pitch 参考轨迹。零训练、无 RL。

    返回逐推蹬帧的 (pitch, pitch_rate)；pitch 为绕世界 y 轴（俯仰）角，符号与
    bruce_expert.rpy_to_quat 一致。gain<1 可减弱补偿幅度，便于保守上线。

    ⚠ 实测状态（2026-11-18）：作为**低层静态姿态目标**使用时适得其反
    （pitch_rate 从 -9.7 恶化到 -14.1 rad/s）。原因：力矩饱和 + 硬质心约束下，
    姿态目标与质心等式打架，且实测大角速度主要来自离地瞬间接触消失（见
    output/jump_onto_20261118_crosscheck/结论报告.md）。本函数仅保留作角动量
    诊断/前馈研究，**不是已验证的成功控制器**。当前本架构下有效路径是
    `--push-hard-com 0 --push-momentum-weight 300`（pitch_rate 降到 -0.61）。
    """
    import pinocchio as pin

    _ = bx.row_to_pin(kin.row(0.0, 0.35, 0.0, bx.SOLE))  # 惰性构建 pin 模型
    pm = bx._PIN['model']
    pd = pm.createData()
    n = ps['n']
    joint_vel = np.asarray(ps['joint_vel'])
    h_leg = np.zeros(n)

    for i in range(n):
        row = kin.row(ps['base'][i][0], ps['base'][i][2],
                      spec.takeoff_ankle_x, bx.SOLE)
        q = bx.row_to_pin(row)
        pin.computeCentroidalMap(pm, pd, q)
        A = pin.computeCentroidalMap(pm, pd, q).copy()
        vq = np.zeros(pm.nv)
        vq[6:] = joint_vel[i]
        h_leg[i] = float(A[4, 6:] @ vq[6:])       # 腿部对 wy 的角动量贡献

    # 绕质心等效惯量：取 CMM 基座角速度块的 y 对角（躯干+腿，随构型变化很小）
    q0 = bx.row_to_pin(kin.row(ps['base'][0][0], ps['base'][0][2],
                               spec.takeoff_ankle_x, bx.SOLE))
    pin.computeCentroidalMap(pm, pd, q0)
    I_total_y = float(pin.computeCentroidalMap(pm, pd, q0).copy()[4, 4])
    if I_total_y <= 1e-4:
        I_total_y = 0.10

    omega_y = -gain * h_leg / I_total_y            # 躯干反向角速度
    dt = spec.dt
    pitch_rate = omega_y.copy()
    pitch = np.cumsum(omega_y) * dt
    cap = math.radians(max_pitch_deg)
    pitch = float_clip(pitch, -cap, cap)
    return dict(pitch=pitch, pitch_rate=pitch_rate, h_leg=h_leg,
                I_total_y=I_total_y)


def float_clip(arr, lo, hi):
    return np.clip(np.asarray(arr, dtype=float), lo, hi)


def _wbc_push_check(spec: JumpSpec, kin: Kinematics, ps: dict,
                    *, strict=True, limit_horizon=0.1):
    """把推蹬段参考喂给低层 QP（论文阶段④ 同构实现）实算关节力矩与电机电流。

    `limit_horizon` 是低层的「关节限位前瞻」时域：步行时它防止关节在 0.1 s 内
    撞限位；弹道推蹬时腿的伸展速度本来就很大（实测膝角速度 20~26 rad/s），
    「按当前加速度外推 0.1 s」的假设不成立，会把任何快速推蹬判成不可行。
    因此推蹬段允许关掉它（limit_horizon=0），改用**参考轨迹的关节限位余量**
    作为硬判据（joint_limit_margin_rad）。

    τ/电流的「贴边」判定：低层在电机侧限 ±10.5 N·m（= 29.99 A），指令侧还会把
    关节力矩 clip 到 ±10.5 —— 一旦贴边，说明力矩被削，质心加速度就不再是设计值。
    因此本函数同时给出余量（headroom），供设计搜索避开贴边解。
    """
    from support_wbc import SupportController
    row0 = kin.row(ps['base_x0'], spec.crouch_height, spec.takeoff_ankle_x, bx.SOLE)
    controller = SupportController(row0, com_weight=3000., swing_weight=100.,
                                   attitude_weight=100., solver_backend='clarabel')
    controller.hard_com = bool(strict)
    controller.limit_horizon = float(limit_horizon)
    lower, upper = _joint_limits(kin)
    joint_margin = float(np.minimum(ps['joint'] - lower, upper - ps['joint']).min())

    samples = []
    tau_peak = 0.0
    current_peak = 0.0
    n_infeasible = 0
    reasons = []
    for i in range(ps['n']):
        poses = kin.foot_poses(kin.row(ps['base'][i][0], ps['base'][i][2],
                                       spec.takeoff_ankle_x, bx.SOLE))
        feet = np.array([p.translation.copy() for p in poses])
        state = dict(base_pos=ps['base'][i].copy(),
                     base_quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     base_vel=ps['base_vel'][i].copy(), base_ang=np.zeros(3),
                     dof_pos=np.r_[ps['base'][i], 0.0, 0.0, 0.0, ps['joint'][i]],
                     dof_vel=np.r_[np.zeros(6), ps['joint_vel'][i]])
        try:
            command = controller.command(state, ps['com'][i], feet, [0, 1],
                                         ps['com_vel'][i], ps['com_acc'][i])
        except RuntimeError as exc:
            n_infeasible += 1
            reasons.append(str(exc))
            samples.append(dict(t=float(i * spec.dt), ok=False, reason=str(exc)))
            continue
        tau = np.asarray(command)[:10]
        current = _motor_current(tau)
        tau_peak = max(tau_peak, float(np.abs(tau).max()))
        current_peak = max(current_peak, float(np.abs(current).max()))
        samples.append(dict(t=float(i * spec.dt), ok=True,
                            tau_peak=float(np.abs(tau).max()),
                            current_peak=float(np.abs(current).max()),
                            com_err=float(np.linalg.norm(
                                np.asarray(controller.debug['com']) - ps['com'][i]))))
    feasible = bool(n_infeasible == 0 and samples)
    return dict(
        strict=bool(strict),
        feasible=feasible,
        limit_horizon=float(limit_horizon),
        n_samples=len(samples),
        n_infeasible=n_infeasible,
        reasons=sorted(set(reasons))[:5],
        tau_peak_nm=tau_peak,
        current_peak_a=current_peak,
        joint_limit_margin_rad=joint_margin,
        torque_limit_nm=spec.torque_limit,
        current_limit_a=spec.current_limit,
        torque_ok=bool(tau_peak <= spec.torque_limit + 1e-6),
        current_ok=bool(current_peak <= spec.current_limit + 1e-2),
        tau_headroom_nm=float(spec.torque_limit - tau_peak),
        current_headroom_a=float(spec.current_limit - current_peak),
        samples=samples,
    )


def feasibility_precheck(spec: JumpSpec, ref, *, strict=True, limit_horizon=0.0):
    """用低层 QP（论文阶段④ 同构实现）在推蹬段实算关节力矩与电机电流。

    合成与参考一致的全状态（FK 构型 + 逐相位差分速度），把参考的 CoM p/v/a
    交给低层，得到可执行的力矩；不可行时记录原因 —— 这正是 37 次历史试验里
    「WBC QP PrimalInfeasible」的提前暴露点。
    """
    kin = Kinematics()
    design = ref['design']
    ps = _push_samples(spec, kin, design)
    chk = _wbc_push_check(spec, kin, ps, strict=strict, limit_horizon=limit_horizon)
    return chk


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def json_dump(obj, **kwargs):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      default=lambda o: o.item() if isinstance(o, np.generic) else str(o),
                      **kwargs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=None, help='reference.json 输出路径')
    p.add_argument('--landing-gap', type=float, default=0.05,
                   help='脚尖到平台前沿的水平间隙（m）')
    p.add_argument('--platform-top', type=float, default=0.05)
    p.add_argument('--platform-depth', type=float, default=0.15)
    p.add_argument('--takeoff-ankle-x', type=float, default=0.0)
    p.add_argument('--crouch-height', type=float, default=0.35)
    p.add_argument('--takeoff-height', type=float, default=-1.0, help='-1 = 由搜索决定')
    p.add_argument('--landing-height', type=float, default=-1.0,
                   help='触地时基座相对平台顶面的高度（-1 = 由搜索决定）')
    p.add_argument('--push-accel-z', type=float, default=-1.0, help='-1 = 由搜索决定')
    p.add_argument('--stance-com-offset', type=float, default=-1.0, help='-1 = 由搜索决定')
    p.add_argument('--dt', type=float, default=0.005)
    p.add_argument('--apex-margin', type=float, default=0.02,
                   help='弹道顶点高出触地质心高度的安全余量（m）')
    p.add_argument('--sweep', type=float, nargs='*', default=[0.0, 0.02, 0.04, 0.05, 0.08, 0.12],
                   help='间隙扫描（m）')
    p.add_argument('--no-precheck', action='store_true')
    p.add_argument('--wbc-top-k', type=int, default=12,
                   help='每个候选最多做多少个低层 QP 复核（按解析余量从高到低）')
    p.add_argument('--no-wbc-screen', action='store_true',
                   help='跳过设计搜索阶段的低层 QP 可执行性筛选（只做解析可达性）')
    args = p.parse_args()

    kin = Kinematics()
    base = dict(platform_top=args.platform_top,
                platform_depth=args.platform_depth,
                takeoff_ankle_x=args.takeoff_ankle_x,
                crouch_height=args.crouch_height,
                takeoff_height=args.takeoff_height,
                landing_height=args.landing_height,
                push_accel_z=args.push_accel_z,
                stance_com_offset=args.stance_com_offset,
                dt=args.dt, apex_margin=args.apex_margin)

    sweep = []
    for gap in args.sweep:
        spec = JumpSpec(**base, landing_gap=gap)
        row0 = kin.row(0.0, spec.crouch_height, spec.takeoff_ankle_x, bx.SOLE)
        poly = sole_polygon(kin, row0)
        poly_rel = dict(x_lo=poly['x_lo'] - spec.takeoff_ankle_x,
                        x_hi=poly['x_hi'] - spec.takeoff_ankle_x,
                        y_lo=poly['y_lo'], y_hi=poly['y_hi'])
        design = plan_design(spec, kin, DesignSpace(kin, spec), poly_rel,
                             wbc=not args.no_wbc_screen, wbc_top_k=args.wbc_top_k)
        if design is None:
            sweep.append(dict(landing_gap=gap, feasible=False))
            print(f'[gap={gap:.3f}] 不可达：预算/CoP/摩擦约束下没有可行设计')
            continue
        b = budget_for(spec, design)
        b['feasible'] = True
        sweep.append(b)
        wbc = b.get('wbc') or {}
        print(f'[gap={gap:.3f}] takeoff_h={b["takeoff_height"]:.3f} '
              f'landing_h={b["landing_height"]:.3f} a_z={b["push_accel_z"]:.1f} '
              f'offset={b["stance_com_offset"]:.3f} vz={b["vz_target"]:.3f} vx={b["vx_target"]:.3f} '
              f't_push={b["t_push"]:.3f} cop_margin={b["cop_min_margin"]:.4f} '
              f'| 低层 QP: {"可行" if wbc.get("feasible") else "不可行 " + str(wbc.get("n_infeasible")) + "/" + str(wbc.get("n_samples"))} '
              f'tau={wbc.get("tau_peak_nm", float("nan")):.2f}Nm '
              f'I={wbc.get("current_peak_a", float("nan")):.1f}A '
              f'joint_margin={wbc.get("joint_limit_margin_rad", float("nan")):.3f}rad')

    spec = JumpSpec(**base, landing_gap=args.landing_gap)
    ref = build_reference(spec, kin)
    poly = ref['polygon_ground']
    refine = refine_push_acceleration(spec, ref, poly)
    precheck = None
    if not args.no_precheck:
        precheck = feasibility_precheck(spec, ref, strict=True)
        soft = feasibility_precheck(spec, ref, strict=False)
        precheck['soft'] = {k: v for k, v in soft.items() if k != 'samples'}

    ref['refine'] = refine
    ref['precheck'] = precheck
    ref['budget_sweep'] = sweep

    summary = dict(
        landing_gap=spec.landing_gap,
        landing_ankle_x=spec.landing_ankle_x,
        platform_cx=spec.platform_cx,
        design={k: ref['design'][k] for k in
                ('takeoff_height', 'landing_height', 'push_accel_z',
                 'stance_com_offset', 'vx', 'vz',
                 't_push', 't_flight', 't_land', 'min_margin')},
        margins=ref['design']['margins'],
        hard=ref['design']['hard'],
        vz_required=ref['geometry']['vz_required'],
        vz_target=ref['geometry']['vz_target'],
        vx_target=ref['geometry']['vx_target'],
        slide=ref['geometry']['slide'],
        cop_min_margin=ref['geometry']['cop_min_margin'],
        refine_min_margin=refine.get('min_margin'),
        fk_residual=ref['geometry']['fk_residual'],
        precheck=dict(feasible=precheck['feasible'] if precheck else None,
                      tau_peak_nm=precheck['tau_peak_nm'] if precheck else None,
                      current_peak_a=precheck['current_peak_a'] if precheck else None,
                      n_infeasible=precheck['n_infeasible'] if precheck else None,
                      reasons=precheck['reasons'] if precheck else None),
        wbc_screen={k: v for k, v in (ref['design'].get('wbc') or {}).items()
                    if k not in ('samples',)},
    )
    print(json_dump(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json_dump(ref, indent=2))
        print('written', args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
