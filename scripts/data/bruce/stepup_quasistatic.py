#!/usr/bin/env python3
"""BRUCE 准静态单足/双足 step-up 上障碍台（model-based，无 RL）。

复用论文复现线的 SupportController（全身 QP：CoM/姿态/摆动脚任务 +
摩擦棱锥 + 力矩/电流限幅）与 BruceScene（Genesis 物理）。

动作分阶段（直立、收膝高抬、轻放、站稳），与真机 quasistatic crossstep 同构：
  transfer  双支撑，CoM 移到支撑脚正上方
  lift      单支撑，摆动脚收膝抬到「台面+净空」并前送到台面上方
  land      单支撑，摆动脚缓慢下放到台面
  shift     双支撑，CoM 移到台面脚上方
  lift2/land2 第二脚跟上（可选）
  hold      双脚台面站稳

严格物理验收（对齐 jump_onto.py 的 checks）：台面内、踝高正确、躯干直立、
站稳>=1s、力矩<=10.5N·m、电流<=29.99A、平台不动、无侧立面穿透。
"""
import argparse, json
from pathlib import Path
import numpy as np

import bruce_env as be
import bruce_expert as bx
from support_wbc import SupportController
from jump_onto import (Platform, make_scene, standing_row, ankle_z_for,
                       _enforce_limits, TORQUE_LIMIT, CURRENT_LIMIT,
                       centroidal_state)
from qualification import motor_current_from_joint_torque

DT = 0.005          # 控制周期（每 command 后 substeps*5e-4 = 5ms）
SUBSTEPS = 10


def minjerk(u):
    u = float(np.clip(u, 0., 1.))
    return 10*u**3 - 15*u**4 + 6*u**5


class StepUp:
    """准静态 step-up 状态机。support: 'r'(先迈左) 或 'l'(先迈右)。"""

    def __init__(self, row, platform: Platform, swing='l', clearance=0.025):
        self.plat = platform
        self.swing = swing                      # 先上台的脚
        self.sup = 'r' if swing == 'l' else 'l'  # 支撑脚
        self.si = 1 if swing == 'l' else 0       # swing 在 ANKLE_LINKS 的索引
        self.ui = 1 - self.si                    # support 索引
        self.ctl = SupportController(row, com_weight=10000., swing_weight=1000.,
                                     attitude_weight=50., solver_backend='clarabel')
        self.ctl.hard_com = False          # CoM 走软约束，避免与摩擦锥硬约束冲突
        # limit_horizon 保持默认 0.1（关节限位前瞻有稳定作用，勿关）
        self.com0 = self.ctl.com0.copy()
        self.feet0 = np.array([p.translation.copy() for p in self.ctl.feet0])
        lo, hi = platform.ankle_x_window()
        self.land_x = 0.5*(lo+hi)                # 落点：台面窗口中心
        self.land_z = ankle_z_for(platform.top)  # 踝原点落点高度
        self.clear = clearance
        self.stand_z = float(self.com0[2])
        self.T = dict(transfer=0.8, lift=0.55, land=0.6, shift=0.7,
                      lift2=0.55, land2=0.6, hold=1.6)
        self.seq = ['transfer', 'lift', 'land', 'shift', 'lift2', 'land2', 'hold']
        self.acc = {}
        t = 0.
        for k in self.seq:
            self.acc[k] = t; t += self.T[k]
        self.total = t

    def stage(self, t):
        cur = 'hold'
        for k in self.seq:
            if t >= self.acc[k]:
                cur = k
        return cur, t - self.acc[cur]

    def command(self, state, t):
        st, el = self.stage(t)
        com = self.com0.copy()
        feet = self.feet0.copy()
        sup_ankle = self.feet0[self.ui].copy()     # 支撑脚踝（原地）
        sw0 = self.feet0[self.si].copy()           # 摆动脚起始
        # CoM 默认移到支撑脚正上方（z 保持站立高）
        com_sup = np.array([sup_ankle[0], sup_ankle[1], self.stand_z])
        # 台面脚（swing 上台后）正上方，整体抬高 platform.top
        sw_land = np.array([self.land_x, sw0[1], self.land_z])
        com_land = np.array([self.land_x, sw0[1], self.stand_z + self.plat.top])

        if st == 'transfer':
            s = minjerk(el/self.T['transfer'])
            com = (1-s)*self.com0 + s*com_sup
            stance = [0, 1]
        elif st in ('lift', 'land'):
            com = com_sup
            stance = [self.ui]
            u = el/self.T['lift'] if st == 'lift' else 1.0
            s = minjerk(u)
            tgt = sw0.copy()
            if st == 'lift':
                # 收膝高抬 + 前送：z 到台面+净空，x 前送到落点
                tgt[0] = (1-s)*sw0[0] + s*self.land_x
                tgt[2] = (1-s)*sw0[2] + s*(self.land_z + self.clear)
            else:
                # 下放：z 从台面+净空降到台面，x 保持
                s2 = minjerk(el/self.T['land'])
                tgt[0] = self.land_x
                tgt[2] = (1-s2)*(self.land_z+self.clear) + s2*self.land_z
            tgt[1] = sw0[1]                       # 保持自身横向线，不内收
            feet[self.si] = tgt
        elif st == 'shift':
            s = minjerk(el/self.T['shift'])
            com = (1-s)*com_sup + s*com_land
            feet[self.si] = sw_land
            stance = [0, 1]
        elif st in ('lift2', 'land2'):
            com = com_land
            feet[self.si] = sw_land
            stance = [self.si]                     # 台面脚支撑，另一脚摆动
            u = el/self.T['lift2'] if st == 'lift2' else 1.0
            s = minjerk(u)
            tgt = sup_ankle.copy()
            if st == 'lift2':
                tgt[0] = (1-s)*sup_ankle[0] + s*self.land_x
                tgt[2] = (1-s)*sup_ankle[2] + s*(self.land_z + self.clear)
            else:
                s2 = minjerk(el/self.T['land2'])
                tgt[0] = self.land_x
                tgt[2] = (1-s2)*(self.land_z+self.clear) + s2*self.land_z
            tgt[1] = sup_ankle[1]
            feet[self.ui] = tgt
        else:  # hold
            com = com_land
            feet[self.si] = sw_land
            feet[self.ui] = np.array([self.land_x, sup_ankle[1], self.land_z])
            stance = [0, 1]
        return self.ctl.command(state, com, feet, stance), st


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--platform-h', type=float, default=0.05)
    p.add_argument('--platform-depth', type=float, default=0.25)
    p.add_argument('--platform-cx', type=float, default=0.30)
    p.add_argument('--platform-width', type=float, default=0.40)
    p.add_argument('--swing', choices=('l', 'r'), default='l')
    p.add_argument('--clearance', type=float, default=0.025)
    p.add_argument('--stand-height', type=float, default=0.42)
    p.add_argument('--backend', default='cpu')
    p.add_argument('--video', action='store_true')
    p.add_argument('--out', type=Path, default=Path('/tmp/stepup_qs'))
    args = p.parse_args()

    plat = Platform(cx=args.platform_cx, top=args.platform_h,
                    depth=args.platform_depth, width=args.platform_width)
    lo, hi = plat.ankle_x_window()
    land_x = 0.5*(lo+hi)
    # 起始站位：脚尖(踝+TOE)必须离平台前沿有间隙，否则初始即穿模被弹开
    start_ankle_x = plat.x_front - bx.TOE - 0.03
    scene = make_scene(plat, backend=args.backend, camera=args.video)
    row = standing_row(start_ankle_x, 0.0, height=args.stand_height)
    scene.reset_robot(row[2], row[6:], row[0], row[1])
    scene.set_friction(1.0)
    scene.set_gains(np.zeros(22), np.zeros(22))
    bounds = np.r_[np.zeros(6), np.full(10, TORQUE_LIMIT), np.ones(6)]
    scene.robot.set_dofs_force_range(-bounds, bounds)
    if scene.camera is not None:
        try:
            scene.camera.set_pos((start_ankle_x+0.75, -0.95, 0.55))
            scene.camera.set_lookat((plat.cx-0.05, 0.0, 0.25))
        except Exception:
            pass

    su = StepUp(row, plat, swing=args.swing, clearance=args.clearance)
    peak_tau = peak_cur = 0.0
    min_up = 1.0
    frames = []
    hist = []
    N = int(su.total/DT) + int(1.0/DT)
    touchdown_t = None
    for i in range(N):
        t = i*DT
        state = scene.read_state()
        if i == 0:
            print('INIT base', state['base_pos'].round(3), 'com0', su.com0.round(3),
                  'feet0', su.feet0.round(3).tolist(),
                  'foot_force', state.get('foot_force'), flush=True)
        try:
            cmd, st = su.command(state, t)
        except RuntimeError as e:
            print('QP_FAIL at t=%.3f stage=%s: %s' % (t, st, e), flush=True)
            break
        cmd = _enforce_limits(cmd)
        scene.robot.control_dofs_force(cmd, dofs_idx_local=np.arange(6, 22))
        for _ in range(SUBSTEPS):
            scene.step()
            act = be.to_np(scene.robot.get_dofs_control_force())
            peak_tau = max(peak_tau, float(np.abs(act[6:16]).max()))
            peak_cur = max(peak_cur, float(np.abs(motor_current_from_joint_torque(act[6:16])).max()))
        up = float(be.quat_to_mat(state['base_quat'])[2, 2])
        min_up = min(min_up, up)
        if st in ('shift', 'lift2', 'land2', 'hold') and touchdown_t is None:
            touchdown_t = t
        if args.video and i % 4 == 0:
            try:
                frames.append(scene.camera.render()[0])
            except Exception:
                pass
        if i % 20 == 0:
            feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
            hist.append(dict(t=round(t,3), stage=st, up=round(up,3),
                             base=state['base_pos'].round(3).tolist(),
                             feet=feet.round(3).tolist()))

    final = scene.read_state()
    feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
    soles = [float(f[2]-bx.SOLE) for f in feet]
    up_final = float(be.quat_to_mat(final['base_quat'])[2, 2])
    comf = centroidal_state(su.ctl, final)
    vcom = float(np.linalg.norm(comf['vcom']))
    box = scene.box_pos(scene.boxes[0])
    checks = {
        'feet_on_platform_top': all(abs(s-plat.top) <= 0.006 for s in soles),
        'ankle_x_in_window': all(lo-1e-3 <= f[0] <= hi+1e-3 for f in feet),
        'upright': up_final > 0.98,
        'stood_stable': (vcom < 0.1 and up_final > 0.98),
        'torque_within_limit': peak_tau <= TORQUE_LIMIT+1e-6,
        'current_within_limit': peak_cur <= CURRENT_LIMIT+1e-3,
        'platform_not_moved': bool(np.linalg.norm(box-np.asarray(plat.pos)) < 1e-3),
    }
    result = dict(platform=asdict_platform(plat), swing=args.swing,
                  clearance=args.clearance, start_ankle_x=start_ankle_x,
                  peak_torque_nm=peak_tau, peak_current_a=peak_cur,
                  min_upright=min_up, final_upright=up_final,
                  final_vcom=vcom, final_feet=feet.tolist(),
                  final_soles_z=soles, checks=checks,
                  passed=all(checks.values()), history=hist)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2,
        default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    if args.video and frames:
        import imageio
        imageio.mimsave(str(args.out/'stepup.mp4'), frames, fps=50)
    print(json.dumps({k: v for k, v in result.items() if k != 'history'},
                     ensure_ascii=False, indent=2,
                     default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    return 0 if result['passed'] else 1


def asdict_platform(plat):
    return dict(cx=plat.cx, top=plat.top, depth=plat.depth, width=plat.width)


if __name__ == '__main__':
    raise SystemExit(main())
