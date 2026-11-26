#!/usr/bin/env python3
"""用训练出的 RL 策略跑跳台，逐帧记录真实物理状态并录制带中文标注的视频。

判定"跳上台面站稳"：双脚踝 x 在平台面内、踝 z 在台面高度、躯干竖直度 up>0.9、
且连续保持若干帧。视频画面由真实仿真渲染，标注来自逐帧真值，不伪造。
"""
import argparse
import json
import sys
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import bruce_env as be
import bruce_expert as bx
from learned_crossing_policy import LearnedCrossingPolicy

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    from pathlib import Path
    p = FB if bold and Path(FB).exists() else F
    return ImageFont.truetype(p, sz) if Path(p).exists() else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--height", type=float, default=0.02)
    ap.add_argument("--center", type=float, default=0.15)
    ap.add_argument("--thickness", type=float, default=0.15)
    ap.add_argument("--video", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--steps", type=int, default=90)   # 90*0.02=1.8s
    ap.add_argument("--repeat", type=int, default=6)   # 放慢
    args = ap.parse_args()

    scene = be.BruceScene(backend='cpu', seed=0, camera=True, control_mode='joint_only',
                          box_specs=[dict(half=(args.thickness/2, .25, args.height/2),
                                          pos=(args.center, 0, args.height/2),
                                          friction=1.0, fixed=True)])
    row = bx._pose({'r': (0, .025), 'l': (0, .025)}, -.035, .4)
    policy = LearnedCrossingPolicy(row, checkpoint=args.checkpoint,
                                   height=args.height, center=args.center,
                                   thickness=args.thickness, stochastic=False, seed=0)

    writer = imageio.get_writer(args.video, fps=25, codec='libx264', quality=8)
    sole = bx.SOLE
    x_lo, x_hi = args.center-args.thickness/2, args.center+args.thickness/2
    z_lo, z_hi = args.height+sole-.014, args.height+sole+.025
    log = []
    best_both = 0
    hold = 0
    max_hold = 0
    landed = False

    scene.reset_robot(row[2], dof_pos=row[6:], base_x=row[0], base_y=row[1])
    for step in range(args.steps):
        t = step * .02
        st = scene.read_state()
        tau = policy.command(scene, t, st)
        scene.robot.control_dofs_force(tau, dofs_idx_local=np.arange(6, 22))
        for _ in range(4):
            scene.step()
        st2 = scene.read_state()
        R = be.quat_to_mat(st2['base_quat'])
        up = float(R[2, 2])
        feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
        in_x = (feet[:, 0] >= x_lo) & (feet[:, 0] <= x_hi)
        on_top = (feet[:, 2] >= z_lo) & (feet[:, 2] <= z_hi)
        both = bool((in_x & on_top).all())
        if both and up > 0.9:
            hold += 1
            max_hold = max(max_hold, hold)
        else:
            hold = 0
        if both:
            landed = True
        best_both = max(best_both, int((in_x & on_top).sum()))

        # 渲染 + 中文标注
        rgb = np.asarray(scene.camera.render()[0])
        im = Image.fromarray(rgb).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, W, 26), fill=(16, 28, 44))
        d.text((8, 4), "BRUCE 强化学习策略：小跳上 2 cm 台阶（Genesis 真实物理，仅关节力矩）",
               font=font(16, True), fill=(238, 242, 246))
        d.rectangle((0, H-28, W, H), fill=(16, 28, 44))
        status = "双脚上台面" if both else ("上台中" if landed else "接近平台")
        d.text((8, H-23),
               f"t={t:.2f}s  {status}  双脚在台面={int((in_x&on_top).sum())}/2  "
               f"基座高={st2['base_pos'][2]:.3f}m  竖直度={up:.2f}",
               font=font(13), fill=(226, 232, 238))
        badge = (24, 92, 66) if both else (70, 80, 95)
        d.rectangle((W-190, 30, W-8, 54), fill=badge)
        d.text((W-184, 34), "RL策略 · 无翻跟斗" if up > 0.5 else "姿态异常",
               font=font(12), fill=(255, 255, 255))
        of = np.asarray(im)
        for _ in range(args.repeat):
            writer.append_data(of)

        log.append(dict(t=round(t, 3), base_x=round(float(st2['base_pos'][0]), 4),
                        base_z=round(float(st2['base_pos'][2]), 4), upright=round(up, 3),
                        feet_x=[round(float(v), 4) for v in feet[:, 0]],
                        feet_z=[round(float(v), 4) for v in feet[:, 2]],
                        both_on_platform=both))
    writer.close()

    report = dict(checkpoint=args.checkpoint, steps=args.steps,
                  best_feet_on_platform=best_both, ever_landed=landed,
                  max_both_hold_frames=max_hold,
                  hold_seconds=round(max_hold * .02, 2),
                  final_upright=log[-1]['upright'],
                  success=(landed and max_hold >= 10),
                  note="真实物理仿真逐帧记录；判据：双脚在台面+竖直，保持>=10帧(0.2s)。")
    open(args.report, 'w').write(json.dumps(report, indent=2, ensure_ascii=False))
    json.dump(log, open(args.report.replace('.json', '_trace.json'), 'w'), ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
