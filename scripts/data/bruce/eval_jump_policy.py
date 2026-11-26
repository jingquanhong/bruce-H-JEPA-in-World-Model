#!/usr/bin/env python3
"""评估训练出的跳台策略：跑若干确定性 episode，记录脚是否上台/是否翻倒。"""
import argparse
import sys
import numpy as np
import torch
import genesis as gs
import bruce_env as be
import bruce_expert as bx
from learned_crossing_policy import LearnedCrossingPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--height", type=float, default=0.02)
    ap.add_argument("--center", type=float, default=0.15)
    ap.add_argument("--thickness", type=float, default=0.15)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--video", default=None)
    args = ap.parse_args()

    scene = be.BruceScene(backend='cpu', seed=0, camera=bool(args.video),
                          control_mode='joint_only',
                          box_specs=[dict(half=(args.thickness/2, .25, args.height/2),
                                          pos=(args.center, 0, args.height/2),
                                          friction=1.0, fixed=True)])
    row = bx._pose({'r': (0, .025), 'l': (0, .025)}, -.035, .4)
    policy = LearnedCrossingPolicy(row, checkpoint=args.checkpoint,
                                   height=args.height, center=args.center,
                                   thickness=args.thickness, stochastic=False, seed=0)
    writer = None
    if args.video:
        import imageio.v2 as imageio
        writer = imageio.get_writer(args.video, fps=25, codec='libx264', quality=8)

    sole = bx.SOLE
    x_lo, x_hi = args.center-args.thickness/2, args.center+args.thickness/2
    for ep in range(args.episodes):
        scene.reset_robot(row[2], dof_pos=row[6:], base_x=row[0], base_y=row[1])
        best_feet_on = 0
        fell = False
        max_x = 0.0
        frames = []
        for step in range(300):
            t = step * .02
            st = scene.read_state()
            tau = policy.command(scene, t, st)   # 16维关节力矩
            scene.robot.control_dofs_force(tau, dofs_idx_local=np.arange(6, 22))
            for _ in range(4):
                scene.step()
            st2 = scene.read_state()
            R = be.quat_to_mat(st2['base_quat'])
            up = R[2, 2]
            feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
            in_x = (feet[:, 0] >= x_lo+.01) & (feet[:, 0] <= x_hi-.01)
            on_top = (feet[:, 2] >= args.height+sole-.012) & (feet[:, 2] <= args.height+sole+.020)
            best_feet_on = max(best_feet_on, int((in_x & on_top).sum()))
            max_x = max(max_x, float(st2['base_pos'][0]))
            if up < .65 or st2['base_pos'][2] < .23:
                fell = True
                break
            if writer is not None and step % 2 == 0:
                # 真实渲染画面 + 逐帧真值标注（不伪造物理）
                from PIL import Image, ImageDraw, ImageFont
                fp = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
                fb = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
                import os
                fnt = lambda s, b=False: ImageFont.truetype(fb if b and os.path.exists(fb) else fp, s)
                im = Image.fromarray(np.asarray(scene.camera.render()[0])).convert("RGB")
                Wd, Hd = im.size
                dr = ImageDraw.Draw(im)
                dr.rectangle((0, 0, Wd, 26), fill=(16, 28, 44))
                dr.text((8, 4), "BRUCE 强化学习策略：小跳上 2 cm 台阶（Genesis 真实物理）",
                        font=fnt(16, True), fill=(238, 242, 246))
                dr.rectangle((0, Hd-28, Wd, Hd), fill=(16, 28, 44))
                n_on = int((in_x & on_top).sum())
                stt = "双脚上台面" if n_on == 2 else ("单脚上台" if n_on == 1 else "接近平台")
                dr.text((8, Hd-23),
                        f"t={t:.2f}s  {stt}  双脚在台面={n_on}/2  基座高={st2['base_pos'][2]:.3f}m  竖直度={float(up):.2f}",
                        font=fnt(13), fill=(226, 232, 238))
                badge = (24, 92, 66) if n_on == 2 else (70, 80, 95)
                dr.rectangle((Wd-170, 30, Wd-8, 54), fill=badge)
                dr.text((Wd-164, 34), "RL策略 不翻跟斗", font=fnt(12), fill=(255, 255, 255))
                frames.append(np.asarray(im))
        if writer is not None:
            for f in frames:
                for _ in range(6):  # 放慢6倍至约10秒
                    writer.append_data(f)
        print(f"ep{ep}: best_feet_on_platform={best_feet_on}/2 fell={fell} "
              f"max_x={max_x:.3f} final_base_z={st2['base_pos'][2]:.3f} up={up:.2f}")
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
