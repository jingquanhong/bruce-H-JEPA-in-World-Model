#!/usr/bin/env python3
"""评估 step-up 策略：加载 checkpoint，跑确定性 episode，判定单足上架+站稳。"""
import argparse
import json
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import bruce_env as be
import bruce_expert as bx
from stepup_policy import StepUpPolicy

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    import os
    p = FB if bold and os.path.exists(FB) else F
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--height", type=float, default=0.10)
    ap.add_argument("--front", type=float, default=0.14)
    ap.add_argument("--depth", type=float, default=0.40)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--video", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    scene = be.BruceScene(backend='cpu', seed=0, camera=bool(args.video),
                          control_mode='joint_only',
                          box_specs=[dict(half=(args.depth/2, .25, args.height/2),
                                          pos=(args.front+args.depth/2, 0, args.height/2),
                                          friction=0.9, fixed=True)])
    row = bx._pose({'r': (0, .025), 'l': (0, .025)}, -.035, .4)
    pol = StepUpPolicy(row, checkpoint=args.checkpoint,
                       height=args.height, front=args.front, depth=args.depth,
                       stochastic=False, seed=0)
    writer = imageio.get_writer(args.video, fps=25, codec='libx264', quality=8) if args.video else None
    sole = bx.SOLE
    zlo, zhi = args.height+sole-.03, args.height+sole+.04
    xlo, xhi = args.front-.02, args.front+args.depth+.02
    results = []

    for ep in range(args.episodes):
        scene.reset_robot(row[2], dof_pos=row[6:], base_x=row[0], base_y=row[1])
        best_n = 0; max_hold = 0; hold = 0; fell = False; max_x = 0.0; min_up = 1.0
        frames = []
        events = []
        for step in range(300):
            t = step*.02
            st = scene.read_state()
            tau = pol.command(scene, t, st)
            scene.robot.control_dofs_force(tau, dofs_idx_local=np.arange(6, 22))
            for _ in range(4):
                scene.step()
            st2 = scene.read_state()
            R = be.quat_to_mat(st2['base_quat']); up = float(R[2, 2])
            feet = np.array([scene.get_link_pos(n) for n in be.ANKLE_LINKS])
            on = ((feet[:, 0] >= xlo) & (feet[:, 0] <= xhi) &
                  (feet[:, 2] >= zlo) & (feet[:, 2] <= zhi))
            n = int(on.sum())
            com_over = st2['base_pos'][0] > args.front+.03
            good = (n >= 2 and com_over and up > .90)
            hold = hold+1 if good else 0
            max_hold = max(max_hold, hold)
            best_n = max(best_n, n)
            max_x = max(max_x, float(st2['base_pos'][0]))
            min_up = min(min_up, up)
            if n >= 1 and not any(e[0] == 'first' for e in events):
                events.append(('first', round(t, 2)))
            if n >= 2 and not any(e[0] == 'both' for e in events):
                events.append(('both', round(t, 2)))
            if writer is not None and step % 2 == 0:
                im = Image.fromarray(np.asarray(scene.camera.render()[0])).convert("RGB")
                W, H = im.size
                d = ImageDraw.Draw(im)
                d.rectangle((0, 0, W, 26), fill=(16, 28, 44))
                d.text((8, 4), f"BRUCE 强化学习 · 单足上 {int(args.height*100)} cm 台阶（真实物理）",
                       font=font(16, True), fill=(238, 242, 246))
                d.rectangle((0, H-28, W, H), fill=(16, 28, 44))
                stage = "双脚站稳" if n >= 2 else ("单脚台上" if n == 1 else "接近/跨步")
                d.text((8, H-23), f"t={t:.2f}s {stage} 脚在台面={n}/2 质心x={st2['base_pos'][0]:.3f} 竖直={up:.2f}",
                       font=font(13), fill=(226, 232, 238))
                badge = (24, 92, 66) if n >= 2 else (70, 80, 95)
                d.rectangle((W-160, 30, W-8, 54), fill=badge)
                d.text((W-154, 34), "RL 无翻跟斗", font=font(12), fill=(255, 255, 255))
                fr = np.asarray(im)
                for _ in range(6):
                    writer.append_data(fr)
            if up < .6 or st2['base_pos'][2] < .18:
                fell = True
                break
        res = dict(ep=ep, best_feet=best_n, max_hold_frames=max_hold,
                   hold_s=round(max_hold*.02, 2), fell=fell, max_x=round(max_x, 3),
                   min_upright=round(min_up, 3), events=events,
                   success=(best_n >= 2 and max_hold >= 25 and not fell))
        results.append(res)
        print("EP", json.dumps(res))
    if writer is not None:
        writer.close()
    summary = dict(height=args.height, episodes=results,
                   any_success=any(r['success'] for r in results),
                   checkpoint=args.checkpoint)
    if args.report:
        open(args.report, 'w').write(json.dumps(summary, indent=2, ensure_ascii=False))
    print("SUMMARY", json.dumps(dict(any_success=summary['any_success'])))


if __name__ == "__main__":
    main()
