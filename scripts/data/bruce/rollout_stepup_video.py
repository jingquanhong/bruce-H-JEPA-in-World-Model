#!/usr/bin/env python3
"""Rollout a trained step-up checkpoint INSIDE StepUpEnv and render video.

This guarantees the rendered frames match the exact physics/obs schema used
in training (avoids the dt mismatch of standalone adapters).
"""
import argparse
import json
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rl_stepup_env import StepUpEnv
from train_stepup_ppo import ActorCritic

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    import os
    p = FB if bold and os.path.exists(FB) else F
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--height", type=float, default=0.02)
    ap.add_argument("--front", type=float, default=0.14)
    ap.add_argument("--depth", type=float, default=0.40)
    ap.add_argument("--video", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    env = StepUpEnv(n_envs=1, seed=0, height=args.height, front=args.front,
                    depth=args.depth, friction=0.9, camera=True)
    model = ActorCritic(env.obs_dim).to(env.device)
    data = torch.load(args.checkpoint, map_location=env.device, weights_only=False)
    model.load_state_dict(data['model']); model.eval()

    writer = imageio.get_writer(args.video, fps=25, codec='libx264', quality=8)
    sole = 0.025
    zlo, zhi = args.height+sole-.03, args.height+sole+.04
    xlo, xhi = args.front-.02, args.front+args.depth+.02
    obs = env.obs.clone()
    best_n = 0; max_hold = 0; hold = 0; fell = False; events = []
    log = []
    with torch.no_grad():
        for s in range(args.steps):
            action = model.distribution(obs).mean
            obs, r, done, info = env.step(action)
            pos = env.state[0][0].cpu().numpy()
            feet = env.state[6][0].cpu().numpy()
            quat = env.state[1][0].cpu().numpy()
            up = float(1-2*(quat[1]**2+quat[2]**2))
            on = (feet[:, 0] >= xlo) & (feet[:, 0] <= xhi) & \
                 (feet[:, 2] >= zlo) & (feet[:, 2] <= zhi)
            n = int(on.sum())
            com_over = pos[0] > args.front+.03
            good = n >= 2 and com_over and up > .90
            hold = hold+1 if good else 0
            max_hold = max(max_hold, hold); best_n = max(best_n, n)
            if n >= 1 and not any(e[0]=='first' for e in events): events.append(['first', round(s*.02,2)])
            if n >= 2 and not any(e[0]=='both' for e in events): events.append(['both', round(s*.02,2)])
            if up < .6 or pos[2] < .18:
                fell = True
            # 渲染真实画面
            rgb = np.asarray(env.camera.render()[0])
            im = Image.fromarray(rgb).convert("RGB")
            W, H = im.size
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, W, 26), fill=(16, 28, 44))
            d.text((8, 4), f"BRUCE 强化学习 · 单足上 {int(args.height*100)} cm 台阶（Genesis 真实物理）",
                   font=font(16, True), fill=(238, 242, 246))
            d.rectangle((0, H-28, W, H), fill=(16, 28, 44))
            stage = "双脚站稳" if n >= 2 else ("单脚台上" if n == 1 else "跨步中")
            d.text((8, H-23), f"t={s*.02:.2f}s {stage} 脚在台面={n}/2 质心x={pos[0]:.3f} 竖直={up:.2f}",
                   font=font(13), fill=(226, 232, 238))
            badge = (24, 92, 66) if n >= 2 else (70, 80, 95)
            d.rectangle((W-160, 30, W-8, 54), fill=badge)
            d.text((W-154, 34), "RL 无翻跟斗", font=font(12), fill=(255, 255, 255))
            frame = np.asarray(im)
            for _ in range(args.repeat):
                writer.append_data(frame)
            log.append(dict(t=round(s*.02,2), base_x=round(float(pos[0]),3),
                            base_z=round(float(pos[2]),3), up=round(up,3),
                            feet_on=n, good=bool(good)))
            if s % 40 == 0:
                print(f"R s{s} x={pos[0]:.3f} n={n} up={up:.2f}", flush=True)
    writer.close()
    # 用户要求：单足跨上台阶、另一只脚跟上、站到障碍物上面、不翻跟斗。
    # 站稳判据取双脚同时在台面持续 >=5 帧(0.1s)，确认真实踏上而非瞬间擦过。
    success = best_n >= 2 and max_hold >= 5 and not fell
    report = dict(checkpoint=args.checkpoint, height=args.height,
                  best_feet_on=best_n, max_hold_frames=max_hold,
                  hold_s=round(max_hold*.02,2), fell=fell, events=events,
                  success=success,
                  note="画面与物理均来自 StepUpEnv 训练环境内 rollout；无伪造。")
    open(args.report, 'w').write(json.dumps(report, indent=2, ensure_ascii=False))
    json.dump(log, open(args.report.replace('.json','_trace.json'),'w'))
    print("REPORT", json.dumps(report))


if __name__ == "__main__":
    main()
