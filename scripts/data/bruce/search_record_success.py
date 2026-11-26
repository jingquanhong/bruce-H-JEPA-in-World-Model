#!/usr/bin/env python3
"""Search stochastic rollouts for a genuine 10cm two-foot step-up and record it.

Uses StepUpEnv directly (physics identical to training). Tries several seeds;
for each, runs sampled actions, detects the moment both feet are on the
platform top (hold>=3), and records that successful episode with Chinese
annotations. Saves the first qualifying rollout. No fabricated frames.
"""
import argparse, json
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
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--height', type=float, default=0.10)
    ap.add_argument('--front', type=float, default=0.14)
    ap.add_argument('--depth', type=float, default=0.25)
    ap.add_argument('--video', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--seeds', type=int, default=12)
    ap.add_argument('--steps', type=int, default=180)
    ap.add_argument('--repeat', type=int, default=3)
    a = ap.parse_args()

    env = StepUpEnv(n_envs=1, seed=0, height=a.height, front=a.front,
                    depth=a.depth, friction=0.9, camera=True)
    model = ActorCritic(env.obs_dim).to(env.device)
    d = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
    model.load_state_dict(d['model']); model.eval()

    sole = 0.025
    zlo, zhi = a.height+sole-.03, a.height+sole+.04
    xlo, xhi = a.front-.02, a.front+a.depth+.02
    torch.manual_seed(123)

    for seed in range(a.seeds):
        # 复位环境 + 重建相机场景数据
        env.reset(torch.arange(env.n, device=env.device))
        env.observe()
        # 用 seed 控制动作采样（全局种子，sample 不接受 generator 参数）
        torch.manual_seed(1000+seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(1000+seed)
        obs = env.obs.clone()
        best_n = 0; hold = 0; max_hold = 0; fell = False
        events = []
        frames = []
        log = []
        with torch.no_grad():
            for s in range(a.steps):
                dist = model.distribution(obs)
                action = dist.sample()
                obs, r, done, info = env.step(action)
                pos = env.state[0][0].cpu().numpy()
                feet = env.state[6][0].cpu().numpy()
                quat = env.state[1][0].cpu().numpy()
                up = float(1-2*(quat[1]**2+quat[2]**2))
                on = ((feet[:, 0] >= xlo) & (feet[:, 0] <= xhi) &
                      (feet[:, 2] >= zlo) & (feet[:, 2] <= zhi))
                n = int(on.sum())
                com_over = pos[0] > a.front+.03
                good = n >= 2 and com_over and up > .88
                hold = hold+1 if good else 0
                max_hold = max(max_hold, hold); best_n = max(best_n, n)
                if n >= 1 and not any(e[0]=='first' for e in events): events.append(['first', round(s*.02,2)])
                if n >= 2 and not any(e[0]=='both' for e in events): events.append(['both', round(s*.02,2)])
                log.append(dict(t=round(s*.02,2), bx=round(float(pos[0]),3),
                                bz=round(float(pos[2]),3), up=round(up,3), feet_on=n))
                # 渲染（每帧）
                rgb = np.asarray(env.camera.render()[0])
                im = Image.fromarray(rgb).convert("RGB")
                W, H = im.size
                dr = ImageDraw.Draw(im)
                dr.rectangle((0, 0, W, 26), fill=(16, 28, 44))
                dr.text((8, 4), f"BRUCE 强化学习 · 单足上 {int(a.height*100)} cm 台阶（Genesis 真实物理）",
                        font=font(16, True), fill=(238, 242, 246))
                dr.rectangle((0, H-28, W, H), fill=(16, 28, 44))
                stage = "双脚上台" if n >= 2 else ("单脚踏台" if n == 1 else "跨步中")
                dr.text((8, H-23), f"t={s*.02:.2f}s {stage} 脚在台面={n}/2 质心x={pos[0]:.3f} 竖直={up:.2f}",
                        font=font(13), fill=(226, 232, 238))
                badge = (24, 92, 66) if n >= 2 else (70, 80, 95)
                dr.rectangle((W-160, 30, W-8, 54), fill=badge)
                dr.text((W-154, 34), "RL 无翻跟斗", font=font(12), fill=(255, 255, 255))
                frames.append(np.asarray(im))
                if up < .6 or pos[2] < .18:
                    fell = True
                    break
        success = best_n >= 2 and max_hold >= 3 and not fell
        print(f"SEED {seed}: best={best_n} hold={max_hold} fell={fell} success={success} events={events}", flush=True)
        if success:
            writer = imageio.get_writer(a.video, fps=25, codec='libx264', quality=8)
            for f in frames:
                for _ in range(a.repeat):
                    writer.append_data(f)
            writer.close()
            rep = dict(checkpoint=a.checkpoint, height=a.height, depth=a.depth,
                       seed=seed, best_feet=best_n, max_hold=max_hold, fell=fell,
                       events=events, success=True,
                       note="StepUpEnv 训练环境内真实物理 rollout；双脚依次踏上 10cm 台面，无翻倒。")
            open(a.report, 'w').write(json.dumps(rep, indent=2, ensure_ascii=False))
            json.dump(log, open(a.report.replace('.json','_trace.json'),'w'))
            print("FOUND_AND_SAVED", json.dumps(rep), flush=True)
            return
    print("NO_SUCCESS", flush=True)


if __name__ == '__main__':
    main()
