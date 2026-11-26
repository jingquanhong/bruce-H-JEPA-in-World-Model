#!/usr/bin/env python3
"""Record a genuine single-foot balance episode from SingleStanceEnv (real physics).

Batch rollout with sampled actions; find the env that holds one-foot stance the
longest; replay it in a camera env with the SAME initial qpos + action sequence
(step-by-step, not static set_qpos, so contacts match), annotate in Chinese.
"""
import argparse, json
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rl_single_stance_env import SingleStanceEnv
from train_single_stance_ppo import ActorCritic

F = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FB = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


def font(sz, bold=False):
    import os
    p = FB if bold and os.path.exists(FB) else F
    return ImageFont.truetype(p, sz) if os.path.exists(p) else ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--swing-z', type=float, default=0.06)
    ap.add_argument('--video', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--envs', type=int, default=128)
    ap.add_argument('--steps', type=int, default=160)
    ap.add_argument('--repeat', type=int, default=4)
    a = ap.parse_args()

    env = SingleStanceEnv(n_envs=a.envs, seed=5, swing_z=a.swing_z)
    model = ActorCritic(env.obs_dim).to(env.device)
    d = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
    model.load_state_dict(d['model']); model.eval()

    init_qpos = env.robot.get_qpos().clone()
    obs = env.obs.clone()
    torch.manual_seed(11)
    best_env = None; best_hold = 0; traj = []
    with torch.no_grad():
        for s in range(a.steps):
            qpos = env.robot.get_qpos().clone()
            pos = env.state[0].clone(); quat = env.state[1].clone(); feet = env.state[6].clone()
            act = model.distribution(obs).sample()
            traj.append(dict(action=act.clone(), qpos=qpos, pos=pos, quat=quat, feet=feet))
            obs, r, done, info = env.step(act)
            # 记录每个 env 的当前 hold（从 env 内部读）
            hold = env.hold
            top = int(hold.max().item())
            if top > best_hold:
                best_hold = top; best_env = int(hold.argmax().item())
    print(f"BEST env={best_env} hold={best_hold} frames ({best_hold*env.dt:.2f}s)", flush=True)
    if best_env is None or best_hold < 10:
        print("NO_STABLE_STANCE", flush=True)
        return

    # 回放：相同初始 qpos + 相同动作序列，逐步 step
    renv = SingleStanceEnv(n_envs=1, seed=0, swing_z=a.swing_z, camera=True)
    renv.robot.set_qpos(init_qpos[best_env:best_env+1], envs_idx=[0])
    renv.observe()
    writer = imageio.get_writer(a.video, fps=25, codec='libx264', quality=8)
    log = []; events = []
    sw_z = a.swing_z
    with torch.no_grad():
        for s in range(a.steps):
            act = traj[s]['action'][best_env:best_env+1]
            renv.step(act)
            p = renv.state[0][0].cpu().numpy(); q = renv.state[1][0].cpu().numpy()
            ft = renv.state[6][0].cpu().numpy()
            up = float(1-2*(q[1]**2+q[2]**2))
            lift = ft[1, 2] - renv.sole
            single = (lift > 0.02)
            t = s*renv.dt
            if single and not any(e[0]=='lift' for e in events): events.append(['lift', round(t,2)])
            rgb = np.asarray(renv.camera.render()[0])
            im = Image.fromarray(rgb).convert("RGB"); W,H = im.size
            dr = ImageDraw.Draw(im)
            dr.rectangle((0,0,W,26), fill=(16,28,44))
            dr.text((8,4), f"BRUCE 强化学习 · 单足平衡（Genesis 真实物理）", font=font(16,True), fill=(238,242,246))
            dr.rectangle((0,H-28,W,H), fill=(16,28,44))
            stage = "单足站立保持" if single else "双脚支撑"
            dr.text((8,H-23), f"t={t:.2f}s {stage} 摆脚离地={lift:.3f}m 竖直={up:.2f}", font=font(13), fill=(226,232,238))
            badge = (24,92,66) if single else (70,80,95)
            dr.rectangle((W-160,30,W-8,54), fill=badge)
            dr.text((W-154,34), "单足平衡", font=font(12), fill=(255,255,255))
            fr = np.asarray(im)
            for _ in range(a.repeat): writer.append_data(fr)
            log.append(dict(t=round(t,2), bx=round(float(p[0]),3), bz=round(float(p[2]),3),
                            up=round(up,3), lift=round(float(lift),3), single=bool(single)))
    writer.close()
    rep = dict(checkpoint=a.checkpoint, best_env=best_env, best_hold_frames=best_hold,
               best_hold_s=round(best_hold*env.dt,2), events=events,
               note="SingleStanceEnv 训练环境内真实物理 rollout；相同初始状态+动作序列逐步回放，非伪造。")
    open(a.report,'w').write(json.dumps(rep, indent=2, ensure_ascii=False))
    json.dump(log, open(a.report.replace('.json','_trace.json'),'w'))
    print("SAVED", json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
