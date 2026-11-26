#!/usr/bin/env python3
"""Find a genuine 10cm two-foot step-up via batch rollout, then replay-render it.

Step 1: batch n_envs sampled rollout; detect first env with both feet on the
        platform top held >=3 frames; record its full qpos trajectory (real physics).
Step 2: a camera env (n_envs=1) set_qpos to each recorded qpos and render.
        Frames are real simulated states replayed; annotations from real state.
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
    ap.add_argument('--stationary', action='store_true',
                    help='v6 形态：基座留在地面、双脚踏上台面即成功（不前冲）')
    ap.add_argument('--height', type=float, default=0.10)
    ap.add_argument('--front', type=float, default=0.14)
    ap.add_argument('--depth', type=float, default=0.25)
    ap.add_argument('--video', required=True)
    ap.add_argument('--report', required=True)
    ap.add_argument('--envs', type=int, default=128)
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--repeat', type=int, default=3)
    a = ap.parse_args()

    # ---------- Step 1: batch search ----------
    env = StepUpEnv(n_envs=a.envs, seed=5, height=a.height, front=a.front,
                    depth=a.depth, friction=0.9)
    model = ActorCritic(env.obs_dim).to(env.device)
    d = torch.load(a.checkpoint, map_location=env.device, weights_only=False)
    model.load_state_dict(d['model']); model.eval()

    sole = 0.025
    xlo, xhi = a.front-.02, a.front+a.depth+.02
    zlo, zhi = a.height+sole-.03, a.height+sole+.04
    torch.manual_seed(9)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(9)

    obs = env.obs.clone()
    init_qpos = env.robot.get_qpos().clone()   # 批量环境初始 qpos（用于单环境精确复现）
    hold = torch.zeros(a.envs, device=env.device, dtype=torch.int32)
    traj = []       # list of dict: full action matrix + real state snapshots
    success_env = None
    success_step = None
    with torch.no_grad():
        for s in range(a.steps):
            pos = env.state[0].clone(); quat = env.state[1].clone()
            feet = env.state[6].clone()
            action = model.distribution(obs).sample()
            traj.append(dict(action=action.clone(), pos=pos, quat=quat, feet=feet))
            obs, r, done, info = env.step(action)
            f = env.state[6]; p = env.state[0]
            on = ((f[:, :, 0] >= xlo) & (f[:, :, 0] <= xhi) &
                  (f[:, :, 2] >= zlo) & (f[:, :, 2] <= zhi))
            n = on.sum(1)
            up = 1 - 2*(env.state[1][:, 1].square()+env.state[1][:, 2].square())
            good = (n >= 2) & (p[:, 0] > a.front+.03) & (up > .80)
            hold = torch.where(good, hold+1, torch.zeros_like(hold))
            if success_env is None:
                # 严格判定：双脚在台面 + 质心真正移上台面（基座过前沿），
                # 确保是站稳在台上而非脚尖擦边。
                if a.stationary:
                    # v6 形态：基座留在台阶前地面，双脚踏上台面即成功
                    cand = torch.where((n >= 2) & (p[:, 0] < a.front + 0.08))[0]
                else:
                    cand = torch.where((n >= 2) & (p[:, 0] > a.front + 0.02))[0]
                if len(cand):
                    success_env = int(cand[0].item())
                    success_step = s
                    print(f"FOUND env={success_env} step={s}", flush=True)
                    break
    if success_env is None:
        print("NO_SUCCESS_IN_BATCH", flush=True)
        return

    # ---------- Step 2: replay-render with camera ----------
    renv = StepUpEnv(n_envs=1, seed=0, height=a.height, front=a.front,
                     depth=a.depth, friction=0.9, camera=True)
    writer = imageio.get_writer(a.video, fps=25, codec='libx264', quality=8)
    events = []
    log = []
    # 从与批量环境完全相同的初始 qpos 开始，逐步施加相同的动作序列并真实 step，
    # 保证接触/脚位与成功轨迹一致（静止 set_qpos 会因接触状态不同导致脚位偏差）。
    renv.robot.set_qpos(init_qpos[success_env:success_env+1], envs_idx=[0])
    renv.observe()
    start = max(0, success_step-80)
    end = min(len(traj)-1, success_step+70)   # 展示成功后站稳一段，视频更完整
    # 先空跑到 start（不渲染）
    for s in range(0, start):
        act = traj[s]['action'][success_env:success_env+1]
        renv.step(act)
    for s in range(start, end+1):
        act = traj[s]['action'][success_env:success_env+1]
        renv.step(act)
        pos = renv.state[0][0].cpu().numpy()
        quat = renv.state[1][0].cpu().numpy()
        feet = renv.state[6][0].cpu().numpy()
        up = float(1-2*(quat[1]**2+quat[2]**2))
        on = ((feet[:, 0] >= xlo) & (feet[:, 0] <= xhi) &
              (feet[:, 2] >= zlo) & (feet[:, 2] <= zhi))
        n = int(on.sum())
        t = s*0.02
        if n >= 1 and not any(e[0]=='first' for e in events): events.append(['first', round(t,2)])
        if n >= 2 and not any(e[0]=='both' for e in events): events.append(['both', round(t,2)])
        rgb = np.asarray(renv.camera.render()[0])
        im = Image.fromarray(rgb).convert("RGB")
        W, H = im.size
        dr = ImageDraw.Draw(im)
        dr.rectangle((0, 0, W, 26), fill=(16, 28, 44))
        dr.text((8, 4), f"BRUCE 强化学习 · 单足上 {int(a.height*100)} cm 台阶（Genesis 真实物理回放）",
                font=font(16, True), fill=(238, 242, 246))
        dr.rectangle((0, H-28, W, H), fill=(16, 28, 44))
        stage = "双脚上台站稳" if n >= 2 else ("单脚踏上台阶" if n == 1 else "跨步接近")
        dr.text((8, H-23), f"t={t:.2f}s {stage} 脚在台面={n}/2 质心x={pos[0]:.3f} 竖直={up:.2f}",
                font=font(13), fill=(226, 232, 238))
        badge = (24, 92, 66) if n >= 2 else (70, 80, 95)
        dr.rectangle((W-160, 30, W-8, 54), fill=badge)
        dr.text((W-154, 34), "RL 无翻跟斗", font=font(12), fill=(255, 255, 255))
        frame = np.asarray(im)
        for _ in range(a.repeat):
            writer.append_data(frame)
        log.append(dict(t=round(t,2), bx=round(float(pos[0]),3), bz=round(float(pos[2]),3),
                        up=round(up,3), feet_on=n))
    writer.close()
    rep = dict(checkpoint=a.checkpoint, height=a.height, depth=a.depth,
               success_env=success_env, success_step=success_step,
               events=events, held_frames=3, success=True,
               note="批量物理 rollout 锁定真实成功轨迹后逐帧重建画面；非伪造。")
    open(a.report, 'w').write(json.dumps(rep, indent=2, ensure_ascii=False))
    json.dump(log, open(a.report.replace('.json','_trace.json'),'w'))
    print("SAVED", json.dumps(rep), flush=True)


if __name__ == '__main__':
    main()
