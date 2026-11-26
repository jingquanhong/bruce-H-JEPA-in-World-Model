#!/usr/bin/env python3
"""Independent, deterministic policy evaluation with fresh randomized starts."""
import argparse
import json
from pathlib import Path
import torch
from crossing_verified_env import VerifiedCrossingEnv
from train_crossing_verified import TraceWriter, write_json, TemporalActorCritic


def main(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    c = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = c['config']
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'evaluation.json').exists():
        raise FileExistsError(out)
    config = dict(cfg, evaluation=True, checkpoint=str(a.checkpoint.resolve()), seed=a.seed, envs=a.envs,
                  settle_reset_prob=0., no_randomization=False, out=str(out), action_selection='policy_mean')
    write_json(out / 'checkpoint_training_config.json', cfg)
    write_json(out / 'config.json', config)
    env = VerifiedCrossingEnv(n_envs=a.envs, seed=a.seed, height=cfg['height'],
        thickness=cfg['thickness'], center=cfg['center'], body_height=cfg['body_height'],
        max_steps=cfg['max_steps'], randomize=True, waypoints=cfg.get('waypoints', False),
        action_filter=cfg.get('action_filter', .5), lift_curriculum=cfg.get('lift_curriculum', False),
        goal_obs_scale=cfg.get('goal_obs_scale', 1.), ik_prior=cfg.get('ik_prior', False),
        com_guidance=cfg.get('com_guidance', False), lead_left=cfg.get('lead_left', False),
        settle_action_gain=cfg.get('settle_action_gain', 1.),
        autoregressive_rho=cfg.get('autoregressive_rho', 0.), synergy_actions=cfg.get('synergy_actions', False),
        motor_realism=cfg.get('motor_realism',False), guided_reference=cfg.get('guided_reference',False),
        residual_scale=cfg.get('residual_scale',1.))
    model = TemporalActorCritic(env.obs_dim, cfg.get('autoregressive_rho', 0.)).to(env.device)
    model.load_state_dict(c['model'])
    model.eval()
    writer = TraceWriter(out, a.envs, config)
    finished = torch.zeros(a.envs, dtype=torch.bool, device=env.device)
    first_results = []
    frames, episodes = [], []
    obs = env.obs.clone()
    block = 0
    with torch.no_grad():
        for t in range(cfg['max_steps']):
            before = env.snapshot()
            action = model.distribution(obs).mean
            _, reward, done, info = env.step(action)
            after = env.snapshot()
            frame = dict(before, next_qpos=after['qpos'], next_qvel=after['qvel'],
                         action=action, reward=reward, **env.last)
            frames.append({k: v.cpu().numpy() for k, v in frame.items()})
            for j in done.nonzero().flatten().cpu().tolist():
                row = dict(episode_id=int(env.episode_id[j]), env=j,
                    start=int(writer.start_steps[j]), end=t, iteration=block + 1,
                    outcome=int(env.last['outcome'][j]), return_=float(env.ep_reward[j]),
                    seconds=float(env.elapsed[j]) * env.dt, height=env.height,
                    collision=bool(env.hit[j]), final_x=float(env.state[0][j, 0]))
                episodes.append(row)
                writer.start_steps[j] = t + 1
                if not finished[j]:
                    first_results.append(row)
                finished[j] = True
            if float(env.last['root_control_force'].abs().max()) > 1e-7:
                raise RuntimeError('Root actuator force detected')
            obs = env.reset_done().clone()
            if len(frames) == 64 or finished.all():
                block += 1
                writer.block(block, frames, episodes)
                frames, episodes = [], []
            if finished.all():
                break
    successes = sum(r['outcome'] == 1 for r in first_results)
    report = dict(checkpoint=str(a.checkpoint.resolve()), seed=a.seed,
        trials=len(first_results), successes=successes, success_rate=successes / max(1, len(first_results)),
        task_dimensions_m=[.5, env.thickness, env.height],
        final_task=abs(env.height - .08) < 1e-6 and abs(env.thickness - .08) < 1e-6,
        controller='deterministic PPO mean, ten joint torques, zero root actuation',
        hardware_qualified=False, episodes=first_results)
    write_json(out / 'evaluation.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'episodes'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--envs', type=int, default=64)
    p.add_argument('--seed', type=int, default=1701)
    main(p.parse_args())
