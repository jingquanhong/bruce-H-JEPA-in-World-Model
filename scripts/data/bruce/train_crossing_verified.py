#!/usr/bin/env python3
"""PPO with complete transition traces and strict free-base crossing screens.

Run in the nudt Python environment. Height curriculum stages are separate runs;
only height=.08 and thickness=.08 count towards the requested final task.
"""
import argparse
import hashlib
import json
import os
import math
import platform
import random
import shutil
import signal
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn

from crossing_verified_env import VerifiedCrossingEnv, NOARM_URDF, REWARD_NAMES
from train_crossing_noarm_ppo import ActorCritic


class TemporalActorCritic(ActorCritic):
    """An exact conditional Gaussian policy with observable action memory.

    a_t = rho*a_(t-1) + (1-rho)*mu(s_t) + sqrt(1-rho^2)*sigma*z_t.
    Previous clipped raw action is part of the observation, so PPO evaluates
    the correct conditional density rather than treating correlated noise as
    independent samples. rho=0 is the original diagonal Gaussian policy.
    """
    def __init__(self, obs_dim, rho=0.):
        super().__init__(obs_dim)
        if not 0 <= rho < 1:
            raise ValueError('autoregressive rho must be in [0,1)')
        self.rho = rho

    def distribution(self, obs):
        d = super().distribution(obs)
        if not self.rho:
            return d
        return torch.distributions.Normal((1-self.rho)*d.mean + self.rho*obs[..., -10:],
                                          math.sqrt(1-self.rho**2)*d.scale)


def durable_replace(temp, dest):
    """Flush data before atomic replacement, then persist the directory entry."""
    with temp.open('rb') as f:
        os.fsync(f.fileno())
    temp.replace(dest)
    fd = os.open(str(dest.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    durable_replace(temp, path)


def timeout_bootstrap(reward, value_after, terminated, truncated, gamma):
    """Bootstrap a time limit from its terminal observation, never a reset state."""
    return reward + gamma * torch.where(truncated & ~terminated, value_after, torch.zeros_like(value_after))


class TraceWriter:
    """Lossless compressed, append-only blocks. Terminal frames precede reset."""
    def __init__(self, out, n, config):
        self.out = out
        self.n = n
        self.start_steps = np.zeros(n, dtype=np.int64)
        self.global_step = 0
        self.config = config
        (out / 'traces').mkdir(exist_ok=True)

    def block(self, iteration, frames, episode_rows):
        path = self.out / 'traces' / f'rollout_{iteration:06d}.h5'
        tmp = path.with_suffix('.partial')
        with h5py.File(tmp, 'w') as h:
            h.attrs['config'] = json.dumps(self.config)
            h.attrs['reward_components'] = json.dumps(REWARD_NAMES)
            h.attrs['control_dt_s'] = .02
            h.attrs['global_step_start'] = self.global_step
            h.attrs['outcome_codes'] = '0=ongoing,1=strict_screen_success,2=fall_or_bounds,3=collision_timeout,4=timeout,5=settle_curriculum_only'
            h.attrs['provenance'] = 'Actual Genesis physics transitions; root control force zero; poses set only at episode resets.'
            for k in frames[0]:
                data = np.stack([f[k] for f in frames])
                h.create_dataset(k, data=data, compression='gzip', compression_opts=1, shuffle=True,
                                 chunks=(min(len(data), 16), 1) + data.shape[2:])
        durable_replace(tmp, path)
        with (self.out / 'episodes.jsonl').open('a') as f:
            for row in episode_rows:
                f.write(json.dumps(row) + '\n')
            f.flush()
            os.fsync(f.fileno())
        self.global_step += len(frames)


def main(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'progress.jsonl').exists():
        raise FileExistsError('Use a new run directory; existing records are never overwritten')
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    cfg['reward_schema'] = 'v9_sole_frame_fix_progress_guard' if a.guided_reference else 'v7_COM_support_waypoints'
    cfg['policy_schema'] = 'observable_AR_gaussian' if a.autoregressive_rho else 'diagonal_gaussian'
    write_json(out / 'config.json', cfg)
    write_json(out / 'process.json', dict(training_pid=os.getpid(), started_unix=time.time()))
    source = out / 'source'
    source.mkdir(exist_ok=True)
    manifest = {}
    for name in ('train_crossing_verified.py', 'crossing_verified_env.py',
                 'train_crossing_noarm_ppo.py', 'rl_crossing_noarm_env.py',
                 'bruce_expert.py', 'standing_wbc.py', 'qualification.py', 'support_geometry.py',
                 'crossing_ik_prior.py', 'evaluate_crossing_verified.py',
                 'render_crossing_verified.py', 'export_crossing_episodes.py',
                 'monitor_crossing_verified.py', 'report_crossing_verified.py', 'test_crossing_verified.py',
                 'live_crossing_view.py', 'koala_actuator.py', 'guided_crossing_reference.py'):
        p = Path(__file__).with_name(name)
        shutil.copy2(p, source / name)
        manifest[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    urdf = Path(NOARM_URDF)
    manifest['urdf'] = dict(path=str(urdf), sha256=hashlib.sha256(urdf.read_bytes()).hexdigest())
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf).getroot()
    asset_dir = out / 'assets' / 'bruce'
    (asset_dir / 'urdf').mkdir(parents=True, exist_ok=True)
    (asset_dir / 'meshes').mkdir(exist_ok=True)
    shutil.copy2(urdf, asset_dir / 'urdf' / urdf.name)
    manifest['meshes'] = {}
    for mesh in root.findall('.//mesh'):
        path = (urdf.parent / mesh.get('filename')).resolve()
        manifest['meshes'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        shutil.copy2(path, asset_dir / 'meshes' / path.name)
    manifest['model_mass_kg'] = sum(float(m.get('value')) for m in root.findall('link/inertial/mass'))
    manifest['active_joints'] = [j.get('name') for j in root.findall('joint') if j.get('type') != 'fixed']
    manifest['gpu'] = torch.cuda.get_device_name()
    manifest['torch'] = torch.__version__
    manifest['platform'] = platform.platform()
    manifest['realism_limits'] = ['Nominal URDF mass/inertia, not measured after physical arm removal',
        'No identified thermal, battery-sag, backlash or flex model; not hardware-qualified',
        'No root actuators or external support; two simulated foot contacts, not four real switches']
    write_json(out / 'manifest.json', manifest)
    env = VerifiedCrossingEnv(n_envs=a.envs, seed=a.seed, height=a.height,
        thickness=a.thickness, center=a.center, body_height=a.body_height,
        max_steps=a.max_steps, randomize=not a.no_randomization, waypoints=a.waypoints,
        settle_reset_prob=a.settle_reset_prob, action_filter=a.action_filter,
        lift_curriculum=a.lift_curriculum, goal_obs_scale=a.goal_obs_scale, ik_prior=a.ik_prior,
        com_guidance=a.com_guidance, lead_left=a.lead_left, settle_action_gain=a.settle_action_gain,
        autoregressive_rho=a.autoregressive_rho, synergy_actions=a.synergy_actions,
        camera=a.live_viewer, render_env_idx=a.live_env if a.live_viewer else None,
        motor_realism=a.motor_realism, guided_reference=a.guided_reference,
        residual_scale=a.residual_scale)
    if a.motor_realism:
        from koala_actuator import PROFILE
        write_json(out/'actuator_profile.json', PROFILE)
    if a.guided_reference:
        np.savez(out/'guided_reference.npz', joint_targets=env.reference_plan.q.cpu().numpy(),
                 feet=env.reference_plan.feet.cpu().numpy(), base=env.reference_plan.base.cpu().numpy(),
                 com=env.reference_plan.com.cpu().numpy(), base_rpy=env.reference_plan.base_rpy.cpu().numpy(),
                 durations_s=env.reference_plan.duration.cpu().numpy())
        write_json(out/'reference_validation.json', dict(max_ik_error_m=env.reference_plan.max_ik_error_m,
                   max_foot_orientation_error_rad=env.reference_plan.max_foot_orientation_error_rad,
                   reference_scope='Joint IK hint only; sole support and dynamic balance are checked in actual physics',
                   durations_s=env.reference_plan.duration.cpu().tolist(),
                   root_actuation=False, hardware_qualified=False))
    if a.ik_prior:
        write_json(out / 'ik_prior_errors_m.json', env.reference_ik_errors)
        np.save(out / 'ik_prior_joint_references.npy', env.reference_table.cpu().numpy())
    write_json(out / 'controller.json', dict(
        control_dt_s=env.dt, scene_dt_s=.005, scene_substeps=10,
        torque_updates_per_action=4, requested_rigid_dt_s=.0005,
        root_force_limits=[0.] * 6, joint_torque_limit_nm=10.5,
        coupled_motor_torque_limit_nm=10.46, motor_torque_constant_nm_per_A=.35,
        joint_armature_kg_m2=.00182, kp=env.kp.cpu().tolist(), kd=env.kd.cpu().tolist(),
        static_wbc_feedforward_nm=env.ff.cpu().tolist(), action_scale_rad=env.scales.cpu().tolist(),
        nominal_joint_positions_rad=env.nominal.cpu().tolist(),
        guided_reference=a.guided_reference, motor_realism=a.motor_realism,
        policy_residual_scale=a.residual_scale,
        reference_transfer_fraction=.55 if a.guided_reference else None,
        measured_hip_roll_feedback=dict(com_position_gain=12.,com_velocity_gain=2.,
                                       imu_roll_gain=4.,imu_angular_gain=.5,torque_clip_Nm=2.) if a.guided_reference else None,
        joint_lower=env.lower.cpu().tolist(), joint_upper=env.upper.cpu().tolist(),
        action_filter_previous=1-a.action_filter, action_filter_current=a.action_filter,
        lead_foot='left' if a.lead_left else 'right', settle_residual_gain=a.settle_action_gain,
        action_matrix_rad=env.action_matrix.cpu().tolist(),
        motor_matrix_right=env.motor_r.cpu().tolist(), motor_matrix_left=env.motor_l.cpu().tolist(),
        root_pose_writes='episode reset only', success_dwell_s=1., success_upright_cos=.98,
        success_max_base_speed_m_s=.10, success_max_angular_speed_rad_s=.35,
        foot_geometry='all collision meshes, conservative transformed AABB corners',
        contact_sensors='two simulated vertical foot contact forces > 3N',
        pair_friction_rule='Genesis max of contacting geoms; floor nominal .85',
        reward_components=REWARD_NAMES, reward_definition='source/crossing_verified_env.py'))
    model = TemporalActorCritic(env.obs_dim, a.autoregressive_rho).to(env.device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, eps=1e-5)
    if a.resume:
        ckpt = torch.load(a.resume, weights_only=False, map_location=env.device)
        state = ckpt['model']
        if ckpt['obs_dim'] < env.obs_dim:
            state = dict(state)
            for key in ('actor.0.weight', 'critic.0.weight'):
                padded = torch.zeros_like(model.state_dict()[key])
                padded[:, :ckpt['obs_dim']] = state[key]
                state[key] = padded
        if a.waypoints and ckpt['config'].get('waypoints', False):
            ratio = ckpt['config'].get('goal_obs_scale', 1.) / a.goal_obs_scale
            for key in ('actor.0.weight', 'critic.0.weight'):
                state[key][:, 60:69] *= ratio
        if a.synergy_actions and not ckpt['config'].get('synergy_actions', False):
            # Preserve the warm-start joint-space mean and action-history
            # interpretation when changing to the coordinated action basis.
            old_matrix = torch.diag(env.scales)
            forward_map = torch.linalg.solve(env.action_matrix, old_matrix)
            inverse_map = torch.linalg.solve(old_matrix, env.action_matrix)
            state['actor.4.weight'] = forward_map @ state['actor.4.weight']
            state['actor.4.bias'] = forward_map @ state['actor.4.bias']
            for key in ('actor.0.weight', 'critic.0.weight'):
                state[key][:, 48:58] = state[key][:, 48:58] @ inverse_map
        model.load_state_dict(state)
        if a.resume_optimizer:
            opt.load_state_dict(ckpt['optimizer'])
    if a.initial_std:
        with torch.no_grad():
            model.log_std.fill_(np.log(a.initial_std))
    T, N = a.rollout, a.envs
    ob = torch.zeros((T, N, env.obs_dim), device=env.device)
    ac = torch.zeros((T, N, 10), device=env.device)
    logp = torch.zeros((T, N), device=env.device)
    vals, rews, dones = [torch.zeros_like(logp) for _ in range(3)]
    obs = env.obs.clone()
    writer = TraceWriter(out, N, cfg)
    started = time.monotonic()
    best_return = -float('inf')
    total_steps = 0
    iteration_done = 0
    stop = False
    stop_reason = 'requested_iterations_complete'
    highest_phase = 0
    last_progress_iteration = 0
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    def save(name):
        dest = out / name
        temp = dest.with_suffix('.tmp')
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), obs_dim=env.obs_dim,
                        config=cfg, iteration=iteration_done, environment_steps=total_steps,
                        screen_successes=env.total_screen_success, independent_eval_successes=None,
                        torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(),
                        numpy_rng_state=np.random.get_state(), python_rng_state=random.getstate()), temp)
        durable_replace(temp, dest)
    live_view = None
    if a.live_viewer:
        from live_crossing_view import LiveCrossingView
        live_view = LiveCrossingView(env, fps=a.live_fps, env_idx=a.live_env,
                                    control_log=out/'live_controls.jsonl', is_stopping=lambda: stop)
    try:
        for iteration in range(1, a.iterations + 1):
            if stop:
                stop_reason = 'signal_stop'
                break
            free = shutil.disk_usage(out).free
            used = sum(p.stat().st_size for p in (out / 'traces').glob('*.h5'))
            if free < a.reserve_gb * 2**30 or used > a.trace_budget_gb * 2**30:
                print('DISK_GUARD: saving checkpoint and stopping without deleting data', flush=True)
                stop_reason = 'disk_guard'
                break
            frames, episodes = [], []
            stats = dict(episodes=0, successes=0, curriculum_successes=0, falls=0, timeouts=0, collisions=0,
                         raw_transition_reward_sum=0.,
                         episode_return=0., max_x=-1., max_current=0.)
            with torch.no_grad():
                for t in range(T):
                    if stop or (live_view is not None and not live_view.before_step()):
                        stop = True
                        break
                    before = env.snapshot()
                    ob[t] = obs
                    dist = model.distribution(obs)
                    action = dist.sample()
                    ac[t] = action
                    logp[t] = dist.log_prob(action).sum(-1)
                    vals[t] = model.value(obs)
                    terminal_obs, reward, done, info = env.step(action)
                    if env.full_start.any():
                        phase_max = int(env.phase[env.full_start].max())
                        if phase_max > highest_phase or info['successes']:
                            highest_phase = max(highest_phase, phase_max)
                            last_progress_iteration = iteration
                    stats['raw_transition_reward_sum'] += float(reward.sum())
                    after = env.snapshot()
                    value_after = model.value(terminal_obs)
                    rews[t] = timeout_bootstrap(reward, value_after, env.last['terminated'], env.last['truncated'], a.gamma)
                    dones[t] = done
                    frame = {**{k: v for k, v in before.items()},
                             'next_qpos': after['qpos'], 'next_qvel': after['qvel'],
                             'action': action, 'reward': reward, **env.last}
                    frames.append({k: v.detach().cpu().numpy() for k, v in frame.items()})
                    # Index episode spans by stable env index and inclusive global transition range.
                    for j in done.nonzero().flatten().cpu().tolist():
                        end_step = writer.global_step + t
                        episodes.append(dict(episode_id=int(env.episode_id[j]), env=j,
                            start=int(writer.start_steps[j]), end=end_step, iteration=iteration,
                            outcome=int(env.last['outcome'][j]), return_=float(env.ep_reward[j]),
                            seconds=float(env.elapsed[j]) * env.dt, height=a.height,
                            collision=bool(env.hit[j]), final_x=float(env.state[0][j, 0])))
                        writer.start_steps[j] = end_step + 1
                    for k in ('episodes', 'successes', 'curriculum_successes', 'falls', 'timeouts', 'collisions', 'episode_return'):
                        stats[k] += info[k]
                    stats['max_x'] = max(stats['max_x'], info['max_x'])
                    stats['max_current'] = max(stats['max_current'], info['max_current'])
                    if float(env.last['root_control_force'].abs().max()) > 1e-7:
                        raise RuntimeError('Root actuation found: refusing to train assisted trajectories')
                    if live_view is not None:
                        live_view.update(iteration, t + 1, a.iterations)
                    obs = env.reset_done().clone()
                    if a.step_pause_ms:
                        # Wall-clock breathing room for the desktop; simulation dt stays .02s.
                        time.sleep(a.step_pause_ms / 1000.)
                if len(frames) < T:
                    # Keep every physical transition, but never optimize a
                    # partial rollout using unfilled tensors.
                    if frames:
                        writer.block(iteration, frames, episodes)
                        total_steps += len(frames)*N
                    stop_reason = 'interactive_or_signal_stop'
                    break
                advantages = torch.zeros_like(rews)
                gae = torch.zeros(N, device=env.device)
                next_value = model.value(obs)
                for t in reversed(range(T)):
                    nv = next_value if t == T - 1 else vals[t + 1]
                    delta = rews[t] + a.gamma * (1 - dones[t]) * nv - vals[t]
                    gae = delta + a.gamma * .95 * (1 - dones[t]) * gae
                    advantages[t] = gae
                returns = advantages + vals
            # The trace's iteration checkpoint generated the actions in this block.
            if stats['successes']:
                save(f'screen_candidate_before_update_{iteration:06d}.pt')
            writer.block(iteration, frames, episodes)
            del frames
            bobs, baction = ob.flatten(0, 1), ac.flatten(0, 1)
            blogp, badv, bret = logp.flatten(), advantages.flatten(), returns.flatten()
            badv = (badv - badv.mean()) / (badv.std() + 1e-8)
            kl_sum = ent_sum = vl_sum = 0.
            updates = 0
            for epoch in range(a.epochs):
                for ids in torch.randperm(T * N, device=env.device).chunk(a.minibatches):
                    d = model.distribution(bobs[ids])
                    lp = d.log_prob(baction[ids]).sum(-1)
                    ratio = (lp - blogp[ids]).exp()
                    policy_loss = -torch.minimum(ratio * badv[ids], ratio.clamp(.8, 1.2) * badv[ids]).mean()
                    value_loss = (model.value(bobs[ids]) - bret[ids]).square().mean()
                    entropy = d.entropy().sum(-1).mean()
                    loss = policy_loss + .5 * value_loss - a.entropy * entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite PPO loss')
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
                    with torch.no_grad():
                        logratio = lp - blogp[ids]
                        kl_sum += float((logratio.exp() - 1 - logratio).mean())
                    ent_sum += float(entropy.detach())
                    vl_sum += float(value_loss.detach())
                    updates += 1
                if kl_sum / max(1, updates) > .035:
                    break
            total_steps += T * N
            iteration_done = iteration
            mean_return = stats['episode_return'] / max(1, stats['episodes'])
            record = dict(iteration=iteration, environment_steps=total_steps,
                seconds=time.monotonic() - started, **stats,
                mean_episode_return=mean_return,
                rollout_reward=stats['raw_transition_reward_sum'] / (T * N),
                gae_adjusted_reward_mean=float(rews.mean()),
                successes_total=env.total_screen_success, episodes_total=env.total_episodes,
                highest_full_start_phase=highest_phase,
                iterations_since_stage_progress=iteration-last_progress_iteration,
                kl=kl_sum / updates, entropy=ent_sum / updates, value_loss=vl_sum / updates,
                free_gb=shutil.disk_usage(out).free / 2**30)
            with (out / 'progress.jsonl').open('a') as f:
                f.write(json.dumps(record) + '\n')
                f.flush()
                os.fsync(f.fileno())
            if stats['episodes'] and mean_return > best_return:
                best_return = mean_return
                save('best_reward.pt')
            if iteration % 10 == 0 or iteration == 1:
                print(json.dumps(record), flush=True)
            if iteration % a.latest_every == 0 or iteration == 1:
                save('latest.pt')
            if iteration % a.checkpoint_every == 0:
                save(f'checkpoint_{iteration:06d}.pt')
            if (a.guided_reference and a.stagnation_iterations > 0 and
                    iteration-last_progress_iteration >= a.stagnation_iterations):
                stop_reason = 'no_new_crossing_stage'
                print(json.dumps(dict(automatic_stop=stop_reason, iteration=iteration,
                                      highest_full_start_phase=highest_phase)), flush=True)
                break
    finally:
        save('latest.pt')
        write_json(out / 'summary.json', dict(iterations=iteration_done, environment_steps=total_steps,
            strict_screen_successes=env.total_screen_success, episodes=env.total_episodes,
            independent_eval_successes=None, seconds=time.monotonic() - started,
            stop_reason=stop_reason, highest_full_start_phase=highest_phase, config=cfg))
        if live_view is not None:
            live_view.finish()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--envs', type=int, default=256)
    p.add_argument('--iterations', type=int, default=800)
    p.add_argument('--rollout', type=int, default=64)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--minibatches', type=int, default=4)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--entropy', type=float, default=.003)
    p.add_argument('--gamma', type=float, default=.995)
    p.add_argument('--height', type=float, default=.08)
    p.add_argument('--thickness', type=float, default=.08)
    p.add_argument('--center', type=float, default=.14)
    p.add_argument('--body-height', type=float, default=.4)
    p.add_argument('--max-steps', type=int, default=400)
    p.add_argument('--seed', type=int, default=13)
    p.add_argument('--resume', type=Path)
    p.add_argument('--resume-optimizer', action='store_true')
    p.add_argument('--initial-std', type=float)
    p.add_argument('--no-randomization', action='store_true')
    p.add_argument('--waypoints', action='store_true', help='PPO end-effector waypoint shaping; no base actuation')
    p.add_argument('--settle-reset-prob', type=float, default=0.,
                   help='Near-goal resets teach settling; outcome 5 NEVER counts as full crossing')
    p.add_argument('--action-filter', type=float, default=.5)
    p.add_argument('--lift-curriculum', action='store_true',
                   help='Increment foot lift targets by 2cm; obstacle stays at configured full height')
    p.add_argument('--goal-obs-scale', type=float, default=5.)
    p.add_argument('--ik-prior', action='store_true', help='Geometric joint-reference prior plus PPO residual; root remains unactuated')
    p.add_argument('--com-guidance', action='store_true', help='Whole-body COM support objectives and dense foot tracking')
    p.add_argument('--lead-left', action='store_true')
    p.add_argument('--settle-action-gain', type=float, default=1.,
                   help='PPO residual gain after both landing phases; 0 uses nominal joint PD/WBC hold')
    p.add_argument('--autoregressive-rho', type=float, default=0.)
    p.add_argument('--synergy-actions', action='store_true', help='Coordinated flexion/forward/pitch leg action basis')
    p.add_argument('--reserve-gb', type=float, default=9.)
    p.add_argument('--trace-budget-gb', type=float, default=12.)
    p.add_argument('--checkpoint-every', type=int, default=100)
    p.add_argument('--latest-every', type=int, default=1,
                   help='Durably save latest weights/optimizer every N completed PPO iterations')
    p.add_argument('--step-pause-ms', type=float, default=0.,
                   help='Wall-clock pause between rollout steps; does not change simulation time')
    p.add_argument('--live-viewer', action='store_true',
                   help='Show the actual training scene with pause, single-step and save/stop controls')
    p.add_argument('--live-env', type=int, default=0, help='Training environment shown by the live camera')
    p.add_argument('--live-fps', type=float, default=10., help='Maximum live camera refresh rate')
    p.add_argument('--motor-realism', action='store_true', help='Motor-side speed/angle/torque-speed and burst-dose operating limits')
    p.add_argument('--guided-reference', action='store_true', help='Retimed IK reference with weight transfer before each foot lift')
    p.add_argument('--residual-scale', type=float, default=1., help='Scale policy residuals around the guided reference')
    p.add_argument('--stagnation-iterations', type=int, default=20,
                   help='Guided runs stop after this many iterations without a new full-start crossing stage; 0 disables')
    args = p.parse_args()
    if args.latest_every < 1 or args.checkpoint_every < 1 or args.step_pause_ms < 0:
        p.error('checkpoint intervals must be positive and step pause nonnegative')
    if not 0 <= args.live_env < args.envs or not 1 <= args.live_fps <= 30:
        p.error('live environment must be within --envs and live FPS must be between 1 and 30')
    main(args)
