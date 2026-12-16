"""Matched High-Level Model-Free PPO Baseline over the same Macro+Micro Option Space.

Unlike the archived end-to-end joint-level PPO checkpoints (0% strict qualification
after 3.28M steps), this baseline uses the exact same frozen WBC/rolling-contact
executor, the same macro options {cross, bypass}, and the same 3 bounded micro
capture-margin options {0, 1, 2} as H-JEPA, trained strictly on in-distribution
obstacles (box/round/triangular, h in {0.04, 0.06}) with clipped PPO updates.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[1]
for sub in ('simulation', 'control', 'tools'):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

REPORT = ROOT.parent / 'results/experiments/bruce_hjepa_finish_20261206/reliability64_report_v1/report.json'
DEFAULT_PPO_MODEL = ROOT.parent / 'models/bruce_hjepa_finish_20261206/ppo_highlevel_v1/policy.pt'

STATE_SCALE = np.array(
    [1.0] * 10 + [5.0] * 10 + [2.0] * 3 + [1.0] * 2 +
    [0.5] * 3 + [0.5] * 3 + [0.5] * 6 + [1.0] * 3,
    dtype=np.float32,
)
OBS_GEOM_SCALE = np.array([0.2, 0.2, 0.5, 0.5, 0.05], dtype=np.float32)


def macro_obs_from_context(context, actions):
    state = np.asarray(context[-1], dtype=np.float32) / STATE_SCALE
    geom = np.asarray(actions[0, 16:21], dtype=np.float32) / OBS_GEOM_SCALE
    return np.clip(np.concatenate([state, geom], axis=0), -10.0, 10.0)


def micro_obs_from_context(context, actions):
    state = np.asarray(context[-1], dtype=np.float32) / STATE_SCALE
    geom = np.asarray(actions[0, 16:21], dtype=np.float32) / OBS_GEOM_SCALE
    is_fwd = float(actions[0, 14] > 0.5)
    is_cross = float(actions[0, 15] > 0.5)
    is_rem = float((actions[0, 7] == 0.0) and (actions[0, 8] == 0.0))
    flags = np.array([is_fwd, is_cross, is_rem], dtype=np.float32)
    return np.clip(np.concatenate([state, geom, flags], axis=0), -10.0, 10.0)


def _ortho_mlp(in_dim, hidden, out_dim, last_gain=0.01):
    layers = [
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim),
    ]
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            gain = last_gain if i == len(layers) - 1 else np.sqrt(2.0)
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.constant_(layer.bias, 0.0)
    return nn.Sequential(*layers)


class HighLevelPPOPolicy(nn.Module):
    def __init__(self, macro_dim=45, micro_dim=48, hidden=64):
        super().__init__()
        self.macro_dim = macro_dim
        self.micro_dim = micro_dim
        self.macro_actor = _ortho_mlp(macro_dim, hidden, 2, last_gain=0.01)
        self.macro_critic = _ortho_mlp(macro_dim, hidden, 1, last_gain=1.0)
        self.micro_actor = _ortho_mlp(micro_dim, hidden, 3, last_gain=0.01)
        self.micro_critic = _ortho_mlp(micro_dim, hidden, 1, last_gain=1.0)

    def act_macro(self, obs_np, stochastic=False):
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        logits = self.macro_actor(x)
        value = self.macro_critic(x).squeeze(-1)
        dist = Categorical(logits=logits)
        action = dist.sample() if stochastic else logits.argmax(dim=-1)
        return (
            int(action.item()),
            float(dist.log_prob(action).item()),
            float(value.item()),
            logits[0].detach().cpu().tolist(),
        )

    def act_micro(self, obs_np, stochastic=False):
        x = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        logits = self.micro_actor(x)
        value = self.micro_critic(x).squeeze(-1)
        dist = Categorical(logits=logits)
        action = dist.sample() if stochastic else logits.argmax(dim=-1)
        return (
            int(action.item()),
            float(dist.log_prob(action).item()),
            float(value.item()),
            logits[0].detach().cpu().tolist(),
        )


def load_policy(path):
    ckpt = torch.load(Path(path), map_location='cpu', weights_only=False)
    policy = HighLevelPPOPolicy(
        macro_dim=int(ckpt.get('macro_dim', 45)),
        micro_dim=int(ckpt.get('micro_dim', 48)),
        hidden=int(ckpt.get('hidden', 64)),
    )
    policy.load_state_dict(ckpt['state_dict'])
    policy.eval()
    return policy, ckpt


def run_ppo_sim_episode(arguments_path, out_dir, policy_path, stochastic=False, seed_offset=0):
    """Execute one MuJoCo episode using HighLevelPPOPolicy for both macro and micro decisions."""
    import bruce_common_capture_model_sim as common
    import bruce_macro_route_sim as route_sim
    import bruce_robust_event_capture_sim as robust_cap
    import bruce_step_worldmodel as w_mod

    policy, _ = load_policy(policy_path)
    if stochastic:
        torch.manual_seed(int(seed_offset) + 1337)
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    trace_path = out / 'ppo_trace.jsonl'
    trace_rows = []

    def _log_trace(row):
        trace_rows.append(row)

    class PPOMacroRuntime:
        def __init__(self, folder, architecture):
            self.policy = policy

        def forecast(self, context, proprio, pixels, candidates):
            obs = macro_obs_from_context(context, candidates)
            with torch.no_grad():
                act, lp, val, logits = self.policy.act_macro(obs, stochastic=stochastic)
            _log_trace({
                'kind': 'macro',
                'obs': obs.tolist(),
                'action': act,
                'log_prob': lp,
                'value': val,
                'logits': logits,
            })
            scores = np.array([1.0, 1.0], dtype=np.float64)
            scores[act] = 0.0
            return {'ppo_scores': scores, 'ppo_logits': np.asarray(logits, dtype=np.float64)}

    def ppo_route_score(predictions, actions):
        return predictions['ppo_scores'], np.zeros(len(actions), dtype=np.float64)

    class PPOStepRuntime:
        def __init__(self, folder, architecture, **kwargs):
            self.policy = policy

        def forecast(self, context, proprio, pixels, actions):
            obs = micro_obs_from_context(context, actions)
            with torch.no_grad():
                act, lp, val, logits = self.policy.act_micro(obs, stochastic=stochastic)
            _log_trace({
                'kind': 'micro',
                'obs': obs.tolist(),
                'action': act,
                'log_prob': lp,
                'value': val,
                'logits': logits,
            })
            scores = np.ones(len(actions), dtype=np.float64)
            scores[act] = 0.0
            return {'ppo_scores': scores, 'ppo_logits': np.asarray(logits, dtype=np.float64)}

        @staticmethod
        def score(predictions, actions):
            return predictions['ppo_scores'], np.zeros(len(actions), dtype=np.float64)

    orig_macro_rt = route_sim.macro.Runtime
    orig_macro_score = route_sim.macro.route_score
    orig_bypass_cls = common.executor.LateralCaptureBypass
    orig_common_run = common.run_matched
    orig_phase_rt = robust_cap.PhaseAwareRuntime
    orig_robust_main = robust_cap.main
    orig_w_rt = w_mod.StepRuntime

    def ppo_run_matched():
        common.known.compact.CompactCrossTasks = common.posture.PostureTransitionTasks
        common.known.FAMILY = common.FAMILY
        common.known.SCHEMA = common.SCHEMA
        common.known.a.skill_action = common.posture.action_vector
        return common.known.main()

    def ppo_robust_main():
        robust_cap.margin.worldmodel.SCHEMA = robust_cap.SCHEMA
        robust_cap.base.SCHEMA = robust_cap.SCHEMA
        orig_sr = robust_cap.margin.worldmodel.StepRuntime
        robust_cap.margin.worldmodel.StepRuntime = PPOStepRuntime
        robust_cap.base.WorldModelTasks = robust_cap.RobustEventCaptureTasks
        robust_cap.base.StepSupervisor = robust_cap.RobustEventSupervisor
        try:
            robust_cap.base.main()
        finally:
            robust_cap.margin.worldmodel.StepRuntime = orig_sr

    route_sim.macro.Runtime = PPOMacroRuntime
    route_sim.macro.route_score = ppo_route_score
    route_sim.METHOD = 'hierarchy'
    route_sim.MODELS = Path(policy_path).parent
    common.executor.LateralCaptureBypass = route_sim.MacroRouteTasks
    common.run_matched = ppo_run_matched
    robust_cap.PhaseAwareRuntime = PPOStepRuntime
    robust_cap.main = ppo_robust_main
    w_mod.StepRuntime = PPOStepRuntime

    old_argv = list(sys.argv)
    sys.argv = [
        sys.argv[0],
        '--arguments', str(arguments_path),
        '--out', str(out),
        '--method', 'hierarchy',
        '--models', str(Path(policy_path).parent),
    ]
    try:
        common.main()
    finally:
        sys.argv = old_argv
        w_mod.StepRuntime = orig_w_rt
        route_sim.macro.Runtime = orig_macro_rt
        route_sim.macro.route_score = orig_macro_score
        common.executor.LateralCaptureBypass = orig_bypass_cls
        common.run_matched = orig_common_run
        robust_cap.PhaseAwareRuntime = orig_phase_rt
        robust_cap.main = orig_robust_main

        if out.exists() and trace_rows:
            trace_path.write_text(''.join(json.dumps(row) + '\n' for row in trace_rows))
        res_path = out / 'result.json'
        if res_path.exists():
            r = relocate_recorded_paths(json.loads(res_path.read_text()))
            r.setdefault('strategy', {}).update(
                end_to_end_autonomous_hjepa=False,
                macro_route_method='ppo',
                micro_step_method='ppo',
                step_method='ppo',
                learned_route_selection=True,
                observed_height_rule_used_by_learned_routes=False,
                ppo_highlevel_policy=str(policy_path),
                route_policy='High-level model-free PPO policy over identical macro+micro option space',
            )
            res_path.write_text(json.dumps(r, indent=2) + '\n')


def _load_base_args(base_route):
    rows = relocate_recorded_paths(json.loads(REPORT.read_text()))['cumulative_results']
    row = next(r for r in rows if r['method'] == 'hierarchy' and r['success'] and r['route'] == base_route)
    return relocate_recorded_paths(json.loads(Path(row['arguments']).read_text()))


def _run_worker_episode(task):
    env = dict(
        os.environ,
        BRUCE_PYTHON=sys.executable,
        PYTHONHASHSEED='0',
        OMP_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        PYTHONPATH=str(ROOT),
    )
    cmd = [
        sys.executable,
        str(ROOT / 'simulation/bruce_gpu_exec.py'),
        sys.executable,
        str(Path(__file__).resolve()),
        '--eval-episode',
        '--arguments', str(task['arg_path']),
        '--out', str(task['run_dir']),
        '--policy', str(task['policy_path']),
        '--seed-offset', str(task['seed_offset']),
    ]
    if task.get('stochastic'):
        cmd.append('--stochastic')
    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    task['log_path'].write_text(proc.stdout)
    res_path = task['run_dir'] / 'result.json'
    result = json.loads(res_path.read_text()) if res_path.is_file() else {}
    trace_path = task['run_dir'] / 'ppo_trace.jsonl'
    trace = [json.loads(l) for l in trace_path.read_text().splitlines() if l.strip()] if trace_path.is_file() else []
    jsonl = task['run_dir'] / 'macro_route_decisions.jsonl'
    route_info = json.loads(jsonl.read_text().splitlines()[0]) if jsonl.is_file() and jsonl.read_text().strip() else {}
    return {
        'task': task,
        'returncode': proc.returncode,
        'success': bool(result.get('success', False)),
        'outcome': result.get('outcome', 'error'),
        'max_tilt_deg': float(result.get('max_tilt_deg') or 20.0),
        'route_selected': route_info.get('route'),
        'trace': trace,
    }


def train_ppo(out_dir, iterations=8, episodes_per_iter=12, workers=6, seed=42, lr=3e-3, clip_eps=0.2, ppo_epochs=6):
    from obstacle_shapes import shape_spec

    torch.manual_seed(seed)
    np.random.seed(seed)
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    work_dir = ROOT.parent / 'results/runs' / f'{out.name}_train_rollouts'
    work_dir.mkdir(parents=True, exist_ok=True)

    policy = HighLevelPPOPolicy(macro_dim=45, micro_dim=48, hidden=64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    policy_path = out / 'policy.pt'

    def save_ckpt(iteration, history):
        torch.save({
            'state_dict': policy.state_dict(),
            'macro_dim': 45,
            'micro_dim': 48,
            'hidden': 64,
            'iteration': iteration,
            'seed': seed,
            'train_families': ['box', 'round', 'triangular'],
            'train_heights': [0.04, 0.06],
            'history': history,
        }, policy_path)

    base_cross = _load_base_args('cross')
    base_bypass = _load_base_args('bypass')
    train_families = ['box', 'round', 'triangular']
    history = []
    t0 = time.monotonic()

    save_ckpt(0, history)
    for it in range(1, iterations + 1):
        tasks = []
        for ep in range(episodes_per_iter):
            is_high = (ep % 2 == 1)
            fam = train_families[(ep // 2 + it) % len(train_families)]
            h = 0.060 if is_high else 0.040
            base_route = 'bypass' if is_high else 'cross'
            base_payload = base_bypass if is_high else base_cross
            ep_seed = 70000 + it * 100 + ep
            spec = shape_spec(fam, height=h, depth=0.05, near=0.08, width=base_payload.get('obstacle_width', 0.5))
            spec_path = work_dir / f'it{it:02d}_ep{ep:02d}_spec.json'
            spec_path.write_text(json.dumps(spec, indent=2) + '\n')
            run_dir = work_dir / f'it{it:02d}_ep{ep:02d}'
            arg_path = work_dir / f'it{it:02d}_ep{ep:02d}_args.json'
            payload = dict(base_payload)
            payload.update(
                out=str(run_dir),
                seed=ep_seed,
                height=h,
                depth=0.05,
                near=0.08,
                friction=0.80,
                obstacle_spec=str(spec_path),
                step_route='auto',
                video=True,
            )
            arg_path.write_text(json.dumps(payload, indent=2) + '\n')
            tasks.append({
                'arg_path': arg_path,
                'run_dir': run_dir,
                'log_path': work_dir / f'it{it:02d}_ep{ep:02d}.log',
                'policy_path': policy_path,
                'stochastic': True,
                'seed_offset': ep_seed,
                'expected_route': base_route,
                'family': fam,
                'height': h,
            })

        episodes = []
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_worker_episode, t) for t in tasks]
            for fut in as_completed(futs):
                episodes.append(fut.result())

        macro_obs, macro_act, macro_old_lp, macro_ret, macro_val = [], [], [], [], []
        micro_obs, micro_act, micro_old_lp, micro_ret, micro_val = [], [], [], [], []
        ep_rewards = []
        n_ok = 0
        n_route_ok = 0

        for ep in episodes:
            n_micro = sum(1 for row in ep['trace'] if row['kind'] == 'micro')
            tilt_pen = 0.25 * min(ep['max_tilt_deg'], 20.0) / 15.0
            eff_pen = 0.015 * n_micro
            if ep['success']:
                r_ep = 1.0 - tilt_pen - eff_pen
                n_ok += 1
            else:
                r_ep = -1.0 - tilt_pen
            if ep['route_selected'] == ep['task']['expected_route']:
                n_route_ok += 1
            ep_rewards.append(r_ep)

            micro_rows = [row for row in ep['trace'] if row['kind'] == 'micro']
            macro_rows = [row for row in ep['trace'] if row['kind'] == 'macro']
            for row in macro_rows:
                macro_obs.append(row['obs'])
                macro_act.append(row['action'])
                macro_old_lp.append(row['log_prob'])
                macro_val.append(row['value'])
                macro_ret.append(r_ep)
            for idx, row in enumerate(micro_rows):
                dist_from_end = len(micro_rows) - 1 - idx
                micro_obs.append(row['obs'])
                micro_act.append(row['action'])
                micro_old_lp.append(row['log_prob'])
                micro_val.append(row['value'])
                micro_ret.append(r_ep * (0.98 ** dist_from_end))

        if not macro_obs and not micro_obs:
            raise RuntimeError(f"PPO iteration {it} produced zero decisions; check logs in {work_dir}")
        policy.train()
        total_loss_val = 0.0
        for _ in range(ppo_epochs):
            optimizer.zero_grad()
            loss = torch.tensor(0.0)
            if macro_obs:
                obs_t = torch.tensor(macro_obs, dtype=torch.float32)
                act_t = torch.tensor(macro_act, dtype=torch.long)
                old_lp_t = torch.tensor(macro_old_lp, dtype=torch.float32)
                ret_t = torch.tensor(macro_ret, dtype=torch.float32)
                val_old_t = torch.tensor(macro_val, dtype=torch.float32)
                adv = ret_t - val_old_t
                if len(adv) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                logits = policy.macro_actor(obs_t)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_t)
                ratio = torch.exp(new_lp - old_lp_t)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                v_pred = policy.macro_critic(obs_t).squeeze(-1)
                loss = loss + (-torch.min(surr1, surr2).mean() + 0.5 * ((v_pred - ret_t) ** 2).mean() - 0.02 * dist.entropy().mean())
            if micro_obs:
                obs_t = torch.tensor(micro_obs, dtype=torch.float32)
                act_t = torch.tensor(micro_act, dtype=torch.long)
                old_lp_t = torch.tensor(micro_old_lp, dtype=torch.float32)
                ret_t = torch.tensor(micro_ret, dtype=torch.float32)
                val_old_t = torch.tensor(micro_val, dtype=torch.float32)
                adv = ret_t - val_old_t
                if len(adv) > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
                logits = policy.micro_actor(obs_t)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_t)
                ratio = torch.exp(new_lp - old_lp_t)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                v_pred = policy.micro_critic(obs_t).squeeze(-1)
                loss = loss + (-torch.min(surr1, surr2).mean() + 0.5 * ((v_pred - ret_t) ** 2).mean() - 0.02 * dist.entropy().mean())
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            total_loss_val = float(loss.item())

        policy.eval()
        rec = {
            'iteration': it,
            'episodes': len(episodes),
            'successes': n_ok,
            'success_rate': n_ok / max(1, len(episodes)),
            'route_match_rate': n_route_ok / max(1, len(episodes)),
            'mean_reward': float(np.mean(ep_rewards)),
            'loss': total_loss_val,
            'macro_steps': len(macro_obs),
            'micro_steps': len(micro_obs),
            'wall_s': round(time.monotonic() - t0, 1),
        }
        history.append(rec)
        save_ckpt(it, history)
        print(f"[PPO iter {it}/{iterations}] {json.dumps(rec)}", flush=True)

    summary = {
        'model_path': str(policy_path),
        'iterations': iterations,
        'episodes_per_iter': episodes_per_iter,
        'total_training_episodes': iterations * episodes_per_iter,
        'train_families': train_families,
        'train_heights_m': [0.04, 0.06],
        'ood_leakage': False,
        'archived_low_level_ppo_strict_successes': 0,
        'history': history,
        'final_train_success_rate': history[-1]['success_rate'] if history else 0.0,
        'final_train_route_match_rate': history[-1]['route_match_rate'] if history else 0.0,
    }
    (out / 'training_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Saved high-level PPO policy:', policy_path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--eval-episode', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arguments', type=Path)
    parser.add_argument('--policy', type=Path, default=DEFAULT_PPO_MODEL)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--iterations', type=int, default=8)
    parser.add_argument('--episodes-per-iter', type=int, default=12)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.train:
        train_ppo(
            args.out,
            iterations=args.iterations,
            episodes_per_iter=args.episodes_per_iter,
            workers=args.workers,
            seed=args.seed,
        )
    elif args.eval_episode:
        if args.arguments is None:
            raise ValueError('--arguments required for --eval-episode')
        run_ppo_sim_episode(
            args.arguments,
            args.out,
            args.policy,
            stochastic=args.stochastic,
            seed_offset=args.seed_offset,
        )
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
