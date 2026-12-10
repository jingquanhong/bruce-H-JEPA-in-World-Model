"""Matched skill-model extension: explicit observed35 at every H-JEPA level."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
T = ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'simulation'), str(ROOT / 'control')]
import bruce_hjepa as b
from bruce_macro_worldmodels import macro_config, equal_episode_dataset
from observed_geometry_grounding import foot_centers, aligned_targets


def physical_config(original, levels, action_space='skill_macro', profile='research_long'):
    cfg = macro_config(original, levels, action_space, profile)
    with open_dict(cfg):
        cfg.bruce_physical_identity_all_levels = True
    for level in range(2, levels + 1):
        spec = cfg[f'level{level}']
        with open_dict(spec.wm):
            spec.wm.use_proprio = True
            spec.wm.proprio_dim = 35
            spec.wm.proprio_emb_dim = 35
        spec.encoder = OmegaConf.create(dict(projector=dict(type='identity'),
            pixel_encoder=dict(encoder=dict(type='latent_mlp', input_dim=64, hidden_dim=128, output_dim=64, final_ln=False),
                               projector=dict(type='identity', output_dim=64)),
            proprio_encoder=dict(encoder=dict(type='identity', input_dim=35, output_dim=35), projector=dict(type='identity'))))
        with open_dict(spec.loss):
            spec.loss.proprio = dict(pred=dict(enabled=True, weight=3.))
        spec.predictor.projector = OmegaConf.create(dict(type='mlp'))
    return cfg


def grounded_forward(base, artifact):
    def forward(module, batch, stage, cfg, normalize_batch):
        result = base(module, batch, stage, cfg, normalize_batch=normalize_batch)
        model = module.model
        lengths = [model.get_level(k).target_length for k in range(1, model.num_levels + 1)]
        try:
            for k in range(1, model.num_levels + 1):
                model.get_level(k).target_length = None
            encoded = model.encode_hierarchical(batch, sparse_level1_encode=False)
        finally:
            for k, length in enumerate(lengths, 1):
                model.get_level(k).target_length = length
        stats = artifact['stats']['proprio']
        mean = batch['proprio_level1'].new_tensor(stats['mean'])
        std = batch['proprio_level1'].new_tensor(stats['std']).clamp_min(1e-6)
        raw = batch['proprio_level1'] * std + mean
        losses, feet = [], []
        for level in range(1, model.num_levels + 1):
            spec = cfg[f'level{level}']
            history, rollout = int(spec.wm.history_size), int(spec.wm.rollout_n)
            jepa = model.get_level(level)
            z, actions = encoded[f'embed_{level}'], encoded[f'action_{level}']
            roll = z[:, :history]
            for step in range(rollout):
                prediction = jepa.predict(roll[:, -history:], actions[:, step:step+history])[:, -1:]
                roll = torch.cat([roll, prediction], 1)
            state = roll[:, history:, -35:] * std + mean
            target = aligned_targets(raw, level, history, rollout).detach()
            losses.append(F.smooth_l1_loss((state-mean)/std.clamp_min(.01), (target-mean)/std.clamp_min(.01)))
            feet.append(F.smooth_l1_loss(foot_centers(state)/.02, foot_centers(target)/.02))
        result['physical_identity_observation_loss'] = torch.stack(losses).mean()
        result['physical_identity_foot_loss'] = torch.stack(feet).mean()
        result['loss'] = result['loss'] + result['physical_identity_observation_loss'] + result['physical_identity_foot_loss']
        return result
    return forward


def prepare(out):
    out.mkdir(exist_ok=False)
    parent = T / 'macro_worldmodels_v1'
    (out / 'data').symlink_to((parent / 'data').resolve(), target_is_directory=True)
    for name in ('data_audit.json', 'macro_sources.json'):
        shutil.copyfile(parent / name, out / name)
    for name, level in [('hierarchy', 3), ('flat', 1)]:
        exp = out / name
        exp.mkdir()
        (exp / 'data').symlink_to((parent / 'data').resolve(), target_is_directory=True)
        shutil.copyfile(parent / 'data_audit.json', exp / 'data_audit.json')
        origin = parent / name / f'l{level}_seed42/last.pt'
        previous = torch.load(origin, map_location='cpu', weights_only=False)
        cfg = b.config(level)
        b.seed_all(42)
        model, _ = b.create_world_model(cfg)
        state = model.state_dict()
        copied, reset = [], []
        for key in state:
            upper_new_semantics = name == 'hierarchy' and key.startswith(('jepas.1.encoder', 'jepas.2.encoder', 'jepas.1.predictor', 'jepas.2.predictor'))
            if not upper_new_semantics and key in previous['model_state'] and state[key].shape == previous['model_state'][key].shape:
                state[key] = previous['model_state'][key]
                copied.append(key)
            else:
                reset.append(key)
        previous.update(model_state=state, config=OmegaConf.to_container(cfg, resolve=True))
        torch.save(previous, exp / 'physical_transfer_seed.pt')
        (exp / 'transfer.json').write_text(json.dumps(dict(origin=str(origin), origin_sha256=b.digest(origin),
            copied_keys=copied, reset_keys=reset,
            reason='New64visual+35identity semantics at higherlevels; reset upperencoder/predictor, retain fine/action representations'), indent=2)+'\n')
    paths = [Path(__file__), ROOT / 'simulation/bruce_macro_worldmodels.py',
             ROOT / 'control/physical_skill_forecast.py', ROOT / 'control/observed_geometry_grounding.py',
             ROOT / 'simulation/bruce_hjepa.py']
    for name, level in [('hierarchy', 3), ('flat', 1)]:
        paths.append(parent / name / f'l{level}_seed42/last.pt')
    protocol = dict(frozen_sha256={str(p): b.digest(p) for p in paths},
        epochs=10, prior_epoch_provenance=104, source_partition='Unchanged macro156train/58val; never test',
        sampling='Identical8complete109frame windows per episode, repeated existingwindows disclosed',
        model_change='All Hlevels64visual+35identity observations; no learned coarse state decoder',
        flat_control='Same additional10epochs and auxiliary observation/foot losses; architecture unchanged',
        future_input='Known15D skill parameters and elapsed wall time only', horizon_s=2.,
        predeclared_validation_gate=dict(max_foot_RMSE_first096_m=.02, min_contact_accuracy=.9),
        no_physical_trials_unless_gate_passes=True, default_promoted=False, hardware=False, PPO=False, whole_project_complete=False)
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    for path in paths:
        if path.suffix == '.py':
            target = out / 'source_snapshot' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--stage', choices=['pipeline', 'hierarchy', 'flat'], default='pipeline')
    a = p.parse_args()
    out = a.out.resolve()
    if not out.is_relative_to((ROOT).parent) or not torch.cuda.is_available():
        raise RuntimeError('Workspace and private CUDA required')
    original_config = b.config
    b.config = lambda levels, action_space='skill_macro', profile='research_long': physical_config(original_config, levels, action_space, profile)
    if a.stage == 'pipeline':
        prepare(out)
        for name in ('hierarchy', 'flat'):
            (out / 'status.json').write_text(json.dumps(dict(stage='training_'+name, whole_project_complete=False))+'\n')
            with (out / (name+'_train.log')).open('x') as log:
                subprocess.run([sys.executable, str(Path(__file__)), '--out', str(out), '--stage', name],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        proto = relocate_recorded_paths(json.loads((out / 'protocol.json').read_text()))
        if any(b.digest(Path(p)) != v for p, v in proto['frozen_sha256'].items()):
            raise ValueError('Training frozen inputs changed')
        (out / 'status.json').write_text(json.dumps(dict(stage='training_complete', whole_project_complete=False))+'\n')
        return
    level = 3 if a.stage == 'hierarchy' else 1
    exp = out / a.stage
    transfer = exp / 'physical_transfer_seed.pt'
    artifact = torch.load(transfer, map_location='cpu', weights_only=False)['normalizer']
    sampling, original_dataset = [], b.dataset
    b.dataset = lambda directory, split, cfg: equal_episode_dataset(original_dataset, directory, split, cfg, sampling)
    b.hjepa_forward = grounded_forward(b.hjepa_forward, artifact)
    b.train(exp, epochs=10, levels=level, seed=42, batch_size=32, pretrained=transfer)
    (exp / 'sampling_audit.json').write_text(json.dumps(sampling, indent=2)+'\n')


if __name__ == '__main__':
    main()
