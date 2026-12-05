"""Matched fixed40epoch JEPA block-prediction experiment on train/val only."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/data/bruce')]
import bruce_hjepa as b
from bruce_macro_worldmodels import equal_episode_dataset
from skill_block_predictor import SkillBlockPredictor, training_view
from observed_geometry_grounding import foot_centers


def cache(root, name, model, cfg, artifact, device):
    audits = []
    for split in ('train', 'val'):
        ds = equal_episode_dataset(b.dataset, root/'data', split, cfg, audits)
        targets = {k: [] for k in (range(2, 4) if name=='hierarchy' else [1])}
        loader = torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)
        lengths = [model.get_level(k).target_length for k in range(1, model.num_levels+1)]
        try:
            for k in range(1, model.num_levels+1):
                model.get_level(k).target_length = None
            for batch in loader:
                normalized = b.normalize(batch, artifact, device)
                with torch.no_grad():
                    encoded = model.encode_hierarchical(normalized, sparse_level1_encode=False)
                    for level in targets:
                        steps = int(cfg[f'level{level}'].wm.rollout_n)
                        z, a = encoded[f'embed_{level}'], encoded[f'action_{level}']
                        view = training_view(z, a, batch['action_level1'].to(device), level, steps)
                        rows = {key: value.cpu() for key,value in view.items()}
                        targets[level].append(rows)
        finally:
            for k, length in enumerate(lengths, 1):
                model.get_level(k).target_length = length
        values = {level: {key: torch.cat([row[key] for row in parts]) for key in parts[0]} for level, parts in targets.items()}
        torch.save(values, root/name/f'{split}_latent_cache.pt')
    (root/name/'sampling_audit.json').write_text(json.dumps(audits, indent=2)+'\n')


def train(root, name):
    torch.set_num_threads(2)
    b.seed_all(42)
    levels = 3 if name=='hierarchy' else 1
    parent = T/f'physical_hierarchy_worldmodels_v2/{name}/l{levels}_seed42/last.pt'
    model, cfg, artifact, device, _ = b.load_checkpoint(parent)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    cache(root, name, model, cfg, artifact, device)
    train_data = torch.load(root/name/'train_latent_cache.pt', map_location=device, weights_only=False)
    val_data = torch.load(root/name/'val_latent_cache.pt', map_location=device, weights_only=False)
    heads = {level: SkillBlockPredictor().to(device) for level in train_data}
    parameters = [p for head in heads.values() for p in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=.0003, weight_decay=.001)
    times = {level: torch.arange(1, data['target'].shape[1]+1, device=device, dtype=torch.float32)*.02*2**(level-1) for level, data in train_data.items()}
    for level, head in heads.items():
        data = train_data[level]
        x = head.features(data['context'], data['actions'], data['macros'], times[level])
        head.input_mean.copy_(x.mean((0,1)))
        head.input_std.copy_(x.std((0,1)).clamp_min(.05))
    mean = torch.as_tensor(artifact['stats']['proprio']['mean'], device=device)
    std = torch.as_tensor(artifact['stats']['proprio']['std'], device=device).clamp_min(1e-6)
    n = len(next(iter(train_data.values()))['context'])
    gradients = {}
    with (root/name/'metrics.jsonl').open('x', buffering=1) as log:
        for epoch in range(40):
            order = torch.randperm(n, device=device)
            total = 0.
            for start in range(0, n, 64):
                ids = order[start:start+64]
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for level, head in heads.items():
                    data = {key: value[ids] for key, value in train_data[level].items()}
                    prediction = head(data['context'], data['actions'], data['macros'], times[level])
                    target = data['target']
                    state, truth = prediction[..., -35:]*std+mean, target[..., -35:]*std+mean
                    visual = F.mse_loss(prediction[..., :64], target[..., :64])
                    physical = F.smooth_l1_loss(prediction[..., -35:], target[..., -35:])
                    feet = F.smooth_l1_loss(foot_centers(state)/.02, foot_centers(truth)/.02)
                    contact = F.binary_cross_entropy_with_logits(4*(state[...,30:32]-.5), truth[...,30:32].clamp(0,1))
                    losses.append(visual + 3*physical + 2*feet + contact)
                loss = torch.stack(losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite block-prediction loss')
                loss.backward()
                if epoch==0 and start==0:
                    gradients = {level: float(torch.sqrt(sum(p.grad.square().sum() for p in head.parameters() if p.grad is not None))) for level, head in heads.items()}
                torch.nn.utils.clip_grad_norm_(parameters, 1.)
                optimizer.step()
                total += float(loss)*len(ids)
            validation = {}
            with torch.no_grad():
                for level, head in heads.items():
                    data = val_data[level]
                    p = head(data['context'], data['actions'], data['macros'], times[level])
                    state, target = p[..., -35:]*std+mean, data['target'][..., -35:]*std+mean
                    error = foot_centers(state)-foot_centers(target)
                    feet = torch.sqrt(error.square().sum(-1).mean((0,1)))
                    validation[level] = float(feet.max())
            row = dict(epoch=epoch+1, loss=total/n, validation_foot_RMSE_by_level=validation)
            log.write(json.dumps(row)+'\n')
            if (epoch+1)%10==0:
                print(json.dumps(row), flush=True)
    path = root/name/'block_predictors.pt'
    torch.save(dict(heads={level: head.cpu().state_dict() for level, head in heads.items()}, parent_checkpoint=str(parent),
        parent_checkpoint_sha256=b.digest(parent), epochs=40, trained_on_test=False, seed=42), path)
    (root/name/'training_summary.json').write_text(json.dumps(dict(device=str(device), epochs=40, levels=list(heads),
        model_frozen=True, JEPA_latent_future_targets=True, identity_physical_targets=True, success_labels_used=False,
        parent_checkpoint=str(parent), parent_sha256=b.digest(parent), block_sha256=b.digest(path),
        parameters=sum(p.numel() for p in parameters), first_gradient_norms=gradients,
        train_windows=n, val_windows=len(next(iter(val_data.values()))['context']),
        checkpoint_selection='Fixed40th epoch only,not best validation'), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=['pipeline','hierarchy','flat'], default='pipeline')
    args = parser.parse_args()
    root = args.out.resolve()
    if not root.is_relative_to(ROOT) or not torch.cuda.is_available():
        raise RuntimeError('Workspace and task-private CUDA required')
    if args.stage!='pipeline':
        train(root,args.stage)
        return
    root.mkdir(exist_ok=False)
    parent = T/'physical_hierarchy_worldmodels_v2'
    (root/'data').symlink_to((parent/'data').resolve(), target_is_directory=True)
    for name in ('macro_sources.json','data_audit.json'):
        shutil.copyfile(parent/name,root/name)
    paths = [Path(__file__), ROOT/'scripts/data/bruce/skill_block_predictor.py', ROOT/'scripts/bruce_macro_worldmodels.py',
        ROOT/'scripts/data/bruce/observed_geometry_grounding.py']
    for name, level in [('hierarchy',3),('flat',1)]:
        (root/name).mkdir()
        paths.append(parent/name/f'l{level}_seed42/last.pt')
    protocol = dict(frozen_sha256={str(path):b.digest(path) for path in paths}, epochs=40, seed=42, batch_size=64,
        architecture='Frozen JEPA encoders/action encoders;H fine AR unchanged;H2/H3 direct latent blocks;flat one direct latent block',
        latent_prediction_loss=True, physical_and_foot_self_supervision=True, failure_labels_as_targets=False,
        action='Only known15D skills/parameters/elapsed time; no future sensor-dependent commands',
        future_observations_as_inputs=False, train156_val58_unchanged=True, horizon_s=2.,
        checkpoint_selection='Last fixed epoch only', validation_gate=dict(max_foot_RMSE_first096_m=.02,min_contact_accuracy=.9),
        physical_trials_only_after_validation=True, default_promoted=False, hardware=False, PPO=False, whole_project_complete=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for path in paths:
        if path.suffix=='.py':
            dest=root/'source_snapshot'/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest)
    for name in ('hierarchy','flat'):
        (root/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False))+'\n')
        with (root/(name+'_train.log')).open('x') as log:
            subprocess.run([sys.executable,str(Path(__file__)),'--out',str(root),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if any(b.digest(Path(path))!=value for path,value in protocol['frozen_sha256'].items()):
        raise ValueError('Frozen block inputs changed')
    (root/'status.json').write_text(json.dumps(dict(stage='training_complete',whole_project_complete=False))+'\n')


if __name__=='__main__':
    main()
