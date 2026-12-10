"""Offline BRUCE adapter for the repository's actual HJEPA and JEPA losses.

prepare -> train -> evaluate -> rank. No robot imports, device I/O or enable path.
Targets from simulator truth are only used by post-training diagnostic probes.
"""
from __future__ import annotations

from tools.project_paths import relocate as relocate_recorded_paths

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'h_jepa')]
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from stable_worldmodel.data.dataset import HDF5Dataset
from data import build_normalizer_artifact
from hjepa_utils import create_world_model, hjepa_forward

SOURCE = ROOT.parent/'results/experiments/bruce_response_identification_20261129/dataset/corrected_contacts_with_v3_hjepa.h5'
DEFAULT_OUT = ROOT.parent/'results/experiments/bruce_hjepa_20261204'
OBS_KEYS = ('pixels', 'proprio', 'action')
PROBE_NAMES = ['base_x_m', 'tilt_deg', 'right_rear_x_m', 'left_rear_x_m',
               'right_front_x_m', 'left_front_x_m', 'right_bottom_z_m', 'left_bottom_z_m']


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def config(levels=3, action_space='motor',profile='standard'):
    if not OmegaConf.has_resolver('eval'):
        OmegaConf.register_new_resolver('eval', eval)
    with initialize_config_dir(config_dir=str(ROOT / 'h_jepa/config/train'), version_base=None):
        cfg = compose(config_name='bruce_hjepa_l3')
    cfg.num_levels = levels
    cfg.level1.wm.action_dim = 130 if action_space=='task' else 300
    with open_dict(cfg):
        cfg.bruce_action_space = action_space
    with open_dict(cfg.data.dataset):
        for level in range(levels + 1, 4):
            del cfg.data.dataset[f'level{level}']
    if levels==1:
        # Match the three-level experiment's input windows and update count;
        # JEPA still crops its own six-frame training target from this stream.
        cfg.data.dataset.level1.num_steps=21
    if profile in ('structured','observable_absolute','research_long'):
        with open_dict(cfg):cfg.bruce_identity_proprio=True
        cfg.level1.wm.proprio_dim=35
        cfg.level1.wm.proprio_emb_dim=35
        cfg.level1.wm.embed_dim=99
        # Match the physical 0.24s forecast evaluation: the previous profile
        # trained the fine level for only 0.06s then extrapolated fourfold.
        cfg.level1.wm.rollout_n=12
        cfg.data.dataset.level1.num_steps=max(int(cfg.data.dataset.level1.num_steps),15)
        cfg.level1.encoder.proprio_encoder.encoder=OmegaConf.create(dict(type='identity',input_dim=35,output_dim=35))
        with open_dict(cfg.level1.loss):cfg.level1.loss.proprio=dict(pred=dict(enabled=True,weight=3.))
        for level in range(1,levels+1):
            spec=cfg[f'level{level}']
            with open_dict(spec.predictor):spec.predictor.residual=profile in ('structured','research_long')
            if level>1:
                spec.wm.embed_dim=99;spec.encoder.input_dim=99;spec.encoder.output_dim=99
                spec.action_encoder.input_dim=99
        if profile=='research_long':
            if levels==1:
                cfg.level1.wm.rollout_n=48
                cfg.data.dataset.level1.num_steps=57
            else:
                for level in range(1,levels+1):
                    cfg[f'level{level}'].wm.rollout_n=12
                    cfg.data.dataset[f'level{level}'].num_steps=15
    return cfg


def check_source(f):
    meta = json.loads(f.attrs['metadata'])
    if meta['action_dim'] != 300 or meta['proprio_dim'] != 32:
        raise ValueError('Incompatible motor or proprio schema')
    lengths, offsets = f['ep_len'][:], f['ep_offset'][:]
    if not np.array_equal(offsets, np.r_[0, np.cumsum(lengths)[:-1]]):
        raise ValueError('Noncontiguous episode metadata')
    if sum(lengths) != len(f['pixels']):
        raise ValueError('Incomplete episodes')
    if np.max(np.abs(f['root_control_force'][:])) > 1e-7:
        raise ValueError('Externally supported data excluded')
    for key in ('action', 'proprio'):
        if not np.isfinite(f[key][:]).all():
            raise ValueError('Nonfinite ' + key)
    if len(meta['episode_sources']) != len(lengths):
        raise ValueError('Missing episode provenance')
    hashes = []
    for ep, (off, length) in enumerate(zip(offsets, lengths)):
        src = meta['episode_sources'][ep]
        if bool(f['ep_success'][ep]) != src['success']:
            raise ValueError('Inconsistent success label')
        if src['success'] and not all(src['checks'].values()):
            raise ValueError('Unqualified success label')
        # A repeated render or renamed run does not create a new independent trial.
        hashes.append(hashlib.sha256(f['action'][off:off+length].tobytes() +
                                     f['proprio'][off:off+length].tobytes()).hexdigest())
    return meta, hashes


def diagnostic_targets(f, ids):
    qpos = f['qpos'][ids]
    # physical_diagnostics[:,2] is MOTOR CURRENT, not attitude. Tilt must
    # come from the contemporaneous quaternion, before the action block.
    quat = qpos[:,3:7].astype('float64')
    quat /= np.linalg.norm(quat,axis=1,keepdims=True)
    tilt = np.degrees(np.arccos(np.clip(1-2*(quat[:,1]**2+quat[:,2]**2),-1,1)))
    # foot_bounds[i] is logged AFTER block i, while pixels/qpos[i] are BEFORE.
    # The previous block's bounds match observation i. No prior sample exists
    # at episode reset: leave those targets NaN and exclude them from probes.
    bounds = np.full((len(ids),2,2,3),np.nan,dtype='f4')
    valid = ~np.isin(ids,f['ep_offset'][:])
    bounds[valid] = f['foot_bounds'][np.asarray(ids)[valid]-1]
    return np.c_[qpos[:,0], tilt,
                 bounds[:, :, 0, 0], bounds[:, :, 1, 0], bounds[:, :, 0, 2]].astype('float32')


def prepare(source, out, train_ids=(0, 1, 2), val_ids=(3, 4), test_ids=(), action_space='motor',profile='standard',episode_groups=None):
    from PIL import Image
    data_dir = out / 'data'
    data_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, 'r') as src:
        meta, hashes = check_source(src)
        n = len(src['ep_len'])
        assigned = list(train_ids) + list(val_ids) + list(test_ids)
        if len(set(assigned)) != len(assigned) or sorted(assigned) != list(range(n)):
            raise ValueError('Every episode must belong to exactly one split')
        if any(list(group)!=sorted(group) for group in (train_ids,val_ids,test_ids)):
            raise ValueError('Episode IDs within each split must be sorted')
        report = dict(source=str(source.resolve()), source_sha256=digest(source),
                      split_unit='whole shared-initial-state group' if episode_groups else 'whole independent episode', physical_robot_data=False,
                      hardware_qualified=False, test_set='test' if test_ids else None, obstacle=meta['obstacle'],
                      distinct_obstacle_geometries=len({json.dumps(g,sort_keys=True) for g in meta.get('episode_obstacles',[meta['obstacle']])}),
                      ood_evidence=False, action_space=action_space, profile=profile,
                      unique_trajectory_count=len(set(hashes)),episode_groups=episode_groups or {},splits={})
        splits = [('train', train_ids), ('val', val_ids)] + ([('test',test_ids)] if test_ids else [])
        owners={};group_owners={}
        for split,episodes in splits:
            for ep in episodes:
                if hashes[ep] in owners and owners[hashes[ep]]!=split:raise ValueError('Repeated trajectory crosses data splits')
                owners[hashes[ep]]=split
                group=(episode_groups or {}).get(str(ep),f'episode_{ep}')
                if group in group_owners and group_owners[group]!=split:raise ValueError('Paired initial-state group crosses data splits')
                group_owners[group]=split
        for split, episodes in splits:
            path = data_dir / f'bruce_{split}.h5'
            if path.exists():
                raise FileExistsError(path)
            lengths = [int(src['ep_len'][ep]) for ep in episodes]
            ids = np.concatenate([np.arange(src['ep_offset'][ep], src['ep_offset'][ep]+length)
                                  for ep, length in zip(episodes, lengths)])
            with h5py.File(path, 'w') as dst:
                dst['ep_len'] = np.asarray(lengths, dtype='i8')
                dst['ep_offset'] = np.r_[0, np.cumsum(lengths)[:-1]].astype('i8')
                dst['ep_success'] = src['ep_success'][list(episodes)]
                dst['source_episode'] = np.asarray(episodes)
                for key in ('action', 'proprio'):
                    source_key = 'task_action' if key=='action' and action_space=='task' else key
                    value=src[source_key][ids]
                    if key=='proprio' and profile in ('structured','observable_absolute','research_long'):
                        if 'controller_base_position' not in src:raise ValueError('Causal controller position required; truth substitution forbidden')
                        value=np.c_[value,src['controller_base_position'][ids]]
                    dst[key] = value
                if action_space=='task':
                    dst['motor_action_diagnostic'] = src['action'][ids]
                pixels = np.stack([np.asarray(Image.fromarray(src['pixels'][int(i)]).resize(
                    (64, 64), Image.Resampling.BOX)) for i in ids])
                dst.create_dataset('pixels', data=pixels, compression='gzip', compression_opts=2)
                dst['diagnostic_target'] = diagnostic_targets(src, ids)
                dst['timestamp_s'] = src['timestamp_s'][ids]
                dst.attrs['metadata'] = json.dumps(dict(source=str(source.resolve()),
                    source_sha256=report['source_sha256'], source_episode_ids=list(episodes),
                    model_inputs=list(OBS_KEYS), probe_target_names=PROBE_NAMES,
                    diagnostic_target_is_model_input=False, camera='external simulator camera',
                    probe_target_schema='quaternion_tilt_and_pre_action_bounds_v2',
                    action_space=action_space, action_dim=130 if action_space=='task' else 300,profile=profile,
                    proprio_dim=35 if profile in ('structured','observable_absolute','research_long') else 32,
                    hardware_qualified=False, obstacle=meta['obstacle'],
                    episode_obstacles=[meta.get('episode_obstacles',[meta['obstacle']]*n)[ep] for ep in episodes]), ensure_ascii=False)
            report['splits'][split] = dict(episodes=list(episodes), frames=len(ids),
                successes=int(src['ep_success'][list(episodes)].sum()),
                failures=int((~src['ep_success'][list(episodes)]).sum()),
                trajectory_hashes=[hashes[ep] for ep in episodes], dataset=str(path.resolve()),
                sha256=digest(path))
    save_json(out / 'data_audit.json', report)
    return report


def dataset(data_dir, split, cfg):
    levels = {f'level{i}': dict(frameskip=int(cfg.data.dataset[f'level{i}'].frameskip),
              num_steps=int(cfg.data.dataset[f'level{i}'].num_steps), window_size=1)
              for i in range(1, int(cfg.num_levels)+1)}
    return HDF5Dataset(name=f'bruce_{split}', cache_dir=data_dir,
        keys_to_load=list(OBS_KEYS), keys_to_cache=list(OBS_KEYS), **levels)


def normalize(batch, artifact, device):
    out = {k: v.to(device) for k, v in batch.items()}
    for key in ('action', 'proprio'):
        stats = artifact['stats'][key]
        mean = torch.as_tensor(stats['mean'], device=device)
        std = torch.as_tensor(stats['std'], device=device).clamp_min(1e-6)
        out[f'{key}_level1'] = (out[f'{key}_level1'].float() - mean) / std
    x = out['pixels_level1'].float() / 255.
    mean = x.new_tensor([.485, .456, .406]).view(1, 1, 3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(1, 1, 3, 1, 1)
    out['pixels_level1'] = (x - mean) / std
    return out


class TrainingModule(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model, losses = create_world_model(cfg)
        for key, loss in losses.items():
            setattr(self, key, loss)

    def log_dict(self, *args, **kwargs):
        pass


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_model(model, loader, artifact, cfg, device, max_batches=0):
    model.eval()
    totals = {}
    counts = {}
    seed_all(741)  # identical hierarchical crops and action permutations across checkpoints
    for bi, batch in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        encoded = model.encode_hierarchical(normalize(batch, artifact, device))
        for level in range(1, int(cfg.num_levels)+1):
            jepa = model.get_level(level)
            h = int(cfg[f'level{level}'].wm.history_size)
            r = int(cfg[f'level{level}'].wm.rollout_n)
            z, a = encoded[f'embed_{level}'], encoded[f'action_{level}']
            target = z[:, h:h+r]
            values = {'persistence_mse': (z[:, h-1:h].expand_as(target)-target).square().mean(),
                      'target_variance': target.flatten(0, 1).var(0, unbiased=False).mean()}
            for name, actions in [('true_action', a), ('shuffled_action', a.flip(0))]:
                rollout = z[:, :h]
                for step in range(r):
                    pred = jepa.predict(rollout[:, -h:], actions[:, step:step+h])[:, -1:]
                    rollout = torch.cat([rollout, pred], 1)
                values[name+'_mse'] = (rollout[:, h:]-target).square().mean()
            for key, value in values.items():
                name = f'level{level}/{key}'
                totals[name] = totals.get(name, 0.) + float(value)*len(z)
                counts[name] = counts.get(name, 0) + len(z)
    result = {key: value/counts[key] for key, value in totals.items()}
    for level in range(1, int(cfg.num_levels)+1):
        k = f'level{level}/'
        result[k+'prediction_over_persistence'] = result[k+'true_action_mse']/max(result[k+'persistence_mse'], 1e-12)
        result[k+'shuffled_over_true'] = result[k+'shuffled_action_mse']/max(result[k+'true_action_mse'], 1e-12)
    return result


def train(out, epochs=20, levels=3, seed=42,batch_size=16,pretrained=None,resume=False):
    seed_all(seed)
    torch.set_num_threads(2)
    audit = relocate_recorded_paths(json.loads((out/'data_audit.json').read_text()))
    cfg = config(levels,audit.get('action_space','motor'),audit.get('profile','standard'))
    cfg.seed = seed
    cfg.trainer.max_epochs = epochs
    cfg.loader.batch_size=batch_size
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    run = out / f'l{levels}_seed{seed}'
    if resume and pretrained is not None:raise ValueError('Resume and adaptation are separate operations')
    if resume and not (run/'last.pt').exists():raise ValueError('No checkpoint to resume')
    run.mkdir(parents=True, exist_ok=resume)
    sources=[Path(__file__),ROOT/'h_jepa/config/train/bruce_hjepa_l3.yaml']
    sources += [ROOT/'simulation/bruce_geometry_decoder.py',ROOT/'control/assets/hjepa_urdf_foot_geometry.json']
    sources+=sorted((ROOT/'h_jepa/models').rglob('*.py'))+[ROOT/'h_jepa/hjepa_utils.py',ROOT/'h_jepa/loss.py']
    source_name='resume_source_manifest.json' if resume else 'source_manifest.json'
    save_json(run/source_name,{str(p.relative_to(ROOT)):digest(p) for p in sources})
    for source in sources:
        target=run/('resume_source_snapshot' if resume else 'source_snapshot')/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    OmegaConf.save(cfg, run/'config.yaml', resolve=True)
    train_ds, val_ds = [dataset(out/'data', s, cfg) for s in ('train', 'val')]
    if not len(train_ds) or not len(val_ds):
        raise ValueError('No full hierarchical windows in a split')
    module = TrainingModule(cfg).to(device)
    starting_epoch=0;completed_epochs=0;resumed=None
    if resume:
        resumed=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        module.model.load_state_dict(resumed['model_state'],strict=True);artifact=resumed['normalizer']
        origin=run/'pretrained_origin.json'
        if origin.exists():starting_epoch=relocate_recorded_paths(json.loads(origin.read_text()))['starting_epoch']
        completed_epochs=int(resumed['epoch'])-starting_epoch
        if completed_epochs>=epochs:raise ValueError('Requested total epochs already completed')
    elif pretrained is None:
        artifact = build_normalizer_artifact(cfg, train_ds)
    else:
        frozen=torch.load(pretrained,map_location='cpu',weights_only=False)
        if int(frozen['config']['num_levels'])!=levels:raise ValueError('Pretrained hierarchy mismatch')
        module.model.load_state_dict(frozen['model_state'],strict=True)
        artifact=frozen['normalizer'];starting_epoch=int(frozen['epoch'])
        save_json(run/'pretrained_origin.json',dict(checkpoint=str(Path(pretrained).resolve()),
            sha256=digest(pretrained),starting_epoch=starting_epoch,normalizer='frozen original train-only statistics'))
    torch.save(artifact, run/'normalizer.pt')
    optimizer = torch.optim.AdamW(module.parameters(), lr=float(cfg.optimizer.lr), weight_decay=.001)
    generator = torch.Generator().manual_seed(seed)
    if resumed is not None:
        optimizer.load_state_dict(resumed['optimizer_state'])
        if 'data_generator_state' in resumed:generator.set_state(resumed['data_generator_state'])
        else:
            # Legacy checkpoints lack this state. Reproduce DataLoader's
            # generator consumption using integer samples, without loading
            # images or running any model/optimizer steps.
            dummy=DataLoader(range(len(train_ds)),batch_size=batch_size,shuffle=True,generator=generator)
            for _ in range(completed_epochs):
                for batch in dummy:pass
        save_json(run/'resume.json',dict(completed_epochs=completed_epochs,target_epochs=epochs,
            optimizer_restored=True,data_order_restored=True,legacy_loader_reconstructed='data_generator_state' not in resumed))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    initial = evaluate_model(module.model, val_loader, artifact, cfg, device)
    if not resume:save_json(run/'initial_validation.json', initial)
    gradients = {}
    start = time.monotonic()
    with (run/'metrics.jsonl').open('a' if resume else 'x', buffering=1) as log:
        for epoch in range(completed_epochs,epochs):
            seed_all(seed+epoch)
            module.train()
            totals = {}
            batches = 0
            for batch in train_loader:
                batch = normalize(batch, artifact, device)
                optimizer.zero_grad(set_to_none=True)
                result = hjepa_forward(module, batch, 'train', cfg, normalize_batch=lambda _: None)
                loss = result['loss']
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite JEPA training loss')
                loss.backward()
                if not gradients:
                    for level in range(1, levels+1):
                        gradients[str(level)] = float(sum(p.grad.square().sum() for p in module.model.get_level(level).parameters() if p.grad is not None).sqrt())
                    if not all(np.isfinite(x) and x>0 for x in gradients.values()):
                        raise RuntimeError('A hierarchical level received no finite gradient')
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.)
                optimizer.step()
                for key, value in result.items():
                    if 'loss' in key and torch.is_tensor(value) and value.ndim == 0:
                        totals[key] = totals.get(key, 0.) + float(value.detach())
                batches += 1
            val = evaluate_model(module.model, val_loader, artifact, cfg, device)
            record = dict(epoch=epoch+1, elapsed_s=time.monotonic()-start,
                          train={k:v/batches for k,v in totals.items()}, validation=val)
            log.write(json.dumps(record, allow_nan=False)+'\n')
            checkpoint = dict(format='bruce_hjepa_v1', config=OmegaConf.to_container(cfg, resolve=True),
                model_state=module.model.state_dict(), optimizer_state=optimizer.state_dict(),
                epoch=starting_epoch+epoch+1, normalizer=artifact, data_audit=relocate_recorded_paths(json.loads((out/'data_audit.json').read_text())),
                data_generator_state=generator.get_state(),physical_robot_qualified=False)
            temporary=run/'last.pt.tmp';torch.save(checkpoint,temporary);temporary.replace(run/'last.pt')
            print(json.dumps(dict(epoch=epoch+1, loss=record['train']['loss'],
                val_l1=val['level1/true_action_mse'], elapsed_s=record['elapsed_s'])), flush=True)
    save_json(run/'training_summary.json', dict(epochs=epochs, pretrained_epochs=starting_epoch, levels=levels, device=str(device),
        parameters=sum(p.numel() for p in module.model.parameters()), train_clips=len(train_ds),
        validation_clips=len(val_ds), span_frames=train_ds.last_level['span'],
        level_dt_s=[.02*2**i for i in range(levels)], first_gradient_norms=gradients,
        gradient_norm_measured_epoch=completed_epochs+1,
        initial_validation=relocate_recorded_paths(json.loads((run/'initial_validation.json').read_text())), final_validation=val, physical_robot_qualified=False,
        ood_test_performed=False, independent_test_set=(out/'data/bruce_test.h5').exists()))
    return run


def load_checkpoint(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(ckpt['config'])
    model, _ = create_world_model(cfg)
    model.load_state_dict(ckpt['model_state'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return model.to(device).eval(), cfg, ckpt['normalizer'], device, ckpt


@torch.no_grad()
def frame_embeddings(model, path, artifact, device):
    """Encode individual observations, never loading diagnostic targets into JEPA."""
    all_z = {i: [] for i in range(1, model.num_levels+1)}
    with h5py.File(path, 'r') as f:
        for start in range(0, len(f['pixels']), 64):
            batch = dict(pixels_level1=torch.from_numpy(f['pixels'][start:start+64]).permute(0,3,1,2)[:,None],
                proprio_level1=torch.from_numpy(f['proprio'][start:start+64])[:,None],
                action_level1=torch.from_numpy(f['action'][start:start+64])[:,None])
            normalized = normalize(batch, artifact, device)
            z = model.get_level(1).encode(dict(pixels=normalized['pixels_level1'],
                proprio=normalized['proprio_level1']))['embed_0']
            all_z[1].append(z[:,0].cpu().numpy())
            for level in range(2, model.num_levels+1):
                z = model.get_level(level).encode(dict(pixels=z))['embed_0']
                all_z[level].append(z[:,0].cpu().numpy())
    return {k: np.concatenate(v) for k,v in all_z.items()}


def fit_probe(x, y, ridge=1.):
    valid = np.isfinite(x).all(1)&np.isfinite(y).all(1)
    x,y = x[valid],y[valid]
    xm, xs = x.mean(0), x.std(0).clip(1e-4)
    ym, ys = y.mean(0), y.std(0).clip(1e-4)
    a = np.c_[(x-xm)/xs, np.ones(len(x))].astype('float64')
    penalty = np.eye(a.shape[1])*ridge
    penalty[-1,-1] = 0.
    weights = np.linalg.solve(a.T@a+penalty, a.T@((y-ym)/ys))
    return dict(xmean=xm, xstd=xs, ymean=ym, ystd=ys, weights=weights.astype('float32'))


def apply_probe(x, probe):
    a = np.concatenate([(x-probe['xmean'])/probe['xstd'], np.ones(x.shape[:-1]+(1,))], -1)
    return (a@probe['weights'])*probe['ystd']+probe['ymean']


@torch.no_grad()
def imagine(model, cfg, observation, past_actions, candidates, artifact, device):
    """Shared observed history, different future commands, no future observations.

    Independent predictions at 20/40/80ms. Upper action encoders consume chunks
    of lower action embeddings exactly as in training. This ranks feasible
    candidates; it is not the upstream top-down gradient optimization solver.
    """
    pixels = np.asarray(observation['pixels'])
    proprio = np.asarray(observation['proprio'])
    candidates, past_actions = np.asarray(candidates), np.asarray(past_actions)
    count, horizon, dim = candidates.shape
    action_dim = int(cfg.level1.wm.action_dim)
    history = len(pixels)
    stride_total = 2**(model.num_levels-1)
    if (dim != action_dim or past_actions.shape != (history-1,action_dim) or
            proprio.shape != (history,int(cfg.level1.wm.proprio_dim)) or pixels.shape != (history,64,64,3) or
            history < 1+2*stride_total or (history-1)%stride_total or horizon%stride_total):
        raise ValueError('History/action alignment or complete hierarchy blocks invalid')
    if not all(np.isfinite(v).all() for v in (proprio, past_actions, candidates)):
        raise ValueError('Nonfinite observation or candidate')
    actions = np.concatenate([np.broadcast_to(past_actions, (count,history-1,action_dim)), candidates], 1)
    batch = dict(pixels_level1=torch.from_numpy(pixels.copy()).permute(0,3,1,2)[None],
                 proprio_level1=torch.from_numpy(proprio.copy())[None],
                 action_level1=torch.from_numpy(actions.copy()))
    norm = normalize(batch, artifact, device)
    jepa = model.get_level(1)
    z = jepa.encode(dict(pixels=norm['pixels_level1'], proprio=norm['proprio_level1']))['embed_0'].expand(count,-1,-1)
    a = jepa.action_embed(norm['action_level1'])
    predictions = {}
    for level in range(1, model.num_levels+1):
        jepa = model.get_level(level)
        if level>1:
            z = jepa.encode(dict(pixels=z[:,::2]))['embed_0']
            if a.shape[1]%2:
                raise ValueError('Incomplete macro action; padding candidate futures forbidden')
            chunks = a.reshape(count, a.shape[1]//2, 2, a.shape[-1])
            a = jepa.action_embed(jepa.action_encoder(chunks))
        known = len(z[0])
        rollout = z
        h = int(cfg[f'level{level}'].wm.history_size)
        for step in range(horizon//(2**(level-1))):
            end = known-1+step
            pred = jepa.predict(rollout[:,-h:], a[:,end-h+1:end+1])[:,-1:]
            rollout = torch.cat([rollout, pred], 1)
        predictions[level] = rollout[:,known:].cpu().numpy()
    return predictions


def support_check(candidates, train_actions):
    """Conservative command checks; passing them is not a dynamics certificate."""
    c = np.asarray(candidates)
    if c.ndim != 3 or c.shape[-1] not in (130,300) or not np.isfinite(c).all():
        raise ValueError('Expected finite (candidates,time,130 or 300) commands')
    if c.shape[-1]==130:
        blocks=c.reshape(c.shape[0],c.shape[1],10,13)
        phase_ok=np.isin(blocks[...,0],[0.,1.,2.]).all((1,2))
        workspace_ok=((blocks[...,3]>=.2)&(blocks[...,3]<=.55)).all((1,2))
        workspace_ok &= ((blocks[...,[7,10]]>=-.2)&(blocks[...,[7,10]]<=.65)).all((1,2,3))
        workspace_ok &= (np.abs(blocks[...,[8,11]])<=.3).all((1,2,3))
        workspace_ok &= ((blocks[...,[9,12]]>=-.04)&(blocks[...,[9,12]]<=.25)).all((1,2,3))
        velocity_ok=(np.linalg.norm(blocks[...,4:7],axis=-1)<=2.).all((1,2))
        foot_path=blocks[...,7:13].reshape(len(c),-1,6)
        phases=blocks[...,0].reshape(len(c),-1)
        foot_speed=np.abs(np.diff(foot_path,axis=1)/.002)
        # Native stance-position placeholders are inactive tasks. Their reset
        # jumps cannot be interpreted as requested swing velocities.
        active=np.stack([(phases[:,1:]==2)&(phases[:,:-1]==2),
                         (phases[:,1:]==1)&(phases[:,:-1]==1)],-1)
        active=np.repeat(active,3,axis=-1)
        velocity_ok &= ((foot_speed<=2.)|~active).all((1,2))
        low,high=train_actions.min(0),train_actions.max(0)
        allowance=np.maximum(.05*(high-low),.002)
        outside=((c<low-allowance)|(c>high+allowance)).mean((1,2))
        return [dict(phase_valid=bool(phase_ok[i]),task_workspace=bool(workspace_ok[i]),task_velocity_bounds=bool(velocity_ok[i]),
                     outside_training_fraction=float(outside[i]),passed=bool(phase_ok[i] and workspace_ok[i] and velocity_ok[i] and outside[i]<=.05),
                     total_torque_and_balance_verified=False) for i in range(len(c))]
    commands = c.reshape(c.shape[0],c.shape[1],10,30)
    # Native BEAR command coordinates, BEFORE any model normalization.
    raw = commands[...,10:20]
    lower, upper = np.full(10,-2.98), np.full(10,2.98)
    lower[[0,5]], upper[[0,5]] = .02, np.pi-.02
    angle_ok = ((raw >= lower) & (raw <= upper)).all((1,2,3))
    speed_ok = (np.abs(commands[...,20:30]) <= 10.).all((1,2,3))
    ff_ok = (np.abs(commands[...,:10]) <= 10.46).all((1,2,3))
    low, high = train_actions.min(0), train_actions.max(0)
    allowance = np.maximum(.05*(high-low), .02)
    outside = ((c < low-allowance) | (c > high+allowance)).mean((1,2))
    return [dict(raw_angle_bounds=bool(angle_ok[i]), speed_bounds=bool(speed_ok[i]),
                 feedforward_bounds=bool(ff_ok[i]), outside_training_fraction=float(outside[i]),
                 statistical_support=bool(outside[i] <= .05),
                 passed=bool(angle_ok[i] and speed_ok[i] and ff_ok[i] and outside[i]<=.05),
                 total_torque_and_balance_verified=False) for i in range(len(c))]


def candidate_cost(predictions, goal_embeddings, probes, obstacle,decoder=None):
    count = len(predictions[1])
    costs = np.zeros(count)
    details = []
    for i in range(count):
        goal_cost = float(np.mean([np.mean((z[i,-1]-goal_embeddings[level])**2)
                                  for level,z in predictions.items()]))
        physical = decoder(predictions[1][i]) if decoder else apply_probe(predictions[1][i], probes[1])
        rear, front, bottom = physical[:,2:4], physical[:,4:6], physical[:,6:8]
        overlap = (front > obstacle['near']) & (rear < obstacle['near']+obstacle['depth'])
        penetration = np.maximum(0., obstacle['height']-bottom)*overlap
        tilt_penalty = np.maximum(0., physical[:,1]-10.)/10.
        collision_cost = float(np.max(penetration)/max(obstacle['height'],.001))
        leading,trailing=np.max(rear[-1]),np.min(rear[-1])
        rear_goal=obstacle['near']+obstacle['depth']+.005
        # Receding-horizon crossing intent: advance a leading foot, then close
        # with the trailing foot. A stationary safe pose must not beat every
        # advancing candidate merely because its joint posture resembles goal.
        progress_cost=float((max(0.,rear_goal-leading)/.05)**2+.5*(max(0.,rear_goal-trailing)/.05)**2)
        cost = goal_cost + progress_cost + float(np.mean(tilt_penalty**2)) + 10.*collision_cost
        costs[i] = cost
        details.append(dict(latent_goal_cost=goal_cost, predicted_max_tilt_deg=float(physical[:,1].max()),
            predicted_box_penetration_m=float(penetration.max()),progress_cost=progress_cost,raw_research_cost=float(cost)))
    return costs, details


def evaluate(checkpoint, out, include_test=True):
    model,cfg,artifact,device,ckpt = load_checkpoint(checkpoint)
    data_dir = out/'data'
    splits = ['train','val']+(['test'] if include_test and (data_dir/'bruce_test.h5').exists() else [])
    zs = {s:frame_embeddings(model,data_dir/f'bruce_{s}.h5',artifact,device) for s in splits}
    with h5py.File(data_dir/'bruce_train.h5') as f:
        train_y = f['diagnostic_target'][:]
        train_actions = f['action'][:]
        success_ids = np.flatnonzero(f['ep_success'][:])
        if not len(success_ids):
            raise ValueError('No training success goal')
        ep = int(success_ids[0])
        goal_i = int(f['ep_offset'][ep]+f['ep_len'][ep]-1)
    probes = {level:fit_probe(z, train_y) for level,z in zs['train'].items()}
    goal_embeddings = {level:z[goal_i] for level,z in zs['train'].items()}
    run = checkpoint.parent
    torch.save(dict(probes=probes, goal_embeddings=goal_embeddings, target_names=PROBE_NAMES,
                    checkpoint_sha256=digest(checkpoint), train_only_fit=True), run/'probes.pt')
    report = dict(checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint),
        model_inputs=list(OBS_KEYS), targets_used_only_for_frozen_probes=PROBE_NAMES,
        train_only_probe_fit=True, ood_test_performed='test' in splits, independent_test_set='test' in splits,
        hardware_qualified=False, scores={}, probe_rmse={}, rollout_by_episode=[])
    decoder=None
    if cfg.get('bruce_identity_proprio',False):
        from bruce_geometry_decoder import decode_latent_geometry
        decoder=lambda z:decode_latent_geometry(z,cfg,artifact)
    report['physical_decoder']='observable-proprio identity + URDF kinematics' if decoder else 'frozen train-only linear probe'
    for split in splits:
        ds = dataset(data_dir,split,cfg)
        report['scores'][split] = evaluate_model(model,DataLoader(ds,batch_size=16),artifact,cfg,device)
        original_indices=ds.clip_indices
        report.setdefault('per_episode_latent_scores',{})[split]={}
        for ep in range(len(ds.lengths)):
            ds.clip_indices=[item for item in original_indices if item[0]==ep]
            if len(ds):
                report['per_episode_latent_scores'][split][str(ep)]=evaluate_model(
                    model,DataLoader(ds,batch_size=16),artifact,cfg,device)
        ds.clip_indices=original_indices
        with h5py.File(data_dir/f'bruce_{split}.h5') as f:
            y = f['diagnostic_target'][:]
            report['probe_rmse'][split] = {str(level):dict(zip(PROBE_NAMES,
                np.sqrt(np.nanmean((apply_probe(z,probes[level])-y)**2,0)).tolist())) for level,z in zs[split].items()}
            if decoder:
                report.setdefault('linear_probe_rmse',{})[split]=report['probe_rmse'][split]['1']
                report['probe_rmse'][split]['1']=dict(zip(PROBE_NAMES,
                    np.sqrt(np.nanmean((decoder(zs[split][1])-y)**2,0)).tolist()))
            report.setdefault('episode_success_counts',{})[split]=dict(successes=int(f['ep_success'][:].sum()),
                failures=int((~f['ep_success'][:]).sum()),
                describes='Recorded baseline-controller outcomes, not H-JEPA-controlled success')
    # Held-out actual future commands; targets are read only AFTER imagination.
    with h5py.File(data_dir/'bruce_val.h5') as f:
        for ep,(offset,length) in enumerate(zip(f['ep_offset'][:],f['ep_len'][:])):
            history = 9 if model.num_levels==3 else 3
            required=history+12
            for start in sorted(set(range(0,int(length)-required+1,20))|{max(0,int(length)-required)}):
                index = int(offset)+start
                horizon = min(12, int(length)-start-history)
                horizon -= horizon % (2**(model.num_levels-1))
                if horizon<4:
                    continue
                t = index+history-1
                obs = dict(pixels=f['pixels'][index:t+1], proprio=f['proprio'][index:t+1])
                past = f['action'][index:t]
                real = f['action'][t:t+horizon]
                # Alternative is a frozen current command, not another episode's future.
                candidates = np.stack([real,np.repeat(real[:1],horizon,axis=0)])
                pred = imagine(model,cfg,obs,past,candidates,artifact,device)
                truth = f['diagnostic_target'][t+1:t+horizon+1]
                decoded = decoder(pred[1][0]) if decoder else apply_probe(pred[1][0],probes[1])
                baselines={}
                if decoder:
                    from bruce_geometry_decoder import constant_velocity_geometry
                    baseline=constant_velocity_geometry(obs['proprio'][-1],horizon)
                    baselines=dict(constant_velocity_rmse=dict(zip(PROBE_NAMES,np.sqrt(np.mean((baseline-truth)**2,0)).tolist())),
                        constant_velocity_prediction=baseline.tolist())
                report['rollout_by_episode'].append(dict(episode=ep,start_frame=t-int(offset),horizon_s=.02*horizon,
                    command_source='recorded ground-truth command sequence; alternative not executed',
                    success_label=bool(f['ep_success'][ep]),
                    probe_rollout_rmse=dict(zip(PROBE_NAMES,np.sqrt(np.mean((decoded-truth)**2,0)).tolist())),
                    prediction=decoded.tolist(),truth=truth.tolist(),**baselines))
    save_json(run/'evaluation.json',report)
    observed = report['probe_rmse']['val']['1']
    rollout_errors = np.array([list(x['probe_rollout_rmse'].values()) for x in report['rollout_by_episode']])
    # Fixed engineering tolerances, not tuned using this validation outcome.
    # A 4cm obstacle cannot be planned around using several-cm foot uncertainty.
    tolerances = dict(max_observed_foot_x_rmse_m=.01, max_observed_foot_z_rmse_m=.005,
                      max_rollout_tilt_rmse_deg=3., max_rollout_foot_x_rmse_m=.015)
    checks = dict(observed_foot_x=max(observed[k] for k in PROBE_NAMES[2:6])<=.01,
                  observed_foot_z=max(observed[k] for k in PROBE_NAMES[6:8])<=.005,
                  rollout_tilt=bool(np.sqrt(np.mean(rollout_errors[:,1]**2))<=3.),
                  rollout_foot_x=bool(np.sqrt(np.mean(rollout_errors[:,2:6]**2,axis=0)).max()<=.015),
                  low_level_better_than_persistence=report['scores']['val']['level1/prediction_over_persistence']<1.)
    if decoder:
        tolerances['max_rollout_foot_z_rmse_m']=.01
        baseline_errors=np.array([[x['constant_velocity_rmse'][k] for k in PROBE_NAMES] for x in report['rollout_by_episode']])
        checks.pop('low_level_better_than_persistence')
        checks['foot_prediction_beats_constant_velocity']=bool(np.mean(rollout_errors[:,[2,3,6,7]]**2)<np.mean(baseline_errors[:,[2,3,6,7]]**2))
        checks['rollout_foot_z']=bool(np.sqrt(np.mean(rollout_errors[:,6:8]**2,axis=0)).max()<=.01)
    save_json(run/'planning_readiness.json',dict(checkpoint_sha256=digest(checkpoint),
        tolerances=tolerances,checks=checks,allow_offline_selection=all(checks.values()),
        validation_horizon_s=.24,
        hardware_execution_approved=False,ood_test_performed=False))
    # A genuine same-observation what-if demo; no physical outcome assigned to alternatives.
    with h5py.File(data_dir/'bruce_val.h5') as f:
        history = 9 if model.num_levels==3 else 3
        first_len=int(f['ep_len'][0])
        if int(cfg.level1.wm.action_dim)==130:
            phase=f['action'][:first_len].reshape(first_len,10,13)[...,0]
            swing=np.flatnonzero((phase!=0).any(1))
            t=int(swing[0])-2 if len(swing) else 78
        else:
            t=78
        t=max(history-1,min(t,first_len-41))
        start=t-history+1
        real = f['action'][t:t+40]
        hold = np.repeat(real[:1],40,axis=0)
        dim = int(cfg.level1.wm.action_dim)
        invalid = real.copy().reshape(40,10,dim//10)
        if dim==300:
            invalid[...,20:] = 20.
        else:
            invalid[...,0] = 4.
        candidates = np.stack([real,hold,invalid.reshape(40,dim)])
        request = run/'example_candidates.npz'
        np.savez_compressed(request,pixels=f['pixels'][start:t+1],proprio=f['proprio'][start:t+1],
                            past_actions=f['action'][start:t],candidates=candidates,
                            names=np.array(['recorded_commands','hold_current_command','invalid_command']))
    rank(checkpoint, request, run/'ranking_demo.json', out, obstacle=dict(height=.04,depth=.05,near=.08))
    plot_report(run)
    return report


def rank(checkpoint, request, destination, out, obstacle):
    model,cfg,artifact,device,_ = load_checkpoint(checkpoint)
    auxiliary = torch.load(checkpoint.parent/'probes.pt',map_location='cpu',weights_only=False)
    if auxiliary['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError('Stale probes do not match world model')
    with np.load(request,allow_pickle=False) as data:
        obs = {k:data[k] for k in ('pixels','proprio')}
        candidates, past = data['candidates'],data['past_actions']
        names = data['names'].tolist() if 'names' in data else list(range(len(candidates)))
    with h5py.File(out/'data/bruce_train.h5') as f:
        support = support_check(candidates,f['action'][:])
    valid = [i for i,s in enumerate(support) if s['passed']]
    rows = [dict(name=name,eligible=s['passed'],support=s,score=None) for name,s in zip(names,support)]
    if valid:
        predicted = imagine(model,cfg,obs,past,candidates[valid],artifact,device)
        decoder=None
        if cfg.get('bruce_identity_proprio',False):
            from bruce_geometry_decoder import decode_latent_geometry
            decoder=lambda z:decode_latent_geometry(z,cfg,artifact)
        costs, details = candidate_cost(predicted,auxiliary['goal_embeddings'],auxiliary['probes'],obstacle,decoder)
        for i,cost,detail in zip(valid,costs,details):
            rows[i].update(score=float(cost),**detail)
        selected = valid[int(np.argmin(costs))]
    else:
        selected = None
    readiness = relocate_recorded_paths(json.loads((checkpoint.parent/'planning_readiness.json').read_text()))
    if readiness['checkpoint_sha256']!=digest(checkpoint):
        raise ValueError('Stale planning assessment')
    research_best = selected
    within_horizon=candidates.shape[1]*.02<=readiness.get('validation_horizon_s',.24)+1e-12
    if not readiness['allow_offline_selection'] or not within_horizon:
        selected = None
    result = dict(candidate_scores=rows,selected_index=selected,research_best_index=research_best,
        decision='abstain' if selected is None else 'offline_candidate_ranking_only',
        prediction_quality_checks=readiness['checks'],
        requested_horizon_s=candidates.shape[1]*.02,validation_horizon_s=readiness.get('validation_horizon_s',.24),
        horizon_within_validation=within_horizon,
        observation_source='one shared observed history; no candidate future images',
        hardware_execution_approved=False, physical_crossing_success_verified=False,
        ranking_success_rate=None, requires_closed_loop_physics_evaluation=True,
        planner='finite candidates, independent multiscale JEPA rollout; not upstream top-down optimizer',
        obstacle=obstacle)
    save_json(destination,result)
    return result


def plot_report(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = [json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
    evaluation = relocate_recorded_paths(json.loads((run/'evaluation.json').read_text()))
    fig, axes = plt.subplots(1,3,figsize=(14,4))
    axes[0].plot([r['epoch'] for r in records],[r['train']['loss'] for r in records])
    axes[0].set(title='BRUCE JEPA training',xlabel='Epoch',ylabel='Prediction + SIGReg loss')
    scores = evaluation['scores']['val']
    levels = sorted(int(k.split('/')[0][5:]) for k in scores if k.endswith('/true_action_mse'))
    for label,color in [('true_action_mse','tab:blue'),('persistence_mse','tab:orange'),('shuffled_action_mse','tab:green')]:
        axes[1].plot(levels,[scores[f'level{i}/{label}'] for i in levels],'-o',label=label.replace('_mse',''),color=color)
    axes[1].set(title='Episode-held-out latent error',xlabel='Level',ylabel='MSE')
    axes[1].legend(fontsize=8)
    example = evaluation['rollout_by_episode'][0]
    predicted,truth = np.asarray(example['prediction']),np.asarray(example['truth'])
    times = .02*np.arange(1,len(truth)+1)
    axes[2].plot(times,truth[:,1],label='Actual simulation')
    axes[2].plot(times,predicted[:,1],label='Latent + frozen probe')
    axes[2].set(title='Held-out tilt forecast',xlabel='Future time (s)',ylabel='Tilt (deg)')
    axes[2].legend(fontsize=8)
    fig.suptitle('Integration experiment only: no OOD or physical success claim',fontsize=11)
    fig.tight_layout()
    fig.savefig(run/'results.png',dpi=150)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--train-episodes',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--val-episodes',type=int,nargs='+',default=[3,4])
    p.add_argument('--test-episodes',type=int,nargs='*',default=[])
    p.add_argument('--action-space',choices=('motor','task'),default='motor')
    p.add_argument('--profile',choices=('standard','structured','observable_absolute','research_long'),default='standard')
    p.add_argument('--episode-groups',type=Path,help='JSON episode-index to shared initial-state group')
    p = sub.add_parser('train')
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--levels', type=int, choices=(1,3), default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--pretrained',type=Path,help='Adapt model weights with frozen original normalization; new output run required')
    p.add_argument('--resume',action='store_true',help='Restore optimizer and data order in an interrupted run; epochs is total target')
    p = sub.add_parser('evaluate')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--skip-test',action='store_true',help='Validation/model selection only; do not load test observations')
    p = sub.add_parser('rank')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--request', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--height', type=float, default=.04)
    p.add_argument('--depth', type=float, default=.05)
    p.add_argument('--near', type=float, default=.08)
    args = parser.parse_args()
    if args.command == 'prepare':
        report = prepare(args.source, args.out,args.train_episodes,args.val_episodes,args.test_episodes,args.action_space,args.profile,
                         relocate_recorded_paths(json.loads(args.episode_groups.read_text())) if args.episode_groups else None)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == 'train':
        train(args.out, args.epochs, args.levels, args.seed,args.batch_size,args.pretrained,args.resume)
    elif args.command == 'evaluate':
        evaluate(args.checkpoint,args.out,not args.skip_test)
    elif args.command == 'rank':
        rank(args.checkpoint,args.request,args.result,args.out,
             dict(height=args.height,depth=args.depth,near=args.near))


if __name__ == '__main__':
    main()
