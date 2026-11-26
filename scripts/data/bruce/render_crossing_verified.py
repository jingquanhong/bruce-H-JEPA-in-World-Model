#!/usr/bin/env python3
"""Render real training traces, explicitly labelled as state replay.

Rendering writes recorded qpos to a separate visual scene. It is NOT an
additional physical verification. evaluation.json supplies independent results.
"""
import argparse
import json
import math
import shutil
from pathlib import Path

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from crossing_verified_env import NOARM_URDF, REWARD_NAMES

OUTCOME = {0: 'RUNNING', 1: 'STRICT SCREEN SUCCESS', 2: 'FAIL: FALL / BOUNDS',
           3: 'FAIL: COLLISION + TIMEOUT', 4: 'FAIL: TIMEOUT', 5: 'CURRICULUM ONLY: NOT A CROSSING'}


def annotate(rgb, lines):
    rgb = np.asarray(rgb)[..., :3].copy()
    cv2.rectangle(rgb, (0, 0), (rgb.shape[1], 28 * len(lines) + 10), (12, 15, 20), -1)
    for i, line in enumerate(lines):
        cv2.putText(rgb, line, (12, 26 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    .54, (240, 240, 235), 1, cv2.LINE_AA)
    return rgb


def make_scene(n, cfg, grid=False):
    import genesis as gs
    gs.init(backend=gs.gpu, seed=0, logging_level='warning')
    side = math.ceil(math.sqrt(n))
    spacing = (1.1, .9) if grid else (0., 0.)
    scene = gs.Scene(show_viewer=False,
        vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(n)),
                                         shadow=False, ambient_light=(.5, .5, .5)))
    scene.add_entity(morph=gs.morphs.Plane())
    scene.add_entity(morph=gs.morphs.Box(pos=(cfg['center'], 0, cfg['height'] / 2),
        size=(cfg['thickness'], .5, cfg['height']), fixed=True),
        surface=gs.surfaces.Default(color=(.8, .12, .10)))
    robot = scene.add_entity(morph=gs.morphs.URDF(file=NOARM_URDF))
    if grid:
        span = max(side * spacing[0], math.ceil(n / side) * spacing[1])
        pos = (span * .72, -span * .9, span * .92)
        lookat = (0, 0, .15)
        res = (1600, 1000)
    else:
        pos, lookat, res = (1.25, -1.6, .95), (.13, 0, .38), (960, 800)
    cam = scene.add_camera(res=res, pos=pos, lookat=lookat, fov=45, GUI=False)
    scene.build(n_envs=n, env_spacing=spacing, n_envs_per_row=side,
                center_envs_at_origin=True)
    # Rasterizer binds cameras to env 0 and adds its layout offset. Cancel
    # that offset for a global overview so the outer rows are not cropped.
    if grid:
        cam.set_pose(pos=np.asarray(pos) - scene.envs_offset[0],
                     lookat=np.asarray(lookat) - scene.envs_offset[0])
    return scene, robot, cam


def read_episode(run, row):
    pieces = []
    for file in sorted((run / 'traces').glob('*.h5')):
        with h5py.File(file) as h:
            start = int(h.attrs['global_step_start'])
            length = len(h['qpos'])
            a, b = max(row['start'], start), min(row['end'] + 1, start + length)
            if b <= a:
                continue
            sl = slice(a - start, b - start)
            keys = ('qpos', 'next_qpos', 'reward', 'reward_components', 'outcome',
                    'motor_current_peak', 'episode_id', 'hold')
            pieces.append({k: h[k][sl, row['env']] for k in keys})
    if not pieces:
        raise ValueError('No trace blocks for episode')
    data = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    if not np.all(data['episode_id'] == row['episode_id']):
        raise ValueError('Episode index / transition mismatch')
    return data


def main(a):
    torch.set_num_threads(1)
    run = a.run.resolve()
    cfg = json.loads((run / 'config.json').read_text())
    out = a.out.resolve() if a.out else run / 'videos'
    out.mkdir(parents=True, exist_ok=True)
    if a.grid:
        files = sorted((run / 'traces').glob('*.h5'))
        block_ids = list(range(max(0, len(files) - a.blocks), len(files)))
        n = min(cfg['envs'], a.grid_envs)
        # Large world extents are unreliable in some installed rasterizer
        # versions. Tile views of the same timestamp instead of dropping rows.
        per_view = min(n, a.envs_per_view)
        panels = math.ceil(n / per_view)
        cols = math.ceil(math.sqrt(panels))
        rows = math.ceil(panels / cols)
        scene, robot, cam = make_scene(per_view, cfg, grid=True)
        dest = out / f'parallel_{n}_actual_training_trace.mp4'
        if dest.exists():
            raise FileExistsError(dest)
        with imageio.get_writer(dest, fps=25, codec='libx264', quality=7,
                                macro_block_size=2) as writer:
            for idx in block_ids:
                with h5py.File(files[idx]) as h:
                    qpos = h['next_qpos'][:, :n]
                    r, outcome = h['reward'][:, :n], h['outcome'][:, :n]
                    for t in range(0, len(qpos), 2):
                        tiles = []
                        for panel in range(panels):
                            begin, end = panel * per_view, min(n, (panel + 1) * per_view)
                            poses = qpos[t, begin:end]
                            if len(poses) < per_view:
                                poses = np.concatenate((poses, np.repeat(poses[-1:], per_view - len(poses), 0)))
                            robot.set_qpos(poses, zero_velocity=True)
                            tile = np.asarray(cam.render(force_render=True)[0])[..., :3]
                            if tile.astype(float).std(axis=(0, 1)).mean() < 2.:
                                raise RuntimeError('Blank parallel frame; refusing a misleading training video')
                            tile = cv2.resize(tile, (800, 500))
                            cv2.putText(tile, f'Envs {begin}-{end-1}', (12, 28),
                                        cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
                            tiles.append(tile)
                        rgb = np.zeros((rows * 500 + 155, cols * 800, 3), dtype=np.uint8)
                        for panel, tile in enumerate(tiles):
                            y, x = (panel // cols) * 500 + 155, (panel % cols) * 800
                            rgb[y:y+500, x:x+800] = tile
                        lines = [f'{n} PARALLEL PHYSICS ENVIRONMENTS | ACTUAL TRAINING TRACE REPLAY',
                            f'PPO block={idx + 1} | t={float(h.attrs["global_step_start"] + t) * .02:.2f}s | R mean={r[t].mean():+.3f}',
                            f'Obstacle Y/X/Z=50/{cfg["thickness"]*100:g}/{cfg["height"]*100:g} cm | no arms | no base motors',
                            f'{panels} tiled views at the same timestamp; outcome validation uses original physics',
                            f'PD Kp=50 Kd=1.5 | peak motor limit=29.89A | seed={cfg["seed"]}']
                        writer.append_data(annotate(rgb, lines))
        print(dest, flush=True)
        return
    rows = [json.loads(line) for line in (run / 'episodes.jsonl').read_text().splitlines()]
    # Keep all success videos; representative failures are diverse in return and duration.
    successes = [r for r in rows if r['outcome'] == 1]
    failures = sorted((r for r in rows if r['outcome'] in (2, 3, 4)), key=lambda r: r['return_'])
    if a.all_failures:
        selected = successes + failures
    else:
        inds = np.linspace(0, max(0, len(failures) - 1), min(a.failures, len(failures)), dtype=int)
        selected = successes + [failures[i] for i in inds]
    if a.episode is not None:
        selected = [r for r in rows if r['episode_id'] == a.episode]
    scene, robot, cam = make_scene(1, cfg)
    index_path = out / 'video_index.json'
    report = json.loads(index_path.read_text()) if index_path.exists() else []
    for row in selected:
        if shutil.disk_usage(out).free < a.reserve_gb * 2**30:
            print('DISK_GUARD: video rendering stopped; original traces preserved', flush=True)
            break
        tag = 'success' if row['outcome'] == 1 else ('curriculum' if row['outcome'] == 5 else 'failure')
        dest = out / f'{tag}_episode_{row["episode_id"]:07d}.mp4'
        if dest.exists():
            continue
        data = read_episode(run, row)
        with imageio.get_writer(dest, fps=25, codec='libx264', quality=7, macro_block_size=2) as writer:
            frame_steps = list(range(0, len(data['qpos']), 2)) + [len(data['qpos'])]
            for t in frame_steps:
                j = min(t, len(data['qpos']) - 1)
                q = data['qpos'][j] if t < len(data['qpos']) else data['next_qpos'][-1]
                robot.set_qpos(q[None], zero_velocity=True)
                rgb = cam.render(force_render=True)[0]
                comp = data['reward_components'][j]
                terms = sorted(zip(REWARD_NAMES, comp), key=lambda x: abs(x[1]), reverse=True)[:3]
                lines = [f'ACTUAL PHYSICS TRACE REPLAY | ep {row["episode_id"]} | {OUTCOME[row["outcome"]]}',
                    f't={j * .02:.2f}s | reward={data["reward"][j]:+.3f} | total={data["reward"][:j+1].sum():+.2f}',
                    ' '.join(f'{k}={v:+.2f}' for k, v in terms),
                    f'Obstacle Y/X/Z=50/{cfg["thickness"]*100:g}/{cfg["height"]*100:g} cm | peak I={data["motor_current_peak"][j].max():.1f}A',
                    f'PPO iteration={row["iteration"]} | Kp=50 Kd=1.5 | friction=.85 | seed={cfg["seed"]}',
                    'Armless / free base / joint torque only; this movie is a replay, not a new test']
                frame = annotate(rgb, lines)
                writer.append_data(frame)
            for _ in range(15):
                writer.append_data(frame)
        report.append(dict(file=str(dest), **row))
        print(dest, flush=True)
    (out / 'video_index.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path)
    p.add_argument('--failures', type=int, default=24)
    p.add_argument('--all-failures', action='store_true')
    p.add_argument('--episode', type=int)
    p.add_argument('--grid', action='store_true')
    p.add_argument('--grid-envs', type=int, default=256)
    p.add_argument('--envs-per-view', type=int, default=64)
    p.add_argument('--blocks', type=int, default=8)
    p.add_argument('--reserve-gb', type=float, default=9.)
    main(p.parse_args())
