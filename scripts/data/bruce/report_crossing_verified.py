#!/usr/bin/env python3
"""Summarize recorded evidence; never infer success from episode reward."""
import argparse
import json
from pathlib import Path
from collections import Counter
import h5py
import numpy as np


def main(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary = []
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for run in sorted(root.iterdir()):
        if not run.is_dir() or not (run / 'config.json').exists():
            continue
        config = json.loads((run / 'config.json').read_text())
        if not (run / 'progress.jsonl').exists():
            continue
        progress = [json.loads(l) for l in (run / 'progress.jsonl').read_text().splitlines()]
        episodes = [json.loads(l) for l in (run / 'episodes.jsonl').read_text().splitlines()] if (run / 'episodes.jsonl').exists() else []
        counts = Counter(e['outcome'] for e in episodes)
        chunks = sorted((run / 'traces').glob('*.h5'))
        actual_reward = []
        iterations = []
        max_phase = []
        for hfile in chunks:
            with h5py.File(hfile) as h:
                actual_reward.append(float(h['reward'][:].mean()))
                iterations.append(int(hfile.stem.split('_')[-1]))
                max_phase.append(int(h['waypoint_phase'][:].max()) if 'waypoint_phase' in h else 0)
        x = [p['iteration'] for p in progress]
        label = f'{run.name} ({config["height"]*100:g}cm)'
        axes[0, 0].plot(iterations, actual_reward, label=label, linewidth=1.)
        axes[0, 1].plot(x, [p['successes_total'] for p in progress], label=label)
        axes[1, 0].plot(x, [p['mean_episode_return'] for p in progress], label=label, linewidth=1.)
        axes[1, 1].plot(iterations, max_phase, label=label, linewidth=1.)
        summary.append(dict(run=str(run), height_m=config['height'], thickness_m=config['thickness'],
            final_dimensions=abs(config['height']-.08)<1e-6 and abs(config['thickness']-.08)<1e-6,
            last_progress=progress[-1] if progress else None,
            completed_episodes=len(episodes), strict_full_crossing_screens=counts[1],
            falls_or_bounds=counts[2], collision_timeouts=counts[3], timeouts=counts[4],
            curriculum_only_settles=counts[5], trace_blocks=len(chunks),
            trace_gb=sum(f.stat().st_size for f in chunks)/2**30,
            videos=len(list((run/'videos').glob('**/*.mp4'))) if (run/'videos').exists() else 0,
            finished=(run/'summary.json').exists(), hardware_qualified=False))
    for ax, title, ylabel in zip(axes.flat,
        ['Actual raw transition rewards (no bootstrap)', 'Strict full-start crossing screens',
         'Mean completed episode return', 'Highest waypoint phase in each block'],
        ['reward / transition', 'cumulative count', 'episode return', 'phase']):
        ax.set(title=title, xlabel='PPO update', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle('Armless BRUCE | physical joint torques only | screens are not hardware qualification')
    fig.tight_layout()
    fig.savefig(root/'training_evidence.png', dpi=150)
    plt.close(fig)
    (root/'training_evidence.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    main(p.parse_args().root.resolve())
