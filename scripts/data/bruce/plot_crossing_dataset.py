#!/usr/bin/env python3
"""Plot one recorded crossing episode: trajectory, joint torque and motor speed.

Reads an exported crossing HDF5 (export_model_crossing_dataset.py output) and
renders a static figure for the README. No simulator, no hardware I/O.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

for _font in ('Noto Sans CJK SC', 'Noto Sans CJK JP', 'Noto Serif CJK JP', 'WenQuanYi Micro Hei', 'Droid Sans Fallback'):
    if any(f.name == _font for f in matplotlib.font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
        break
plt.rcParams['axes.unicode_minus'] = False

JOINT_NAMES = ['R_yaw', 'R_pitch', 'R_roll', 'R_knee', 'R_ankle',
               'L_yaw', 'L_pitch', 'L_roll', 'L_knee', 'L_ankle']
COLORS = ['#e4572e', '#f3a712', '#2e86ab', '#17a398', '#7d5ba6',
          '#c06548', '#d4a373', '#4f7cac', '#5b8c5a', '#8d99ae']


def main(a):
    with h5py.File(a.dataset, 'r') as f:
        qpos = f['qpos'][:]
        bounds = f['foot_bounds'][:]
        obstacle = f['obstacle'][0]
        torque = f['applied_motor_torque'][:]
        speed = f['motor_speed'][:]
        contact = f['contact'][:]
        timestamp = f['timestamp_s'][:]
        torque_dt_s = float(f.attrs.get('local_actuator_dt_s', f.attrs.get('torque_dt_s', 0.005)))
        title = a.title or Path(a.dataset).stem

    t = timestamp - timestamp[0]
    # Each control step carries four 5 ms torque commands; expand the clock so
    # the motor traces line up with the commanded torque trace.
    substeps = torque.shape[1]
    t_sub = (np.repeat(t, substeps) + np.tile(np.arange(substeps) * torque_dt_s, len(t)))
    # obstacle schema: width_y, thickness_x, height_z, center_x, friction
    thickness, height, center_x = obstacle[1], obstacle[2], obstacle[3]
    far_x = center_x + thickness / 2

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), constrained_layout=True)
    fig.suptitle(title, fontsize=13)

    ax = axes[0]
    ax.add_patch(Rectangle((center_x - thickness / 2, 0), thickness, height,
                           facecolor='#d94f4f', edgecolor='#8c2f2f', alpha=.85, zorder=3))
    for k, (name, color) in enumerate((('右脚', '#e4572e'), ('左脚', '#2e86ab'))):
        lo = bounds[:, k, 0]
        hi = bounds[:, k, 1]
        ax.plot(lo[:, 0], lo[:, 2], color=color, lw=2.0, label=f'{name} 足底')
        ax.plot(hi[:, 0], hi[:, 2], color=color, lw=1.0, ls='--', alpha=.7)
        ax.plot([lo[0, 0], hi[0, 0]], [lo[0, 2], hi[0, 2]], color=color, lw=3.5, alpha=.5)
    ax.plot(qpos[:, 0], qpos[:, 2], color='#333333', lw=1.8, marker='o', ms=2.5,
            label='基座原点')
    ax.axvline(far_x, color='#8c2f2f', ls=':', lw=1.2, label='障碍远端')
    ax.set_xlabel('x / m（前向）')
    ax.set_ylabel('z / m')
    ax.set_title('XZ 平面轨迹与障碍')
    ax.set_aspect('equal', adjustable='datalim')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc='lower right')

    ax = axes[1]
    for j in range(torque.shape[-1]):
        ax.plot(t_sub, torque[:, :, j].reshape(-1), lw=1.0, color=COLORS[j], label=JOINT_NAMES[j])
    ax.axhline(10.46, color='#8c2f2f', ls='--', lw=1.0)
    ax.axhline(-10.46, color='#8c2f2f', ls='--', lw=1.0)
    ax.set_xlabel('时间 / s')
    ax.set_ylabel('电机力矩 / N·m')
    ax.set_title('10 个腿关节电机力矩（虚线 = BEAR 峰值 10.46 N·m）')
    ax.grid(alpha=.25)
    ax.legend(fontsize=6.5, ncol=2)

    ax = axes[2]
    for j in range(speed.shape[-1]):
        ax.plot(t_sub, speed[:, :, j].reshape(-1), lw=1.0, color=COLORS[j], label=JOINT_NAMES[j])
    ax.axhline(10.0, color='#8c2f2f', ls='--', lw=1.0)
    ax.axhline(-10.0, color='#8c2f2f', ls='--', lw=1.0)
    for k, name in enumerate(('右脚', '左脚')):
        for i in np.nonzero(np.diff(contact[:, k].astype(int)))[0]:
            ax.axvline(t[i + 1], color=('#e4572e' if k == 0 else '#2e86ab'),
                       ls='-.', lw=1.0, alpha=.8)
    ax.set_xlabel('时间 / s')
    ax.set_ylabel('电机转速 / rad/s')
    ax.set_title('电机转速（虚线 = 保护阈值 10 rad/s，点划线 = 触地切换）')
    ax.grid(alpha=.25)
    ax.legend(fontsize=6.5, ncol=2)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f'saved {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--title', type=str, default=None)
    main(p.parse_args())
