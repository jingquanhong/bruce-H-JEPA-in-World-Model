"""Generate publication-quality figures (300 DPI PNG) and LaTeX tables for paper drafting."""

import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
SUMMARY = CODE / 'results_summary'
OUT = SUMMARY / 'paper_figures'


def _load_json(path):
    return json.loads(Path(path).read_text())


def _sample_frames(video_path, fractions=(0.15, 0.40, 0.65, 0.90)):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f'Cannot open video: {video_path}')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
    frames = []
    for frac in fractions:
        idx = min(max(0, int(total * frac)), max(0, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f'Failed reading frame {idx} from {video_path}')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frames.append((idx / fps, rgb))
    cap.release()
    return frames


def make_fig1(rel, auto, zs):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), gridspec_kw={'width_ratios': [1.45, 1.0]})

    studies = [
        ('Micro-Control\n(192 runs)', rel['pooled64']),
        ('End-to-End Auto\n(144 runs)', auto['by_method']),
        ('Zero-Shot OOD\n(192 runs)', zs['by_method']),
    ]
    methods = [('hierarchy', 'H-JEPA (Ours)', '#1f77b4'),
               ('flat', 'Flat-JEPA', '#ff7f0e'),
               ('rule', 'Rule Baseline', '#7f7f7f')]

    x = np.arange(len(studies))
    w = 0.25
    for idx, (m_key, label, color) in enumerate(methods):
        rates, err_lo, err_hi = [], [], []
        for _, d in studies:
            g = d[m_key]
            r = g['success_rate'] * 100.0
            lo = r - g['wilson95_lower'] * 100.0
            hi = g['wilson95_upper'] * 100.0 - r
            rates.append(r)
            err_lo.append(max(0.0, lo))
            err_hi.append(max(0.0, hi))
        bars = ax1.bar(x + (idx - 1) * w, rates, width=w, label=label, color=color, alpha=0.9)
        ax1.errorbar(x + (idx - 1) * w, rates, yerr=[err_lo, err_hi], fmt='none',
                     ecolor='#222222', elinewidth=1.1, capsize=3)
        for b, r in zip(bars, rates):
            ax1.text(b.get_x() + b.get_width() / 2, r + 1.5, f'{r:.1f}%',
                     ha='center', va='bottom', fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([s[0] for s in studies])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel('Success Rate (%) with Wilson 95% CI')
    ax1.set_title('(a) Qualification Success Across Benchmarks')
    ax1.legend(loc='lower right', frameon=True, fontsize=8.5)
    ax1.grid(axis='y', linestyle='--', alpha=0.35)

    rel_tilts = {m: sum(1 for r in rel['cumulative_results']
                        if r['method'] == m and not r['success'] and r['outcome'] == 'tilt_over15')
                 for m, _, _ in methods}
    auto_tilts = {m: auto['by_method'][m]['failure_outcomes'].get('tilt_over15', 0) for m, _, _ in methods}
    zs_tilts = {m: zs['by_method'][m]['failure_outcomes'].get('tilt_over15', 0) for m, _, _ in methods}
    x2 = np.arange(3)
    w2 = 0.24
    for idx, (m_key, label, color) in enumerate(methods):
        vals = [rel_tilts[m_key], auto_tilts[m_key], zs_tilts[m_key]]
        bars = ax2.bar(x2 + (idx - 1) * w2, vals, width=w2, label=label, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, str(v),
                     ha='center', va='bottom', fontsize=9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(['192-Run Micro\n(32 high)', '144-Run Auto\n(32 high)', '192-Run OOD\n(64 pairs)'])
    ax2.set_ylim(0, 6.2)
    ax2.set_ylabel('Fall Count (tilt_over15)')
    ax2.set_title('(b) Fall Reduction Across Benchmarks')
    ax2.grid(axis='y', linestyle='--', alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT / 'fig1_benchmark_comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_fig2(ablation, auto):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    costs = [e['bypass_time_cost'] for e in ablation['sweep']]
    h_acc = [e['hierarchy']['overall_acc'] * 100.0 for e in ablation['sweep']]
    f_acc = [e['flat']['overall_acc'] * 100.0 for e in ablation['sweep']]

    ax1.axvspan(2.0, 4.0, color='#1f77b4', alpha=0.10, label='H-JEPA Stable Plateau (96.9%-100%)')
    ax1.plot(costs, h_acc, 'o-', color='#1f77b4', linewidth=2.2, label='H-JEPA (Ours)')
    ax1.plot(costs, f_acc, 's--', color='#ff7f0e', linewidth=1.8, label='Flat-JEPA')
    ax1.axvline(3.5, color='#333333', linestyle=':', linewidth=1.2, label='Default Cost (3.5)')
    ax1.set_xlabel('bypass_time_cost')
    ax1.set_ylabel('Bidirectional Route Match (%)')
    ax1.set_ylim(42, 106)
    ax1.set_title('(a) Macro Route-Cost Sensitivity (32 Paired Conditions)')
    ax1.legend(loc='lower right', fontsize=8.2)
    ax1.grid(True, linestyle='--', alpha=0.35)

    steady_ms = []
    for r in auto['records']:
        if r['method'] != 'hierarchy':
            continue
        jsonl = Path(r['run_dir']) / 'step_decisions.jsonl'
        if jsonl.is_file():
            for line in jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                ev = json.loads(line)
                if ev.get('stage', 0) > 0 and ev.get('inference_wall_s', 0.0) > 0.0:
                    steady_ms.append(ev['inference_wall_s'] * 1000.0)
    steady_ms = np.asarray(steady_ms)
    clipped = np.clip(steady_ms, 0, 22.0)
    ax2.hist(clipped, bins=24, color='#1f77b4', alpha=0.82, edgecolor='white')
    med = float(np.median(steady_ms))
    p95 = float(np.percentile(steady_ms, 95))
    ax2.axvline(med, color='#2ca02c', linestyle='--', linewidth=1.8, label=f'Median: {med:.2f} ms')
    ax2.axvline(p95, color='#ff7f0e', linestyle='-.', linewidth=1.8, label=f'P95: {p95:.2f} ms')
    ax2.axvline(20.0, color='#d62728', linestyle='-', linewidth=2.0, label='50 Hz Budget: 20.0 ms')
    ax2.set_xlabel('Online Replanning Inference Time (ms)')
    ax2.set_ylabel('Decision Calls (N=296)')
    ax2.set_title('(b) H-JEPA Steady-State Replanning Latency')
    ax2.legend(loc='upper right', fontsize=8.5)
    ax2.grid(axis='y', linestyle='--', alpha=0.35)

    fig.tight_layout()
    fig.savefig(OUT / 'fig2_ablation_and_latency.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def make_keyframe_grid(rows, title, out_path):
    fig, axes = plt.subplots(len(rows), 4, figsize=(12.0, 3.0 * len(rows)))
    for r_idx, (row_label, vid_path, fracs) in enumerate(rows):
        frames = _sample_frames(vid_path, fracs)
        for c_idx, (t_s, rgb) in enumerate(frames):
            ax = axes[r_idx, c_idx]
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f't = {t_s:.2f} s', fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=10, fontweight='bold')
    fig.suptitle(title, fontsize=12, fontweight='bold', y=0.99)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def write_latex_tables(auto, zs, ablation):
    b_m = auto['by_method']
    lt = auto['inference_latency_ms']
    zm = zs['by_method']
    z_hi = zs['by_method_and_route']
    z_ps = zs['paired_statistics']['overall']
    z_ps_hi = zs['paired_statistics']['high_bypass']

    tex = rf"""% Auto-generated publication tables for BRUCE H-JEPA
% Requires \usepackage{{booktabs}}

\begin{{table}}[t]
\centering
\caption{{End-to-End Autonomous Macro+Micro Paired Benchmark (48 paired conditions: 16 low + 32 high, 144 runs; \texttt{{bypass\_time\_cost}}=3.5).}}
\label{{tab:autonomous_144}}
\begin{{tabular}}{{lcccc}}
\toprule
Method & Success (48) & High Bypass (32) & Route Match & Mean Tilt ($^\circ$) \\
\midrule
H-JEPA (Ours) & \textbf{{{b_m['hierarchy']['successes']}/48 ({b_m['hierarchy']['success_rate']*100:.1f}\%)}} & \textbf{{{auto['by_method_and_route']['hierarchy']['high_bypass']['successes']}/32 ({auto['by_method_and_route']['hierarchy']['high_bypass']['success_rate']*100:.1f}\%)}} & {b_m['hierarchy']['route_match_count']}/48 ({b_m['hierarchy']['route_match_rate']*100:.1f}\%) & \textbf{{{b_m['hierarchy']['mean_max_tilt_deg']:.2f}}} \\
Flat-JEPA & {b_m['flat']['successes']}/48 ({b_m['flat']['success_rate']*100:.1f}\%) & {auto['by_method_and_route']['flat']['high_bypass']['successes']}/32 ({auto['by_method_and_route']['flat']['high_bypass']['success_rate']*100:.1f}\%) & {b_m['flat']['route_match_count']}/48 ({b_m['flat']['route_match_rate']*100:.1f}\%) & {b_m['flat']['mean_max_tilt_deg']:.2f} \\
Rule Baseline & {b_m['rule']['successes']}/48 ({b_m['rule']['success_rate']*100:.1f}\%) & {auto['by_method_and_route']['rule']['high_bypass']['successes']}/32 ({auto['by_method_and_route']['rule']['high_bypass']['success_rate']*100:.1f}\%) & 48/48 (100.0\%) & {b_m['rule']['mean_max_tilt_deg']:.2f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[t]
\centering
\caption{{Zero-Shot OOD Generalization (8 unseen scenarios $\times$ 8 fresh seeds = 64 pairs, 192 runs) and Online Inference Latency (50\,Hz budget = 20\,ms).}}
\label{{tab:ood192_latency}}
\begin{{tabular}}{{lccccc}}
\toprule
Method & OOD Overall (64) & OOD High (32) & Falls (\texttt{{tilt\_over15}}) & Mean Tilt ($^\circ$) & Latency Mean / P95 (ms) \\
\midrule
H-JEPA (Ours) & {zm['hierarchy']['successes']}/64 ({zm['hierarchy']['success_rate']*100:.1f}\%) & \textbf{{{z_hi['hierarchy']['high_bypass']['successes']}/32 ({z_hi['hierarchy']['high_bypass']['success_rate']*100:.1f}\%)}} & \textbf{{{zm['hierarchy']['tilt_over15_count']}}} & \textbf{{{zm['hierarchy']['mean_max_tilt_deg']:.2f}}} & {lt['hierarchy']['steady_mean_ms']:.2f} / {lt['hierarchy']['steady_p95_ms']:.2f} \\
Flat-JEPA & {zm['flat']['successes']}/64 ({zm['flat']['success_rate']*100:.1f}\%) & {z_hi['flat']['high_bypass']['successes']}/32 ({z_hi['flat']['high_bypass']['success_rate']*100:.1f}\%) & {zm['flat']['tilt_over15_count']} & {zm['flat']['mean_max_tilt_deg']:.2f} & {lt['flat']['steady_mean_ms']:.2f} / {lt['flat']['steady_p95_ms']:.2f} \\
Rule Baseline & {zm['rule']['successes']}/64 ({zm['rule']['success_rate']*100:.1f}\%) & {z_hi['rule']['high_bypass']['successes']}/32 ({z_hi['rule']['high_bypass']['success_rate']*100:.1f}\%) & {zm['rule']['tilt_over15_count']} & {zm['rule']['mean_max_tilt_deg']:.2f} & --- \\
\midrule
\multicolumn{{6}}{{l}}{{\small Paired $t$-test on OOD max tilt (H-JEPA vs.\ Rule): $p={z_ps['hierarchy_vs_rule']['paired_t_tilt_one_sided_p']:.4f}$ (overall), $p={z_ps_hi['hierarchy_vs_rule']['paired_t_tilt_one_sided_p']:.4f}$ (high-obstacle).}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    (OUT / 'paper_tables.tex').write_text(tex)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rel = _load_json(SUMMARY / 'reliability64_report_v1/report.json')
    auto = _load_json(SUMMARY / 'autonomous_bench96_v1/summary.json')
    zs = _load_json(SUMMARY / 'zeroshot_ood192_v1/summary.json')
    ablation = _load_json(SUMMARY / 'autonomous_bench96_v1/ablation_summary.json')

    make_fig1(rel, auto, zs)
    make_fig2(ablation, auto)
    make_keyframe_grid(
        [
            ('Low Obstacle\n(Auto Cross, 9.06 s)', SUMMARY / 'autonomous_bench96_v1/verify_auto_v2_low_h/execution.mp4', (0.30, 0.50, 0.70, 0.92)),
            ('High Obstacle\n(Auto Bypass, 43.98 s)', SUMMARY / 'autonomous_bench96_v1/verify_auto_v2_high_h/execution.mp4', (0.15, 0.45, 0.75, 0.95)),
        ],
        'End-to-End Autonomous Bidirectional Route Switching (H-JEPA, No Height Rule)',
        OUT / 'fig3_autonomous_keyframes.png',
    )
    make_keyframe_grid(
        [
            ('Rule Baseline\n(tilt_over15: 15.87 deg)', ROOT / 'results/runs/autonomous_bench96_v1/bypass_crenellated_bridge_v1_s91408__rule/execution.mp4', (0.20, 0.55, 0.82, 0.98)),
            ('H-JEPA (Ours)\n(Success, 7.65 deg)', ROOT / 'results/runs/autonomous_bench96_v1/bypass_crenellated_bridge_v1_s91408__hierarchy/execution.mp4', (0.20, 0.55, 0.80, 0.96)),
        ],
        'Paired Comparison on High Obstacle (s91408): Rule Fall vs. H-JEPA Success',
        OUT / 'fig4_rule_fail_vs_hjepa_success.png',
    )
    write_latex_tables(auto, zs, ablation)
    print('Generated:', sorted(p.name for p in OUT.iterdir()))


if __name__ == '__main__':
    main()
