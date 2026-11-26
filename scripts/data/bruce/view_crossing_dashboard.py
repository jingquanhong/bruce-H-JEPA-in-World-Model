#!/usr/bin/env python3
"""Local read-only dashboard; does not import Genesis or start GPU simulations."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import tkinter as tk
from tkinter import ttk

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib import font_manager

from watch_crossing_status import read_json, training_pids

BG = '#101721'
PANEL = '#192330'
FG = '#edf3fa'
MUTED = '#a6b4c5'
ACCENT = '#63d8c3'
BLUE = '#79b7ff'
ORANGE = '#efbc79'
RED = '#e68f99'


class Records:
    def __init__(self):
        self.cache = {}

    def rows(self, path):
        try:
            stamp = (path.stat().st_mtime_ns, path.stat().st_size)
        except OSError:
            return []
        cached = self.cache.get(path)
        if cached and cached[0] == stamp:
            return cached[1]
        records = []
        try:
            for line in path.read_text().splitlines():
                try:
                    records.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            return []
        self.cache[path] = (stamp, records)
        return records


class Dashboard:
    def __init__(self, window, root):
        self.window, self.root = window, root
        self.records = Records()
        self.runs = []
        self.plot_signature = None
        self.first_render = True
        self.gpu = None
        self.gpu_lock = threading.Lock()
        self.closed = threading.Event()
        self.auto = tk.BooleanVar(value=True)
        window.title('BRUCE · 越障训练看板')
        window.configure(bg=BG)
        width = min(1460, window.winfo_screenwidth() - 100)
        height = min(990, window.winfo_screenheight() - 130)
        window.geometry(f'{width}x{height}+40+40')
        window.minsize(950, 720)
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox', fieldbackground=PANEL, background=PANEL,
                        foreground=FG, arrowcolor=FG, padding=7)
        style.map('TCombobox', fieldbackground=[('readonly', PANEL)],
                  foreground=[('readonly', FG)])
        style.configure('Track.Horizontal.TProgressbar', background=ACCENT,
                        troughcolor='#2b394a', borderwidth=0, thickness=7)
        self.shell = tk.Frame(window, bg=BG)
        self.shell.pack(fill='both', expand=True, padx=26, pady=20)
        header = tk.Frame(self.shell, bg=BG)
        header.pack(fill='x')
        self.label(header, 'BRUCE  /  越障训练', 24, bold=True).pack(side='left')
        self.clock = self.label(header, '', 11, MUTED)
        self.clock.pack(side='right')
        controls = tk.Frame(self.shell, bg=BG)
        controls.pack(fill='x', pady=(14, 10))
        self.picker = ttk.Combobox(controls, state='readonly', width=49, font=('Noto Sans CJK SC', 10))
        self.picker.pack(side='left')
        self.picker.bind('<<ComboboxSelected>>', self.select_run)
        tk.Checkbutton(controls, text='自动跟随最新训练', variable=self.auto, bg=BG,
                       fg=FG, selectcolor=PANEL, activebackground=BG,
                       activeforeground=FG, font=('Noto Sans CJK SC', 10)).pack(side='left', padx=15)
        self.state = self.label(controls, '', 12, ACCENT, bold=True)
        self.state.pack(side='right')
        self.task = self.label(self.shell, '', 10, MUTED)
        self.task.pack(anchor='w', pady=(0, 12))
        cards = tk.Frame(self.shell, bg=BG)
        cards.pack(fill='x')
        self.cards = []
        for i, title in enumerate(('本批训练轮数', '新增环境步数', '严格越障成功', '已结束回合')):
            cards.columnconfigure(i, weight=1, uniform='cards')
            card = tk.Frame(cards, bg=PANEL, padx=17, pady=12)
            card.grid(row=0, column=i, sticky='nsew', padx=(0 if i == 0 else 6, 0 if i == 3 else 6))
            self.label(card, title, 11, MUTED, bg=PANEL).pack(anchor='w')
            value = self.label(card, '—', 27, FG, bold=True, bg=PANEL)
            value.pack(anchor='w', pady=(4, 0))
            note = self.label(card, '', 10, MUTED, bg=PANEL)
            note.pack(anchor='w')
            self.cards.append((value, note))
        self.progress = ttk.Progressbar(self.shell, style='Track.Horizontal.TProgressbar', maximum=100)
        self.progress.pack(fill='x', pady=(12, 9))
        self.metrics = self.label(self.shell, '', 10, MUTED)
        self.metrics.pack(anchor='w')
        footer = tk.Frame(self.shell, bg=BG)
        footer.pack(side='bottom', fill='x')
        families = {font.name for font in font_manager.fontManager.ttflist}
        chart_font = next((name for name in ('Noto Sans CJK SC', 'Noto Sans CJK JP',
                                             'WenQuanYi Micro Hei') if name in families), 'DejaVu Sans')
        matplotlib.rcParams.update({'font.family': chart_font, 'axes.unicode_minus': False})
        self.figure = Figure(figsize=(12, 5.5), dpi=100, facecolor=BG)
        self.axes = self.figure.subplots(2, 2)
        self.figure.subplots_adjust(left=.065, right=.98, bottom=.085, top=.93, hspace=.58, wspace=.23)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.shell)
        self.canvas.get_tk_widget().configure(bg=BG, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill='both', expand=True, pady=(8, 6))
        self.resource = self.label(footer, '', 10, MUTED)
        self.resource.pack(anchor='w')
        self.evidence = self.label(footer, '完整越障：双脚越过、无碰撞、不绕行、站稳 1 秒。训练筛选成功需另做独立评估。', 10, FG)
        self.evidence.pack(anchor='w', pady=(8, 0))
        self.path = self.label(footer, '', 9, MUTED, wraplength=width - 80)
        self.path.pack(anchor='w', pady=(4, 0))
        self.label(footer, '每 2 秒读取日志 · 关闭看板不影响训练 · 原终端状态窗口继续保留', 9, MUTED).pack(anchor='w', pady=(4, 0))
        window.protocol('WM_DELETE_WINDOW', self.close)
        threading.Thread(target=self.poll_gpu, daemon=True).start()
        self.tick()

    @staticmethod
    def label(parent, text, size, color=FG, bold=False, bg=BG, **kwargs):
        return tk.Label(parent, text=text, bg=bg, fg=color, anchor='w',
                        font=('Noto Sans CJK SC', size, 'bold' if bold else 'normal'), **kwargs)

    def close(self):
        self.closed.set()
        self.window.destroy()

    def select_run(self, _event):
        self.auto.set(False)
        self.plot_signature = None
        self.tick(schedule=False)

    def poll_gpu(self):
        while not self.closed.is_set():
            try:
                p = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
                                    '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
                values = [s.strip() for s in p.stdout.splitlines()[0].split(',')] if p.returncode == 0 else None
            except (OSError, IndexError, subprocess.TimeoutExpired):
                values = None
            with self.gpu_lock:
                self.gpu = values
            self.closed.wait(6)

    def discover(self):
        runs = []
        for f in self.root.glob('*/config.json'):
            c = read_json(f)
            try:
                # A recovery snapshot copies another run's config; it is not a new run.
                if c.get('out') and Path(c['out']).resolve() == f.parent.resolve():
                    runs.append((f.stat().st_mtime_ns, f.parent))
            except OSError:
                continue
        return [p for _, p in sorted(runs, reverse=True)]

    def style_axis(self, ax, title, ylabel, xlabel='本批 PPO 轮数'):
        ax.clear()
        ax.set_facecolor(BG)
        ax.set_title(title, loc='left', fontsize=11, color=FG, pad=12)
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
        ax.tick_params(colors=MUTED, labelsize=8, length=0, pad=6)
        ax.grid(axis='y', color='#2b394a', linewidth=.6)
        ax.set_axisbelow(True)
        for side, spine in ax.spines.items():
            spine.set_visible(side in ('left', 'bottom'))
            spine.set_color('#344356')

    def plots(self, rows, episodes):
        x = [r['iteration'] for r in rows]
        specifications = [(self.axes[0, 0], '每轮平均奖励', '奖励 / 环境步', 'rollout_reward', BLUE),
                          (self.axes[0, 1], '严格越障成功次数', '累计次数', 'successes_total', ACCENT),
                          (self.axes[1, 0], '完整回合平均回报', '回报 / 回合', 'mean_episode_return', ORANGE)]
        for ax, title, ylabel, key, color in specifications:
            self.style_axis(ax, title, ylabel)
            points = [(r['iteration'], r.get(key, 0)) for r in rows
                      if key != 'mean_episode_return' or r.get('episodes', 0) > 0]
            if points:
                ax.plot(*zip(*points), color=color, linewidth=1.6)
                ax.set_xlim(min(x), max(x) if len(set(x)) > 1 else min(x) + 1)
                if key == 'successes_total':
                    ax.set_ylim(0, max(1, max(v for _, v in points) * 1.15))
                else:
                    ax.margins(y=.15)
            else:
                ax.text(.5, .5, '等待完整回合记录', color=MUTED, ha='center', transform=ax.transAxes)
        ax = self.axes[1, 1]
        self.style_axis(ax, '回合结束结果', '回合数', '')
        counts = Counter(int(e['outcome']) for e in episodes if 'outcome' in e)
        labels = ['严格成功', '摔倒/越界', '碰撞超时', '普通超时', '站稳练习']
        bars = ax.bar(labels, [counts[i] for i in range(1, 6)],
                      color=[ACCENT, RED, '#cb9c72', BLUE, '#8e9ba9'], width=.56)
        ax.set_ylim(0, max(1, max(counts.values(), default=0) * 1.25))
        for bar, i in zip(bars, range(1, 6)):
            ax.annotate(f'{counts[i]:,}', (bar.get_x() + bar.get_width()/2, bar.get_height()),
                        xytext=(0, 5), textcoords='offset points', ha='center', color=FG, fontsize=9)
        self.canvas.draw_idle()

    def tick(self, schedule=True):
        try:
            self.update()
        except (OSError, ValueError, KeyError) as exc:
            self.state.configure(text='读取中，稍后重试', fg=ORANGE)
            print(f'Dashboard read retry: {exc}', flush=True)
        if schedule and not self.closed.is_set():
            self.window.after(2000, self.tick)

    def update(self):
        self.clock.configure(text=datetime.now().strftime('%Y-%m-%d  %H:%M:%S'))
        selected = self.picker.get()
        self.runs = self.discover()
        self.picker.configure(values=[p.name for p in self.runs])
        if not self.runs:
            self.state.configure(text='等待训练数据')
            return
        if self.auto.get() or selected not in [p.name for p in self.runs]:
            self.picker.set(self.runs[0].name)
        run = next(p for p in self.runs if p.name == self.picker.get())
        cfg, summary = read_json(run/'config.json'), read_json(run/'summary.json')
        rows = self.records.rows(run/'progress.jsonl')
        episodes = self.records.rows(run/'episodes.jsonl')
        last = rows[-1] if rows else {}
        pids = training_pids(run)
        iteration, target = last.get('iteration', 0), cfg.get('iterations', 0)
        if pids:
            state, color = ('正在训练' if rows else '正在初始化'), ACCENT
        elif summary and target and iteration >= target:
            state, color = '本批已完成', BLUE
        elif summary:
            state, color = '本批提前结束', ORANGE
        else:
            state, color = '未运行 / 已中断', ORANGE
        self.state.configure(text=f'● {state}', fg=color)
        self.task.configure(text=f'障碍高 {cfg.get("height", 0)*100:g} cm · 厚 {cfg.get("thickness", 0)*100:g} cm · 宽 50 cm'
                            f'    |    {cfg.get("envs", 0):,} 个并行环境    |    自由基座 · 无臂 BRUCE')
        completed = last.get('episodes_total', 0)
        successes = last.get('successes_total', 0)
        seconds = last.get('seconds', 0)
        steps = last.get('environment_steps', 0)
        values = [(f'{iteration:,} / {target:,}', '本批轮数，从接续模型重新计数'),
                  (f'{steps:,}', f'平均 {steps / seconds:,.0f} 步/秒' if seconds else '等待首轮数据'),
                  (f'{successes:,}', f'训练筛选成功率 {successes / completed * 100:.2f}%' if completed else '等待完整回合'),
                  (f'{completed:,}', '站稳练习单独记录，不算越障成功')]
        for (value, note), (text, detail) in zip(self.cards, values):
            value.configure(text=text)
            note.configure(text=detail)
        self.progress['value'] = min(100, iteration / target * 100) if target else 0
        checkpoint = run/'latest.pt'
        saved = datetime.fromtimestamp(checkpoint.stat().st_mtime).strftime('%H:%M:%S') if checkpoint.exists() else '尚未保存'
        evaluation = '尚未完成独立评估' if summary.get('independent_eval_successes') is None else f'独立评估成功：{summary["independent_eval_successes"]}'
        self.metrics.configure(text=f'本批耗时 {seconds/60:.1f} 分钟    ·    最近模型保存 {saved}    ·    {evaluation}'
                               f'    ·    PID {", ".join(map(str, pids)) or "无"}')
        signature = (run, len(rows), len(episodes), rows[-1].get('iteration') if rows else None)
        if signature != self.plot_signature:
            self.plots(rows, episodes)
            self.plot_signature = signature
        with self.gpu_lock:
            gpu = list(self.gpu) if self.gpu else None
        resource = f'磁盘剩余 {shutil.disk_usage(run).free / 2**30:.1f} GiB'
        if gpu and len(gpu) == 5:
            resource = f'{gpu[0]}    ·    整机 GPU {gpu[1]}%    ·    显存 {gpu[2]} / {gpu[3]} MiB    ·    {gpu[4]}°C    ·    ' + resource
        self.resource.configure(text=resource)
        self.path.configure(text=f'数据：{run}')
        if self.first_render:
            print(json.dumps({'dashboard_ready': True, 'run': str(run), 'state': state,
                              'iteration': iteration, 'steps': steps, 'strict_successes': successes,
                              'recorded_episode_outcomes': len(episodes)}, ensure_ascii=False), flush=True)
            self.first_render = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error('--root must be an existing training output directory')
    window = tk.Tk()
    Dashboard(window, args.root.resolve())
    window.mainloop()


if __name__ == '__main__':
    main()
