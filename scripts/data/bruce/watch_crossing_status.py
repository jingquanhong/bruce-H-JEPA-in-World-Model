#!/usr/bin/env python3
"""Read-only, CPU-only live view of recorded BRUCE crossing training progress."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def last_progress(path):
    try:
        with path.open('rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 65536))
            lines = f.read().splitlines()
        for line in reversed(lines):
            try:
                return json.loads(line)
            except ValueError:
                continue
    except OSError:
        pass
    return {}


def training_pids(run):
    matches = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if not any(Path(a).name == 'train_crossing_verified.py' for a in args):
                continue
            i = args.index('--out')
            if Path(args[i + 1]).resolve() == run.resolve():
                matches.append(int(proc.name))
        except (OSError, ValueError, IndexError):
            continue
    return matches


def newest_run(root):
    candidates = []
    for config in root.glob('*/config.json'):
        try:
            if read_json(config).get('out'):
                candidates.append((config.stat().st_mtime_ns, config.parent))
        except OSError:
            continue
    return max(candidates, default=(0, None))[1]


def gpu_status():
    if not shutil.which('nvidia-smi'):
        return '无法读取（未找到 nvidia-smi）'
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2)
        if result.returncode:
            return '暂时无法读取'
        rows = []
        for line in result.stdout.splitlines():
            name, utilization, used, total, temperature = [v.strip() for v in line.split(',')]
            rows.append(f'{name} | 利用率 {utilization}% | 显存 {used}/{total} MiB | {temperature}°C')
        return '\n     '.join(rows)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return '暂时无法读取'


def snapshot(run):
    cfg = read_json(run / 'config.json')
    progress = last_progress(run / 'progress.jsonl')
    summary = read_json(run / 'summary.json')
    pids = training_pids(run)
    iteration = progress.get('iteration', summary.get('iterations', 0))
    target = cfg.get('iterations', 0)
    if pids:
        state = '正在训练' if progress else '正在初始化，等待首轮日志'
    elif summary and target and iteration >= target:
        state = '已完成本批训练'
    elif summary:
        state = '已提前结束（查看日志确认原因）'
    else:
        state = '未运行或意外中断（查看日志确认原因）'
    elapsed = progress.get('seconds', summary.get('seconds', 0))
    speed = progress.get('environment_steps', 0) / elapsed if elapsed else 0
    percent = min(100., iteration / target * 100) if target else 0
    bar = '█' * int(percent / 4) + '░' * (25 - int(percent / 4))
    latest = run / 'latest.pt'
    saved = datetime.fromtimestamp(latest.stat().st_mtime).strftime('%m-%d %H:%M:%S') if latest.exists() else '尚未保存'
    updated = run / 'progress.jsonl'
    age = max(0, time.time() - updated.stat().st_mtime) if updated.exists() else None
    source = cfg.get('resume')
    lines = [
        f'BRUCE · 高 {cfg.get("height", 0)*100:g} cm / 厚 {cfg.get("thickness", 0)*100:g} cm 越障训练状态（每 2 秒刷新）',
        f'当前时间：{datetime.now():%Y-%m-%d %H:%M:%S}',
        f'状态：{state}    PID：{", ".join(map(str, pids)) or "无"}',
        f'轮数：{iteration:,} / {target:,}  [{bar}] {percent:.1f}%',
        '轮数、步数及成功数均为本批训练统计。',
        f'环境步数：{progress.get("environment_steps", summary.get("environment_steps", 0)):,}'
        f'    并行环境：{cfg.get("envs", "未知")}    平均速度：{speed:,.0f} 步/秒',
        f'严格越障成功数（训练筛选）：{progress.get("successes_total", summary.get("strict_screen_successes", 0)):,}'
        f'    已结束回合：{progress.get("episodes_total", summary.get("episodes", 0)):,}',
        '独立评估：' + ('尚未完成' if summary.get('independent_eval_successes') is None
                         else str(summary['independent_eval_successes'])),
        f'训练耗时：{elapsed / 60:.1f} 分钟    最近模型保存：{saved}',
        f'最近进度距今：{age:.0f} 秒' if age is not None else '最近进度：等待日志',
        f'障碍：高 {cfg.get("height", 0)*100:g} cm / 厚 {cfg.get("thickness", 0)*100:g} cm / 宽 50 cm',
        f'磁盘剩余：{shutil.disk_usage(run).free / 2**30:.1f} GiB',
        f'数据目录：{run}',
        f'接续模型：{source or "从头训练"}',
        '',
        '该窗口只读取状态；关闭窗口或按 Ctrl+C 不会停止训练。',
        '训练结束后不会自动开启下一批；自动跟随本输出目录下的新训练。',
    ]
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--run', type=Path, help='固定查看某批训练；省略时自动跟随最新训练')
    parser.add_argument('--interval', type=float, default=2.)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < .5:
        parser.error('--interval must be at least 0.5 seconds')
    if not args.root.is_dir():
        parser.error('--root does not exist')
    gpu = ''
    next_gpu_read = 0
    try:
        while True:
            run = args.run or newest_run(args.root)
            if time.monotonic() >= next_gpu_read:
                gpu = gpu_status()
                next_gpu_read = time.monotonic() + 6
            message = snapshot(run) if run else '等待训练目录出现……'
            if sys.stdout.isatty() and not args.once:
                sys.stdout.write('\033[2J\033[H')
            print(message + '\n\nGPU：' + gpu, flush=True)
            if args.once:
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\n已关闭状态窗口，训练进程不受影响。')


if __name__ == '__main__':
    main()
