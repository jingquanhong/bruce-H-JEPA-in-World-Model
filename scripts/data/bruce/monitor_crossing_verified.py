#!/usr/bin/env python3
"""Assess a long training run, retain annotated media, and rank actual policies.

This monitor never starts or controls real robot motors. It accepts a local
training run and exits after its summary appears and final assessment finishes.
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def main(a):
    run = a.run.resolve()
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    assessed = set()
    rankings = []
    def command(script, args, log):
        if shutil.disk_usage(run).free < a.reserve_gb * 2**30:
            return False
        with log.open('w') as f:
            result = subprocess.run([sys.executable, str(here / script), *map(str, args)],
                                    cwd=root, stdout=f, stderr=subprocess.STDOUT)
        return result.returncode == 0
    def assess(checkpoint, final=False):
        import torch
        checkpoint_bytes = checkpoint.read_bytes()
        data = torch.load(io.BytesIO(checkpoint_bytes), map_location='cpu', weights_only=False)
        iteration = data['iteration']
        digest = hashlib.sha256(checkpoint_bytes).hexdigest()
        identity = (digest, final)
        if identity in assessed:
            return
        assessed.add(identity)
        suffix = '_final' if final else ''
        folder = run / 'assessments' / f'iteration_{iteration:06d}_{digest[:8]}{suffix}'
        folder.mkdir(parents=True, exist_ok=True)
        frozen = folder / 'policy.pt'
        frozen.write_bytes(checkpoint_bytes)
        seeds = (1701, 2903, 4109) if final else (1701,)
        reports = []
        for seed in seeds:
            out = folder / f'eval_seed_{seed}'
            ok = command('evaluate_crossing_verified.py',
                         ['--checkpoint', frozen, '--out', out, '--envs', a.eval_envs, '--seed', seed],
                         folder / f'eval_seed_{seed}.log')
            if ok:
                reports.append(json.loads((out / 'evaluation.json').read_text()))
        if not reports:
            return
        trials = sum(r['trials'] for r in reports)
        successes = sum(r['successes'] for r in reports)
        rank = dict(checkpoint=str(frozen), iteration=iteration, sha256=digest,
                    trials=trials, successes=successes, success_rate=successes / trials,
                    final_dimensions=all(r['final_task'] for r in reports),
                    hardware_qualified=False)
        rankings.append(rank)
        rankings.sort(key=lambda r: (r['success_rate'], r['trials']), reverse=True)
        (run / 'policy_ranking.json').write_text(json.dumps(rankings, indent=2))
        # A distinct name is created only after independent final-task evidence.
        if rank['final_dimensions'] and trials >= 128 and successes / trials >= .9:
            destination = run / 'independently_validated_sim_policy.pt'
            if not destination.exists() or rankings[0]['sha256'] == digest:
                shutil.copy2(frozen, destination)
        # Save all independently successful traces and a diverse failure sample.
        for report in reports:
            seed = report['seed']
            out = folder / f'eval_seed_{seed}'
            command('export_crossing_episodes.py', ['--run', out, '--failures', 8],
                    folder / f'export_seed_{seed}.log')
        # Final policy evaluation videos are additional to actual training videos.
        if final:
            out = folder / f'eval_seed_{reports[0]["seed"]}'
            command('render_crossing_verified.py', ['--run', out, '--failures', 24],
                    folder / 'render_evaluation.log')
    while True:
        summary = run / 'summary.json'
        progress = run / 'progress.jsonl'
        process_file = run / 'process.json'
        if process_file.exists() and not summary.exists():
            pid = json.loads(process_file.read_text())['training_pid']
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                status = dict(state='trainer_exited_without_summary', training_pid=pid,
                              hardware_qualified=False, log='Inspect the training log; do not assume success.')
                (run / 'STATUS.json').write_text(json.dumps(status, indent=2))
                print(json.dumps(status), flush=True)
                return
        if progress.exists() and (run / 'latest.pt').exists():
            lines = progress.read_text().splitlines()
            last = json.loads(lines[-1]) if lines else {}
            iteration = last.get('iteration', 0)
            status = dict(state='training' if not summary.exists() else 'postprocessing',
                          progress=last, independent_policy_ranking=rankings,
                          updated_unix=time.time(), hardware_qualified=False)
            (run / 'STATUS.json').write_text(json.dumps(status, indent=2))
            if summary.exists():
                assess(run / 'latest.pt', final=True)
                break
            if iteration >= a.every and iteration // a.every > getattr(main, 'last_bucket', 0):
                main.last_bucket = iteration // a.every
                assess(run / 'latest.pt')
                video_out = run / 'videos' / f'training_iteration_{iteration:06d}'
                command('render_crossing_verified.py', ['--run', run, '--out', video_out,
                        '--grid', '--grid-envs', a.grid_envs, '--blocks', 2],
                        run / f'render_grid_{iteration:06d}.log')
            for candidate in sorted(run.glob('screen_candidate_before_update_*.pt')):
                digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
                if (digest, False) not in assessed:
                    assess(candidate)
        time.sleep(20)
    command('export_crossing_episodes.py', ['--run', run, '--failures', 100], run / 'export_final.log')
    command('render_crossing_verified.py', ['--run', run, '--failures', a.failure_videos], run / 'render_final.log')
    command('render_crossing_verified.py', ['--run', run, '--out', run / 'videos' / 'final_parallel',
            '--grid', '--grid-envs', a.grid_envs, '--blocks', 8], run / 'render_final_grid.log')
    command('test_crossing_verified.py', ['--run', run], run / 'data_integrity.log')
    status = dict(state='sim_validated' if (run / 'independently_validated_sim_policy.pt').exists()
                       else 'finished_not_yet_converged',
                  summary=json.loads((run / 'summary.json').read_text()),
                  independent_policy_ranking=rankings, hardware_qualified=False,
                  updated_unix=time.time(),
                  retention='All recorded transitions; all success exports; sampled failure MP4s. Other MP4s can be rendered from traces.')
    (run / 'STATUS.json').write_text(json.dumps(status, indent=2))
    print(json.dumps(status), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--every', type=int, default=100)
    p.add_argument('--eval-envs', type=int, default=64)
    p.add_argument('--grid-envs', type=int, default=512)
    p.add_argument('--failure-videos', type=int, default=100)
    p.add_argument('--reserve-gb', type=float, default=9.)
    main(p.parse_args())
