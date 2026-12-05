"""Two predeclared analytic expert-option checks on reused development scenes."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'


def main():
    out = T / 'crossing_clearance_development_v1'
    out.mkdir(exist_ok=False)
    cases = []
    for height in (4, 6):
        parent = f'box_h{height:02d}_s27004'
        baseline = T / 'late_outcome_frozen_v1/calibration' / (parent + '_cross')
        values = json.loads(baseline.with_name(baseline.name + '_arguments.json').read_text())
        run = out / parent
        values.update(out=str(run), crossing_option_clearance=.02)
        path = out / (parent + '_arguments.json')
        path.write_text(json.dumps(values, indent=2) + '\n')
        cases.append(dict(id=parent, family='box', height=height / 100, seed=27004,
                          method='forced_cross_clearance_02', run=str(run),
                          arguments=str(path), baseline=str(baseline)))
    paths = list((ROOT / 'scripts/data/bruce').glob('*.py')) + [Path(__file__)]
    paths += list(out.glob('*_arguments.json'))
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out / 'protocol.json').write_text(json.dumps(dict(
        role='Post-hoc expert-bank development, reused validation seed and box scenes; not untouched test',
        cases=cases, frozen_sha256=hashes, crossing_clearance_m=.02,
        baseline_crossing_clearance_m=.06, bypass_clearance_m=.06,
        shared_prefix_changed=False, actual_guards_changed=False,
        model_weights_used=False, world_model_gate_promoted=False,
        explanation='Tall swing may unnecessarily reduce feasible expert options; only crossing apex changes after common transfer',
        safety_qualification=False, whole_project_complete=False, hardware=False, PPO=False
    ), indent=2) + '\n')
    def one(case):
        with (out / (case['id'] + '.log')).open('x') as log:
            proc = subprocess.run([
                '/home/user/miniconda3/envs/nudt/bin/python',
                str(ROOT / 'scripts/data/bruce/run_crossing_clearance_sim.py'),
                '--arguments', case['arguments'], '--out', case['run'], '--method', 'forced_cross'
            ], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'))
        path = Path(case['run']) / 'result.json'
        result = json.loads(path.read_text()) if path.exists() else dict(success=False, outcome='software_error')
        row = dict(case, success=result['success'], outcome=result['outcome'], returncode=proc.returncode)
        (out / (case['id'] + '_status.json')).write_text(json.dumps(row, indent=2) + '\n')
        print(json.dumps(row), flush=True)
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(one, cases))
    changed = [p for p, sha in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != sha]
    (out / 'summary.json').write_text(json.dumps(dict(results=rows, source_integrity=not changed, changed=changed), indent=2) + '\n')
    if changed or any(r['outcome'] in ('software_error', 'interrupted') for r in rows):
        raise RuntimeError('Development integrity/software failure')


if __name__ == '__main__':
    main()
