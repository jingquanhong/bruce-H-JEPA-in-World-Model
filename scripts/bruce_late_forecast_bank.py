"""Bounded, predeclared eight-parent late counterfactual evaluation (no fit)."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / 'output/bruce_hjepa_thesis_20261204'
PYTHON = '/home/user/miniconda3/envs/nudt/bin/python'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out):
    sys.path.insert(0, str(ROOT / 'scripts/data/bruce'))
    from obstacle_shapes import shape_spec
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for family in ('round', 'triangular'):
        for height in (.04, .06):
            for seed in (26001, 26002):
                parent = f'{family}_h{round(height*100):02d}_s{seed}'
                spec = shape_spec(family, height, .05, width=.1)
                for part in spec['parts']:
                    if part['kind'] == 'box':
                        part['position'][1] -= .135
                    else:
                        for vertex in part['vertices']:
                            vertex[1] -= .135
                scene = out / f'{parent}_scene.json'
                scene.write_text(json.dumps(spec, indent=2) + '\n')
                for strategy in ('cross', 'bypass'):
                    name = parent + '_' + strategy
                    values = json.loads((T / 'late_v4_validation/skew_s25003_arguments.json').read_text())
                    e = spec['envelope']
                    values.update(out=str(out / name), seed=seed, height=e['height'], depth=e['far']-e['near'],
                        near=e['near'], obstacle_width=e['width'], obstacle_spec=str(scene),
                        typed_force_strategy=strategy, motion_aware_imu=True, typed_outcome_probe=None)
                    args_path = out / f'{name}_arguments.json'
                    args_path.write_text(json.dumps(values, indent=2) + '\n')
                    cases.append(dict(id=name, parent=parent, family=family, height=height, seed=seed,
                                      strategy=strategy, arguments=str(args_path), run=str(out / name)))
    paths = list((ROOT / 'scripts/data/bruce').glob('*.py')) + [Path(__file__), ROOT/'scripts/bruce_geometry_decoder.py', ROOT/'scripts/bruce_hjepa.py']
    checkpoints = [T/'models'/folder/f'l{level}_seed42/last.pt' for folder,level in
        [('multistrategy_hierarchy',3),('multistrategy_flat',1),('mujoco_hierarchy_long',3),('mujoco_flat_long',1)]]
    for checkpoint in checkpoints:
        paths.extend(checkpoint.parent / n for n in ('last.pt', 'probes.pt', 'config.yaml', 'normalizer.pt'))
        decoder = checkpoint.parent/'hierarchy_state_decoders.pt'
        if decoder.exists(): paths.append(decoder)
    paths.extend(out.glob('*_arguments.json'));paths.extend(out.glob('*_scene.json'))
    frozen = {str(path): digest(path) for path in paths}
    snap = out/'source_snapshot';snap.mkdir()
    for path in paths:
        if path.suffix == '.py':
            target=snap/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes())
    protocol = dict(cases=cases, frozen_sha256=frozen, fit=False, PPO=False, hardware=False,
        independent_noise_seed_clusters=2, parent_conditions=8,
        role='New seeds, previously studied shape families; not entirely unseen-family generalization',
        profile='unchanged v4 low-level; forced late cross and bypass with identical common transfer',
        comparisons='short H88 vs flat88 matched; long H/flat matched lineage, not matched to short models',
        horizons_s=[.24,.96], prediction_timing='Before physical branch commitment; no future actions or states as inputs',
        outcome='Full-body clearance + both soles passed +3s hold; bypass also independent horizontal-route audit',
        scoring='Forecast accuracy and action sensitivity only; no fitted success scorer or post-hoc planner success claim',
        early_termination='No padding; incomplete forecast targets censored and lengths reported',
        complete_project=False)
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    return protocol


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    out=a.out.resolve()
    if not out.is_relative_to(ROOT):raise ValueError('Output must stay in workspace')
    protocol=json.loads((out/'protocol.json').read_text()) if a.resume else prepare(out)
    changed=[path for path,sha in protocol['frozen_sha256'].items() if digest(Path(path)) != sha]
    if changed:raise ValueError('Frozen inputs changed: '+str(changed))
    def one(case):
        run=Path(case['run'])
        if (run/'result.json').exists():
            result=json.loads((run/'result.json').read_text());code=None
        else:
            if run.exists():raise FileExistsError('Preserve incomplete run; do not overwrite: '+str(run))
            command=[PYTHON,str(ROOT/'scripts/data/bruce/run_late_forecast_probe_sim.py'),
                     '--arguments',case['arguments'],'--out',str(run),'--method','forced_'+case['strategy']]
            with (out/(case['id']+'.log')).open('x') as log:
                process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
            code=process.returncode
            result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else dict(success=False,outcome='software_error')
        row=dict(case,success=result['success'],outcome=result['outcome'],returncode=code)
        (out/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(one,protocol['cases']))
    changed=[path for path,sha in protocol['frozen_sha256'].items() if digest(Path(path)) != sha]
    (out/'summary.json').write_text(json.dumps(dict(results=results,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed:raise RuntimeError('Inputs changed during execution')


if __name__=='__main__':main()
