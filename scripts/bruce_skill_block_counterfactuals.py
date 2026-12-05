"""Post-hoc two-branch diagnosis of failed narrow wedge selections."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    root=T/'skill_block_shape_counterfactual_v1';root.mkdir(exist_ok=False);cases=[]
    for seed in (42001,42002):
        parent=f'opposed_wedges_narrow_s{seed}';baseline=T/'skill_block_shape_exploration_v1'/f'{parent}_hierarchy'
        values=json.loads(baseline.with_name(baseline.name+'_arguments.json').read_text());run=root/parent
        values.update(out=str(run),typed_force_strategy='bypass')
        args=root/(parent+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
        cases.append(dict(id=parent,family='opposed_wedges',height=.04,seed=seed,method='forced_bypass',strategy='bypass',
            baseline=str(baseline),run=str(run),arguments=str(args)))
    paths=[Path(__file__),ROOT/'scripts/data/bruce/run_late_strategy_sim.py',ROOT/'scripts/data/bruce/shared_transfer_strategy.py']+list(root.glob('*_arguments.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (root/'protocol.json').write_text(json.dumps(dict(cases=cases,frozen_sha256=hashes,
        role='Post-hoc same-condition alternative-option diagnosis after failed exploratory choices;not untouched test',
        outcome_fitting=False,low_level_changed=False,world_model_used=False,hardware=False,PPO=False,whole_project_complete=False),indent=2)+'\n')
    def one(c):
        with (root/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_late_strategy_sim.py'),
                '--arguments',c['arguments'],'--out',c['run'],'--method','forced_bypass'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        result=Path(c['run'])/'result.json';r=json.loads(result.read_text()) if result.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode);print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,v in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=v]
    (root/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Counterfactual software/integrity failure')


if __name__=='__main__':main()
