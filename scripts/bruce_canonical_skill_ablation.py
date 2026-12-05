"""Eight post-hoc narrow-condition controls; original24results untouched."""
import concurrent.futures
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    out=T/'canonical_skill_shape_ablation_v1';out.mkdir(exist_ok=False);cases=[]
    old=json.loads((T/'skill_block_shape_exploration_v1/protocol.json').read_text())
    for source in old['cases']:
        if source['layout']!='narrow' or source['method']=='height_rule':continue
        c=dict(source);c['baseline']=source['run'];c['run']=str(out/source['id'])
        values=json.loads(Path(source['arguments']).read_text());exp=T/'canonical_skill_worldmodels_v1'/source['method']
        level=3 if source['method']=='hierarchy' else 1
        values.update(out=c['run'],skill_block_root=str(T/'canonical_skill_worldmodels_v1'),
            hjepa_experiment=str(exp),hjepa_checkpoint=str(exp/f'l{level}_seed42/last.pt'))
        path=out/(source['id']+'_arguments.json');path.write_text(json.dumps(values,indent=2)+'\n');c['arguments']=str(path);cases.append(c)
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__),ROOT/'scripts/bruce_hjepa.py']+list(out.glob('*_arguments.json'))
    paths.extend(T/f'canonical_skill_worldmodels_v1/{name}/block_predictors.pt' for name in ('hierarchy','flat'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/'protocol.json').write_text(json.dumps(dict(cases=cases,frozen_sha256=hashes,
        role='Post-hoc same-condition controller-action canonicalization ablation;not new untouched test',
        original24results_preserved=True,world_model_precision_not_qualified=True,
        precision_gate_exception_for_simulation_diagnostic=True,low_level_changed=False,
        actual_scene_or_depth_map_changed=False,canonicalization_affects_model_inputs_only=True,
        hardware=False,PPO=False,whole_project_complete=False,default_promoted=False),indent=2)+'\n')
    def one(c):
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_canonical_skill_strategy_sim.py'),
                '--arguments',c['arguments'],'--out',c['run'],'--method','hjepa'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        path=Path(c['run'])/'result.json';r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,value in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=value]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Canonical ablation software/integrity failure')


if __name__=='__main__':main()
