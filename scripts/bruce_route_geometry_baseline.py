"""Fresh-noise autonomous route-admissibility baseline, no learned selector.

The baseline chooses a lateral route if the depth-derived geometry admits
one, otherwise crossing. It does not inspect shape IDs or future outcomes.
"""
import concurrent.futures,hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    out=T/'route_geometry_fresh_v1';out.mkdir(exist_ok=False);cases=[]
    parent=json.loads((T/'skill_block_shape_exploration_v1/protocol.json').read_text())
    for family in ('low_arch','opposed_wedges'):
        source=next(c for c in parent['cases'] if c['family']==family and c['layout']=='narrow' and c['method']=='height_rule')
        for seed in (43001,43002,43003,43004):
            name=f'{family}_narrow_s{seed}_route_rule';run=out/name
            values=json.loads(Path(source['arguments']).read_text());values.pop('typed_force_strategy',None)
            values.update(out=str(run),seed=seed)
            args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
            cases.append(dict(id=name,parent=f'{family}_narrow_s{seed}',family=family,layout='narrow',height=.04,
                seed=seed,method='route_geometry_rule',run=str(run),arguments=str(args)))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*_arguments.json'))
    paths.extend({Path(json.loads(Path(c['arguments']).read_text())['obstacle_spec']) for c in cases})
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(cases=cases,frozen_sha256=hashes,
        role='Fresh4noise-seed evaluation of stronger geometry baseline on already-inspected2shapes',
        design='Selected after prior exploratory results; shape families not untouched; these4seeds not previously evaluated',
        selection='Observed depth route admissibility only; prefer admissible bypass,otherwisecross',
        selection_uses_future_physics=False,model_used=False,outcomes_used_for_selection=False,
        original_low_level_and_guards_unchanged=True,model_precision_gates_unchanged=True,
        high_level_decisions_per_trial=1,high_level_mpc=False,independent_noise_clusters=4,
        narrow_scope='10cm wide,4cm high,5cm physicaldepth,offcenter13.5cm',
        bypass_requires_1ms_whole_sole_route_audit=True,hardware=False,PPO=False,default_promoted=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def one(c):
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_late_strategy_sim.py'),
                '--arguments',c['arguments'],'--out',c['run'],'--method','rule'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        path=Path(c['run'])/'result.json';r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Fresh baseline integrity/software failure')


if __name__=='__main__':main()
