"""Recompute both controls in one fixed environment; old rendering may differ."""
import concurrent.futures,hashlib,json,os,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    out=T/'support_relative_paired_development_v1';out.mkdir(exist_ok=False);cases=[]
    for family in ['low_arch','opposed_wedges']:
        for seed in [43001,43002]:
            source=T/'route_geometry_fresh_v1'/f'{family}_narrow_s{seed}_route_rule_arguments.json'
            for method in ['baseline','support_relative']:
                name=f'{family}_narrow_s{seed}_{method}';run=out/name
                values=json.loads(source.read_text());values.update(out=str(run))
                args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
                cases.append(dict(id=name,condition=f'{family}_s{seed}',family=family,seed=seed,method=method,
                    run=str(run),arguments=str(args),baseline=None))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*arguments.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(created_at=datetime.now().astimezone().isoformat(),cases=cases,frozen_sha256=hashes,
        role='paired rerun development on already-inspected shapes/seeds; old archived depth estimates not identical in first followup',
        stage='paired_development',original_failed_prefix_study=str(T/'support_relative_development_v1'),
        environment=dict(PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''),
        change='Only support-relative second-swing forward COM feedback position reference',
        acceptance='at least one paired win,no paired losses,and identical causal pre-intervention prefixes',
        original_motor_contact_tilt_guards=True,learned_model_used=False,model_training=False,
        PPO=False,hardware=False,default_promoted=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def one(c):
        worker='run_support_relative_preview_sim.py' if c['method']=='support_relative' else 'run_late_strategy_sim.py'
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce'/worker),
                '--arguments',c['arguments'],'--out',c['run'],'--method','rule'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,**protocol['environment']))
        path=Path(c['run'])/'result.json';r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['returncode'] for r in rows):raise RuntimeError('Software/integrity error')


if __name__=='__main__':main()
