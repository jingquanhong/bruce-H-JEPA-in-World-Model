"""Bounded support-relative feedback study, with an untouched-seed comparison."""
import argparse,concurrent.futures,hashlib,json,os,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'
PYTHON='/home/user/miniconda3/envs/nudt/bin/python'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['development','confirmation'],required=True)
    stage=parser.parse_args().stage
    out=T/f'support_relative_{stage}_v1';out.mkdir(exist_ok=False)
    seeds=[43001,43002] if stage=='development' else [45001,45002,45003,45004]
    methods=['support_relative'] if stage=='development' else ['baseline','support_relative']
    cases=[]
    for family in ['low_arch','opposed_wedges']:
        for seed in seeds:
            parent=T/'route_geometry_fresh_v1'/f'{family}_narrow_s{seed if stage=="development" else 43001}_route_rule'
            for method in methods:
                name=f'{family}_narrow_s{seed}_{method}';run=out/name
                values=json.loads(parent.with_name(parent.name+'_arguments.json').read_text())
                values.update(out=str(run),seed=seed)
                args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
                cases.append(dict(id=name,condition=f'{family}_s{seed}',family=family,seed=seed,method=method,
                    run=str(run),arguments=str(args),baseline=str(parent) if stage=='development' else None))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*arguments.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(created_at=datetime.now().astimezone().isoformat(),cases=cases,frozen_sha256=hashes,
        stage=stage,role='posthoc already-inspected conditions for controller development' if stage=='development' else 'new-noise paired confirmation on two already-inspected shape families',
        change='second single-support forward COM position feedback reference follows observed support displacement; velocity/acceleration, feet, terminal controller, estimator and physical guards unchanged',
        method_has_learned_model=False,model_training=False,hardware=False,PPO=False,
        independent_noise_clusters=len(seeds),new_shape_families=False,
        development_acceptance='at least one paired win and no paired losses across four cases before confirmation',
        confirmation_seeds_predeclared_in_script=[45001,45002,45003,45004],
        original_success_rule='whole soles/body past obstacle; no collision; no root actuation; stable three seconds',
        default_promoted=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    (out/'status.json').write_text(json.dumps(dict(stage='running',cases=len(cases)))+'\n')

    def one(c):
        worker='run_support_relative_preview_sim.py' if c['method']=='support_relative' else 'run_late_strategy_sim.py'
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run([PYTHON,str(ROOT/'scripts/data/bruce'/worker),'--arguments',c['arguments'],
                '--out',c['run'],'--method','rule'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
        path=Path(c['run'])/'result.json'
        r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n')
        print(json.dumps(row),flush=True)
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    software_errors=[r for r in rows if r['returncode'] or r['outcome'] in ['software_error','interrupted']]
    summary=dict(results=rows,source_integrity=not changed,changed=changed,software_errors=software_errors,
        completed_at=datetime.now().astimezone().isoformat(),whole_project_complete=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (out/'status.json').write_text(json.dumps(dict(stage='complete' if not software_errors and not changed else 'error'))+'\n')
    if software_errors or changed:raise RuntimeError('Software or integrity failure; not a physical result')


if __name__=='__main__':main()
