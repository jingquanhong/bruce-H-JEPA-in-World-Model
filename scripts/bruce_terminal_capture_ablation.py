"""Posthoc terminal-only feasible-CoP capture comparison, no gain sweep."""
import concurrent.futures,hashlib,json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    out=T/'terminal_capture_ablation_v1';out.mkdir(exist_ok=False);cases=[]
    for family in ('low_arch','opposed_wedges'):
        for seed in (43001,43002):
            name=f'{family}_narrow_s{seed}_dcm';baseline=T/'route_geometry_fresh_v1'/f'{family}_narrow_s{seed}_route_rule'
            values=json.loads(baseline.with_name(baseline.name+'_arguments.json').read_text())
            run=out/name;values.update(out=str(run),terminal_controller='dcm')
            args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
            cases.append(dict(id=name,parent=f'{family}_narrow_s{seed}',family=family,height=.04,seed=seed,
                method='measured_feasible_CoP_terminal',baseline=str(baseline),run=str(run),arguments=str(args)))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*_arguments.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(cases=cases,frozen_sha256=hashes,role='Posthoc terminal-only control ablation,not independent generalization test',
        sole_change='ExistingDCMStandingReference instead of existing exponential terminal reference',
        motivation='Failed43002initialcapturefollowedbyrequestedCoPbehindheel;observed-state support projection test',
        new_gains_tuned=False,original_motor_contact_tilt_guards=True,selection_rule_unchanged=True,
        model_used=False,hardware=False,PPO=False,whole_project_complete=False)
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
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Terminal comparison software/integrity failure')


if __name__=='__main__':main()
