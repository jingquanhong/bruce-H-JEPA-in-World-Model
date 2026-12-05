"""One declared vertical-handoff change after support-relative development."""
import concurrent.futures,hashlib,json,os,subprocess
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    out=T/'support_relative_height_handoff_v1';out.mkdir(exist_ok=False);cases=[]
    sources=[('support_relative_paired_development_v1','low_arch',43001),
             ('support_relative_paired_development_v1','low_arch',43002),
             ('support_relative_paired_development_v1','opposed_wedges',43002),
             ('support_relative_confirmation_v1','opposed_wedges',45001)]
    for suite,family,seed in sources:
        baseline=T/suite/f'{family}_narrow_s{seed}_support_relative'
        values=json.loads(baseline.with_name(baseline.name+'_arguments.json').read_text())
        name=f'{family}_narrow_s{seed}_planned_height';run=out/name
        values.update(out=str(run),terminal_vertical_mode='planned_hold')
        args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
        cases.append(dict(id=name,family=family,seed=seed,method='support_relative_plus_planned_height',
            run=str(run),arguments=str(args),baseline=str(baseline)))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*arguments.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(created_at=datetime.now().astimezone().isoformat(),cases=cases,frozen_sha256=hashes,
        role='posthoc one-factor vertical handoff diagnosis: two observed failures and two success regressions; not new generalization',
        sole_additional_change='existing exponential terminal planned_hold instead of measured_stop; fixed planned height and zero desired vertical velocity',
        rationale='Measured upward landing velocity was carried into vertical capture; observed COM rose about1cm while one sole lost contact',
        preterminal_prefix_until_s=4.,original_controller_gains=True,original_physical_guards=True,
        PPO=False,hardware=False,model_training=False,learned_model_used=False,default_promoted=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def one(c):
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_support_relative_preview_sim.py'),
                '--arguments',c['arguments'],'--out',c['run'],'--method','rule'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,PYTHONHASHSEED='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''))
        path=Path(c['run'])/'result.json';r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['returncode'] for r in rows):raise RuntimeError('Software/integrity error')


if __name__=='__main__':main()
