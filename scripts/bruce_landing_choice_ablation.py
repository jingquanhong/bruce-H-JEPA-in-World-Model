"""Eight same-condition post-hoc zero-bias controls; no new untouched-test claim."""
import argparse,concurrent.futures,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();out.mkdir(exist_ok=False)
    base=json.loads((T/'landing_mpc_frozen_v1/protocol.json').read_text());cases=[]
    for old in base['cases']:
        if old['method']!='hierarchy_long':continue
        case=dict(old,id=old['parent']+'_choice_only',method='hierarchy_choice_only',run=str(out/old['parent']))
        values=json.loads(Path(old['arguments']).read_text());values['out']=case['run']
        path=out/(case['id']+'_arguments.json');path.write_text(json.dumps(values,indent=2)+'\n');case['arguments']=str(path);cases.append(case)
    paths=[Path(__file__),ROOT/'scripts/data/bruce/run_landing_choice_only_sim.py',ROOT/'scripts/data/bruce/run_landing_mpc_sim.py',ROOT/'scripts/data/bruce/landing_forecast_risk.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/'protocol.json').write_text(json.dumps(dict(cases=cases,frozen_sha256=hashes,
        role='Post-hoc same-condition mechanism ablation after inspecting initial frozen-test failures',
        bias_bank=[[0.,0.]],selection_only=True,model_weights_changed=False,low_level_changed=False,
        original_test_results_preserved=True,untouched_test_claim=False,hardware=False,PPO=False),indent=2)+'\n')
    def one(case):
        with (out/(case['id']+'.log')).open('x') as log:
            proc=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_landing_choice_only_sim.py'),
                '--arguments',case['arguments'],'--out',case['run'],'--method','hjepa'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
        path=Path(case['run'])/'result.json';r=json.loads(path.read_text()) if path.exists() else dict(success=False,outcome='software_error')
        row=dict(case,success=r['success'],outcome=r['outcome'],returncode=proc.returncode)
        (out/(case['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[path for path,sha in hashes.items() if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Ablation integrity/software failure')


if __name__=='__main__':main()
