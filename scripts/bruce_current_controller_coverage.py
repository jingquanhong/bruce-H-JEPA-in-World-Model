"""Predeclared box-only fitting/validation coverage for the current controller.

Add centered wide crossing and matched off-center narrow cross/bypass pairs.
Novel-shape evaluation data is never used for this fit or split.
"""
import concurrent.futures,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from obstacle_shapes import shape_spec


def main():
    out=T/'current_controller_coverage_v1';out.mkdir(exist_ok=False);cases=[]
    base=json.loads((T/'skill_block_shape_exploration_v1/low_arch_wide_s42001_hierarchy_arguments.json').read_text())
    for height in (.04,.05,.06):
        for layout,width,y in [('wide',.5,0.),('narrow',.1,-.135)]:
            spec=shape_spec('box',height,.05,width=width)
            for part in spec['parts']:
                if part['kind']=='box':part['position'][1]+=y
                else:
                    for v in part['vertices']:v[1]+=y
            scene=out/f'box_h{round(height*100):02d}_{layout}_scene.json';scene.write_text(json.dumps(spec,indent=2)+'\n')
            for seed in (44001,44002,44003,44004):
                parent=f'box_h{round(height*100):02d}_{layout}_s{seed}'
                for strategy in (('cross',) if layout=='wide' else ('cross','bypass')):
                    name=parent+'_'+strategy;run=out/name;values=dict(base)
                    values.update(out=str(run),height=height,seed=seed,obstacle_spec=str(scene),obstacle_width=width,
                        typed_force_strategy=strategy,typed_outcome_probe=None)
                    args=out/(name+'_arguments.json');args.write_text(json.dumps(values,indent=2)+'\n')
                    cases.append(dict(id=name,parent=parent,family='box',layout=layout,height=height,seed=seed,strategy=strategy,
                        method='current_controller_expert_'+strategy,split='val' if seed==44004 else 'train',run=str(run),arguments=str(args)))
    paths=list((ROOT/'scripts/data/bruce').glob('*.py'))+[Path(__file__)]+list(out.glob('*_arguments.json'))+list(out.glob('*_scene.json'))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    protocol=dict(cases=cases,frozen_sha256=hashes,role='Box-only current-controller fitting/validation expansion,not heldout performance claim',
        trials=36,train27_val9=True,all_same_parent_branches_same_split=True,noise_seed_split='44001..3train,44004val',
        novelty_test_families_excluded=True,legacy_evaluation_data_excluded=True,success_and_failure_both_retained=True,
        original_controller_and_guards_unchanged=True,world_model_controls=False,hardware=False,PPO=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    def one(c):
        with (out/(c['id']+'.log')).open('x') as log:
            p=subprocess.run(['/home/user/miniconda3/envs/nudt/bin/python',str(ROOT/'scripts/data/bruce/run_late_strategy_sim.py'),
                '--arguments',c['arguments'],'--out',c['run'],'--method','forced_'+c['strategy']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''))
        result=Path(c['run'])/'result.json';r=json.loads(result.read_text()) if result.exists() else dict(success=False,outcome='software_error')
        row=dict(c,success=r['success'],outcome=r['outcome'],returncode=p.returncode)
        (out/(c['id']+'_status.json')).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True);return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,cases))
    changed=[p for p,h in hashes.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h]
    (out/'summary.json').write_text(json.dumps(dict(results=rows,source_integrity=not changed,changed=changed),indent=2)+'\n')
    if changed or any(r['outcome'] in ('software_error','interrupted') for r in rows):raise RuntimeError('Coverage software/integrity failure')


if __name__=='__main__':main()
