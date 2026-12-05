"""Bounded offline data export and matched H/flat adaptation after collection."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from export_native_crossing_hjepa import export

MODEL_PYTHON='/home/user/miniconda3/envs/hjepa/bin/python'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=3);p.add_argument('--resume',action='store_true');a=p.parse_args();root=a.root.resolve()
    status=root/'multistrategy_pipeline_status.json'
    def record(stage,**kw):status.write_text(json.dumps(dict(stage=stage,overall_project_complete=False,hardware_access=False,**kw),indent=2)+'\n')
    record('waiting_for_predeclared38_episodes')
    deadline=time.monotonic()+7200
    source=root/'multistrategy_experts_v1/summary.json'
    while not source.exists():
        if time.monotonic()>deadline:raise TimeoutError('Expert collection did not finish')
        time.sleep(10)
    summary=json.loads(source.read_text());results=summary['results']
    if any(r['outcome'] in ('software_error','interrupted') for r in results):raise RuntimeError('Software failures require investigation before fitting')
    old_audit=json.loads((root/'models/expanded_hierarchy/data_audit.json').read_text())
    old_card=json.loads((root/'dataset/native_mujoco_expert_168.json').read_text())
    old_runs=[Path(x['run']) for x in old_card['episode_sources']]
    runs=old_runs+[Path(r['run']) for r in results]
    raw=root/'dataset/native_multistrategy_206.h5'
    record('exporting206_episodes_including_evaluation_only_test_partition')
    if not a.resume or not raw.exists():export(runs,raw,allowed_strategies=('cross','bypass'))
    else:
        import hashlib
        card=json.loads(raw.with_suffix('.json').read_text())
        with raw.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else None
        if sha is None:
            h=hashlib.sha256()
            with raw.open('rb') as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            sha=h.hexdigest()
        if card['sha256']!=sha or [x['run'] for x in card['episode_sources']]!=[str(p.resolve()) for p in runs]:raise ValueError('Resume source mismatch')
    groups=dict(old_audit['episode_groups']);splits={k:list(v['episodes']) for k,v in old_audit['splits'].items()}
    splits.setdefault('test',[])
    for i,r in enumerate(results,start=len(old_runs)):
        groups[str(i)]='typed_'+r['group'];splits[r['split']].append(i)
    group_file=root/'multistrategy_groups.json';group_file.write_text(json.dumps(groups,indent=2)+'\n')
    def run(arguments,log):
        with log.open('a' if a.resume else 'x') as stream:
            subprocess.run([MODEL_PYTHON,*arguments],cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),stdout=stream,stderr=subprocess.STDOUT,check=True)
    for name,previous,level in [('multistrategy_hierarchy','expanded_hierarchy',3),('multistrategy_flat','expanded_flat',1)]:
        experiment=root/'models'/name;record('preparing_'+name)
        if not (a.resume and (experiment/'data_audit.json').exists()):
            run(['scripts/bruce_hjepa.py','prepare','--source',str(raw),'--out',str(experiment),'--action-space','task','--profile','structured',
                '--episode-groups',str(group_file),'--train-episodes',*map(str,splits['train']),'--val-episodes',*map(str,splits['val']),
                '--test-episodes',*map(str,splits['test'])],root/(name+'_prepare.log'))
        else:
            audit=json.loads((experiment/'data_audit.json').read_text())
            if audit['source_sha256']!=sha or audit['episode_groups']!=groups:raise ValueError('Resume split mismatch')
        record('training_'+name,extra_epochs=a.epochs)
        resume_model=a.resume and (experiment/f'l{level}_seed42/last.pt').exists()
        origin=['--resume'] if resume_model else ['--pretrained',str(root/'models'/previous/f'l{level}_seed42/last.pt')]
        run(['scripts/bruce_hjepa.py','train','--out',str(experiment),'--levels',str(level),'--seed','42','--epochs',str(a.epochs),*origin],root/(name+'_train.log'))
        record('validation_only_'+name)
        run(['scripts/bruce_hjepa.py','evaluate','--out',str(experiment),'--checkpoint',str(experiment/f'l{level}_seed42/last.pt'),
            '--skip-test'],root/(name+'_validation.log'))
    record('data_and_matched_adaptation_complete',raw_source=str(raw),remaining='Typed outcome readouts and independent joint physical evaluation')


if __name__=='__main__':main()
