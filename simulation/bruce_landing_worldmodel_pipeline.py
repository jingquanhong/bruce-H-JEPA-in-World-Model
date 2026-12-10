"""Matched event-focused0.96s H/flat adaptation; no PPO or test fitting.

Old206 split membership is preserved. Only the18 calibration-train and6
calibration-validation box branches are added to their respective partitions.
Previously evaluated shape/test branches never enter world-model training.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()


def append_prepared(old,new,dest,new_id_offset):
    """Copy already prepared64px observations; no legacy RGB re-encoding."""
    with h5py.File(old) as a,h5py.File(new) as b,h5py.File(dest,'x') as out:
        if set(a)!=set(b):raise ValueError('Prepared schemas differ')
        for key in a:
            x=a[key][:];y=b[key][:]
            if key=='ep_offset':y=y+len(a['action'])
            if key=='source_episode':y=y+new_id_offset
            value=np.concatenate([x,y])
            out.create_dataset(key,data=value,compression='gzip' if key=='pixels' else None,
                compression_opts=2 if key=='pixels' else None)
        out.attrs['metadata']=json.dumps(dict(sources=[str(old),str(new)],
            observation='causal RGB64,proprio35,task action130',test_used_for_fit=False,
            original_episode_boundaries_preserved=True,terminal_padding=False))


def event_dataset(original,data_dir,split,cfg,log):
    ds=original(data_dir,split,cfg);before=ds.clip_indices
    span=int(ds.last_level['span']);chosen=[]
    for ep,length in enumerate(ds.lengths):
        last=int(length)-span
        if last<0:continue
        first=min(75,last);end=min(last,240)
        starts=set(range(first,end+1,5))
        # Keep the last uncensored window even for early failures, rather
        # than padding failure trajectories or silently training only success.
        starts.add(last)
        chosen.extend((ep,start) for start in sorted(starts))
    ds.clip_indices=chosen
    log.append(dict(split=split,original_windows=len(before),sampled_windows=len(chosen),span_frames=span,
        episode_count=len(ds.lengths),represented_episodes=len({e for e,s in chosen}),
        exact_clip_sha256=hashlib.sha256(np.asarray(chosen,dtype='i8').tobytes()).hexdigest(),
        rule='start1.5s through4.8s every100ms +last complete window per episode; never terminal-pad'))
    return ds


def prepare(out):
    import bruce_hjepa as b
    out.mkdir(parents=True,exist_ok=False)
    old=T/'models/multistrategy_hierarchy';old_audit=relocate_recorded_paths(json.loads((old/'data_audit.json').read_text()))
    card=relocate_recorded_paths(json.loads((T/'dataset/late_outcome_calibration_24.json').read_text()))
    groups={str(i):'landing_'+card['groups'][s['run']]['parent'] for i,s in enumerate(card['episode_sources'])}
    train=[i for i,s in enumerate(card['episode_sources']) if card['groups'][s['run']]['split']=='train']
    val=[i for i,s in enumerate(card['episode_sources']) if card['groups'][s['run']]['split']=='val']
    if len(train)!=18 or len(val)!=6:raise ValueError('Unexpected calibration split')
    added=out/'new_calibration_prepared'
    new_audit=b.prepare(T/'dataset/late_outcome_calibration_24.h5',added,train,val,(),action_space='task',
        profile='research_long',episode_groups=groups)
    data=out/'data';data.mkdir()
    merged_groups=dict(old_audit['episode_groups']);merged_groups.update({str(206+int(k)):v for k,v in groups.items()})
    splits={}
    for split in ('train','val'):
        target=data/f'bruce_{split}.h5'
        append_prepared(old/f'data/bruce_{split}.h5',added/f'data/bruce_{split}.h5',target,206)
        a=old_audit['splits'][split];c=new_audit['splits'][split]
        splits[split]=dict(episodes=a['episodes']+[206+i for i in c['episodes']],
            frames=a['frames']+c['frames'],successes=a['successes']+c['successes'],failures=a['failures']+c['failures'],
            trajectory_hashes=a['trajectory_hashes']+c['trajectory_hashes'],dataset=str(target),sha256=digest(target))
    if set(splits['train']['trajectory_hashes'])&set(splits['val']['trajectory_hashes']):raise ValueError('Train/val trajectory leakage')
    train_groups={merged_groups[str(i)] for i in splits['train']['episodes']}
    val_groups={merged_groups[str(i)] for i in splits['val']['episodes']}
    if train_groups&val_groups:raise ValueError('Train/val parent leakage')
    audit=dict(profile='research_long',action_space='task',episode_groups=merged_groups,splits=splits,test_set=None,
        sources=[str(old/'data_audit.json'),str(added/'data_audit.json')],
        sources_sha256=[digest(old/'data_audit.json'),digest(added/'data_audit.json')],
        source='Composite of prepared train/val splits; see sources, not a new raw physics dataset',
        source_sha256=digest(old/'data_audit.json')+':'+digest(added/'data_audit.json'),
        excluded_legacy_test_episode_ids=old_audit['splits']['test']['episodes'],
        previous_evaluation_banks_used_for_fit=False,original_calibration_train_val_roles_preserved=True)
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    paths=[Path(__file__),ROOT/'simulation/bruce_hjepa.py',ROOT/'simulation/bruce_geometry_decoder.py',
        ROOT/'h_jepa/hjepa_utils.py',ROOT/'stable_worldmodel/data/dataset.py']
    for name,level in [('multistrategy_hierarchy',3),('multistrategy_flat',1)]:
        paths.extend(T/f'models/{name}/l{level}_seed42'/n for n in ('last.pt','normalizer.pt','config.yaml'))
    snap=out/'source_snapshot'
    for path in paths:
        if path.suffix=='.py':
            dest=snap/path.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    protocol=dict(created_at=datetime.datetime.now().astimezone().isoformat(),epochs=3,batch_size=32,seed=42,
        models=['hierarchy','flat'],horizon_s=.96,same_initial_training_epoch=88,normalizers='Frozen parent train-only stats',
        event_sampling='All episodes: complete windows at1.5..4.8s start/every100ms +last complete window',
        train_episodes=156,val_episodes=58,matched_clip_spans=57,physical_new_runs=0,
        fitting_data='Old train/val partitions +18/6 new box calibration branches; no test reuse',
        maximum_fine_horizon_s={'hierarchy':.24,'flat':.96},coarse_horizons_s=[.48,.96],
        frozen_sha256={str(p):digest(p) for p in paths},PPO=False,hardware=False,
        objective='Improve action-conditional landing dynamics forecasts, not fit another whole-option success head',
        no_test_hyperparameter_selection=True,default_controller_changed=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for name in ('hierarchy','flat'):
        exp=out/name;exp.mkdir();(exp/'data').symlink_to(data.resolve(),target_is_directory=True)
        (exp/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return protocol


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=p.parse_args();out=a.out.resolve()
    if not out.is_relative_to((ROOT).parent):raise ValueError('Keep artifacts in workspace')
    import torch,bruce_hjepa as b
    if not torch.cuda.is_available():raise RuntimeError('GPU verification required before bounded training')
    if a.stage=='pipeline':
        protocol=prepare(out)
        for name in ('hierarchy','flat'):
            (out/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False),indent=2)+'\n')
            with (out/(name+'_train.log')).open('x') as log:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),'--out',str(out),'--stage',name],cwd=ROOT,
                    stdout=log,stderr=subprocess.STDOUT,check=True)
        protocol=relocate_recorded_paths(json.loads((out/'protocol.json').read_text()))
        if any(digest(path)!=sha for path,sha in protocol['frozen_sha256'].items()):raise ValueError('Frozen parent/code changed')
        h=relocate_recorded_paths(json.loads((out/'hierarchy/sampling_audit.json').read_text()));f=relocate_recorded_paths(json.loads((out/'flat/sampling_audit.json').read_text()))
        if [r['exact_clip_sha256'] for r in h]!=[r['exact_clip_sha256'] for r in f]:raise ValueError('Unmatched data windows')
        (out/'status.json').write_text(json.dumps(dict(stage='matched_training_complete',source_integrity=True,
            data_windows_identical=True,extra_epochs=3,whole_project_complete=False,hardware=False),indent=2)+'\n')
        return
    protocol=relocate_recorded_paths(json.loads((out/'protocol.json').read_text()));level=3 if a.stage=='hierarchy' else 1
    sampling=[];original=b.dataset
    b.dataset=lambda directory,split,cfg:event_dataset(original,directory,split,cfg,sampling)
    run=b.train(out/a.stage,epochs=3,levels=level,seed=42,batch_size=32,
        pretrained=T/f'models/multistrategy_{a.stage}/l{level}_seed42/last.pt')
    (out/a.stage/'sampling_audit.json').write_text(json.dumps(sampling,indent=2)+'\n')
    # Only coarse observed-state readouts, fit on training frames. Avoid the
    # unconstrained diagnostic geometry probe that extrapolated catastrophically.
    if level==3:
        subprocess.run([sys.executable,str(ROOT/'simulation/bruce_fit_hierarchy_state_decoders.py'),
            '--experiment',str(out/a.stage),'--checkpoint',str(run/'last.pt')],cwd=ROOT,check=True)


if __name__=='__main__':main()
