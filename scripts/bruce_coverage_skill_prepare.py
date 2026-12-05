"""Prepare60box calibration branches:45train15val, with seed/parent isolation."""
import hashlib,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from export_native_crossing_hjepa import export
from bruce_macro_worldmodels import observed_config
from skill_macro_actions import encode,NAMES


def prepare(out):
    rows=json.loads((T/'late_outcome_frozen_v1/calibration/summary.json').read_text())['results']
    new=json.loads((T/'current_controller_coverage_v1/summary.json').read_text())
    protocol=json.loads((T/'current_controller_coverage_v1/protocol.json').read_text())
    if not new['source_integrity'] or any(b.digest(Path(p))!=h for p,h in protocol['frozen_sha256'].items()):raise ValueError('Collection inputs changed')
    rows=rows+new['results']
    if len(rows)!=60:raise ValueError('Expected60boxbranches')
    source=T/'dataset/current_controller_box_60.h5'
    if not source.exists():export([Path(r['run']) for r in rows],source,allowed_strategies=('cross','bypass'))
    card=json.loads(source.with_suffix('.json').read_text());card.update(partition='fitting_and_validation_only_by_frozen_noise_seed',
        study_role='Current-controller box-only model coverage;not heldout method performance',frozen_collection_protocol=str(T/'current_controller_coverage_v1/protocol.json'))
    source.with_suffix('.json').write_text(json.dumps(card,indent=2)+'\n')
    train=[i for i,r in enumerate(rows) if r['split']=='train'];val=[i for i,r in enumerate(rows) if r['split']=='val']
    groups={str(i):r['parent'] for i,r in enumerate(rows)}
    train_seeds={rows[i]['seed'] for i in train};val_seeds={rows[i]['seed'] for i in val}
    if len(train)!=45 or len(val)!=15 or train_seeds&val_seeds:raise ValueError('Wrong/noisy split')
    audit=b.prepare(source,out,train_ids=tuple(train),val_ids=tuple(val),action_space='task',profile='research_long',episode_groups=groups)
    sources=[]
    with h5py.File(source) as raw:
        for split in ('train','val'):
            path=out/f'data/bruce_{split}.h5'
            with h5py.File(path,'r+') as f:
                macros=[]
                for ep,source_id in enumerate(f['source_episode'][:]):
                    record=rows[int(source_id)];config,clock=observed_config(record)
                    length=int(f['ep_len'][ep]);macros.append(encode(config,record['strategy'],np.arange(length)*.02,clock))
                    sources.append(dict(split=split,episode=ep,source_episode=int(source_id),run=record['run'],strategy=record['strategy'],
                        decision_clock=clock,config=config,partition_origin='fresh9validation' if record['seed']==44004 else 'previous6validation' if split=='val' else 'train',
                        parameters_from='Observed depth and known controller settings only'))
                del f['action'];f['action']=np.concatenate(macros)
                meta=json.loads(f.attrs['metadata']);meta.update(action_space='skill_macro',action_dim=15,action_schema=NAMES,physics_truth_as_input=False)
                f.attrs['metadata']=json.dumps(meta)
            audit['splits'][split]['sha256']=b.digest(path)
    audit.update(action_space='skill_macro',action_names=NAMES,train_noise_seeds=sorted(train_seeds),val_noise_seeds=sorted(val_seeds),
        source_episodes_train45_val15=True,novel_shape_evaluation_used_for_fit=False)
    (out/'data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (out/'macro_sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    return source
