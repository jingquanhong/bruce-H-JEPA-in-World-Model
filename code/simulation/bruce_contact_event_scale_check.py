"""Train-only feature-scale check; no controller edits or favorable-case selection."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from bruce_contact_event_model import fit
from bruce_contact_event_verification import write


def rescale(rows, shuffle=False):
    data=copy.deepcopy(rows)
    if shuffle:
        for split in ('train','val'):
            ids=[i for i,r in enumerate(data) if r['split']==split]
            order=np.random.default_rng(13579 if split=='train' else 24680).permutation(ids)
            originals=np.stack([data[i]['x'][:,120:312].copy() for i in order])
            for i,z in zip(ids,originals):data[i]['x'][:,120:312]=z
    scale=np.ones((4,336),dtype='f8')
    diagnostics=[]
    for j in range(4):
        train=np.stack([r['x'][j] for r in data if r['split']=='train' and r['mask'][j]])
        std=train[:,120:312].astype('f8').std(0)
        scale[j,120:312]=.05/np.maximum(std,1e-6)
        diagnostics.append(dict(event=j+1,latent_std_mean=float(std.mean()),latent_std_max=float(std.max()),
            original_clipped_scale_floor=.05,relative_feature_scale_min=float(scale[j,120:312].min()),
            relative_feature_scale_max=float(scale[j,120:312].max())))
    for row in data:row['x']=row['x'].astype('f8')*scale
    return data,scale,diagnostics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    original=relocate_recorded_paths(json.loads((a.study/'event_models/protocol.json').read_text()))
    results={};diagnostics={}
    for architecture in ('hierarchy','flat'):
        rows=torch.load(a.study/f'event_models/{architecture}_events.pt',weights_only=False)
        for shuffled in [False,True]:
            name=f'{architecture}_'+('shuffled_latent_scaled' if shuffled else 'latent_scaled')
            data,scale,diag=rescale(rows,shuffle=shuffled)
            path=a.out/f'{name}.npz';results[name]=fit(data,path);diagnostics[name]=diag
            # Fold the train-only unit conversion into saved means/stds. A
            # future runtime can feed original features without hidden scaling.
            head=dict(np.load(path));head['mean']=head['mean']/scale;head['std']=head['std']/scale
            np.savez_compressed(path,**head)
    write(a.out/'report.json',dict(results=results,feature_statistics=diagnostics,
        original_metrics=original['metrics'],fit_scope='Same ridge10,targets,source partitions,grouped bootstrap;only latent feature scale changes',
        scale='Training-only per-event latent std with1e-6 floor, physical/action scales unchanged',
        shuffled_control='Permutation separately within train and val;never exchanges labels or partitions',
        validation_development_only=True,test_data_used=False,new_real_data=False,PPO=False,hardware=False,
        independent_backbone_seeds=1,whole_project_complete=False))
    print(json.dumps(dict(stage='completed',outputs=str(a.out))),flush=True)


if __name__=='__main__':main()
