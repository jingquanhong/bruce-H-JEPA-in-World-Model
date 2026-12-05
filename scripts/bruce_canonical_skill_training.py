"""Refit JEPA blocks after a controller-equivalent macro canonicalization.

Reuses the exact masked state targets/histories. Only known action features
are re-encoded. No new physics, success fitting, test data or visual targets.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
import bruce_masked_skill_training as original
from skill_macro_actions import encode
from masked_decision_windows import decision_windows
from canonical_controller_macro import canonicalize


def canonical_cache(root,name,model,cfg,artifact,device):
    parent=T/'masked_skill_worldmodels_v1'
    sources=json.loads((root/'macro_sources.json').read_text())
    for split in ('train','val'):
        stored=torch.load(parent/name/f'{split}_latent_cache.pt',map_location='cpu',weights_only=False)
        raw=[]
        with h5py.File(root/f'data/bruce_{split}.h5') as data:
            for source in [r for r in sources if r['split']==split]:
                length=int(data['ep_len'][source['episode']])
                for now in decision_windows(length,source['decision_clock']):
                    raw.append(canonicalize(encode(source['config'],source['strategy'],np.arange(now-8,now+100)*.02,source['decision_clock'])))
        raw=np.stack(raw)
        mean=torch.as_tensor(artifact['stats']['action']['mean'],device=device)
        std=torch.as_tensor(artifact['stats']['action']['std'],device=device).clamp_min(1e-6)
        actions={level:[] for level in stored}
        with torch.no_grad():
            for start in range(0,len(raw),64):
                block=torch.as_tensor(raw[start:start+64],device=device)
                action=model.get_level(1).action_embed((block-mean)/std)
                for level in range(1,model.num_levels+1):
                    if level>1:
                        jepa=model.get_level(level)
                        action=jepa.action_embed(jepa.action_encoder(action.reshape(len(block),action.shape[1]//2,2,99)))
                    if level not in stored:continue
                    stride=2**(level-1);known=8//stride+1;steps=stored[level]['target'].shape[1]
                    actions[level].append(action[:,known-1:known-1+steps].cpu())
        for level in stored:
            stride=2**(level-1);steps=stored[level]['target'].shape[1]
            stored[level]['actions']=torch.cat(actions[level])
            stored[level]['macros']=torch.from_numpy(raw[:,8:8+steps*stride].reshape(len(raw),steps,stride,15).mean(2))
        torch.save(stored,root/name/f'{split}_latent_cache.pt')
    audit=json.loads((parent/name/'sampling_audit.json').read_text())
    for row in audit:row['state_contexts_targets_and_masks_unchanged']=True;row['known_controller_macros_canonicalized']=True
    (root/name/'sampling_audit.json').write_text(json.dumps(audit,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['pipeline','hierarchy','flat'],default='pipeline');a=parser.parse_args();root=a.out.resolve()
    if not root.is_relative_to(ROOT) or not torch.cuda.is_available():raise RuntimeError('Workspace/private CUDA required')
    if a.stage!='pipeline':
        original.cache=canonical_cache
        original.train(root,a.stage)
        return
    root.mkdir(exist_ok=False);parent=T/'masked_skill_worldmodels_v1'
    (root/'data').symlink_to((parent/'data').resolve(),target_is_directory=True)
    for name in ('macro_sources.json','data_audit.json'):shutil.copyfile(parent/name,root/name)
    paths=[Path(__file__),ROOT/'scripts/bruce_masked_skill_training.py',ROOT/'scripts/data/bruce/canonical_controller_macro.py',ROOT/'scripts/data/bruce/skill_block_predictor.py']
    for name,level in [('hierarchy',3),('flat',1)]:
        exp=root/name;exp.mkdir();(exp/f'l{level}_seed42').symlink_to((parent/name/f'l{level}_seed42').resolve(),target_is_directory=True)
        paths.extend(parent/name/f'{split}_latent_cache.pt' for split in ('train','val'))
    protocol=dict(frozen_sha256={str(p):b.digest(p) for p in paths},epochs=40,seed=42,
        model_inputs='Same observed histories and known macros;controller-equivalent near/depth canonicalization at fixedfar',
        physical_scene_and_depth_map_changed=False,context_targets_masks_unchanged=True,parent_encoders_frozen=True,
        head_reinitialized=True,test_used_for_fit=False,success_labels_used=False,
        motivation='Post-hoc controller-parameter sensitivity diagnosis,not an independent method design',
        near_reference_m=.07,reference_source='Original calibration train controller measurednear',
        validation_gate=dict(max_foot_RMSE_first096_m=.02,min_contact_accuracy=.9),
        default_promoted=False,hardware=False,PPO=False,whole_project_complete=False)
    (root/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for p in paths:
        if p.suffix=='.py':
            dest=root/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    for name in ('hierarchy','flat'):
        (root/'status.json').write_text(json.dumps(dict(stage='training_'+name,whole_project_complete=False))+'\n')
        with (root/(name+'_train.log')).open('x') as log:subprocess.run([sys.executable,str(Path(__file__)),'--out',str(root),'--stage',name],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    if any(b.digest(Path(p))!=value for p,value in protocol['frozen_sha256'].items()):raise ValueError('Canonical inputs changed')
    (root/'status.json').write_text(json.dumps(dict(stage='training_complete',whole_project_complete=False))+'\n')


if __name__=='__main__':main()
