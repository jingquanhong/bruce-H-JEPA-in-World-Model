"""Event-aligned capture scoring on the unchanged observable-feedback executor."""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

import bruce_contact_event_shared_sim as shared
import bruce_contact_event_sim as sim
import bruce_step_worldmodel as w
from bruce_contact_event_model import EventRuntime as RidgeRuntime
from bruce_event_repair_model import RepairModel, SCHEMA

ORIGINAL_ENCODE=w.encode
LAST_INPUT=None
MODE='hierarchy'
MODELS=None
OUT=None


def record_encode(parent,artifact,device,pixels,proprio,architecture):
    global LAST_INPUT
    LAST_INPUT=(pixels,proprio)
    return ORIGINAL_ENCODE(parent,artifact,device,pixels,proprio,architecture)


def capture_cost(predictions,actions):
    """Same physical scales as the fixed-time capture objective, at contact.

    Only predicted double-support events within the known horizon are scored.
    When none is available the event addition is zero and the existing fixed
    objective remains active. This does not bypass any physical guard.
    """
    state=predictions[...,1:]
    horizon=np.where(np.all(actions[:,7:10]==0,axis=-1),.96,3.2)
    times=predictions[...,0]
    double=(state[...,23:25]>.5).all(-1)
    valid=double&(times>0)&(times<=horizon[None,:,None])
    index=np.max(np.where(valid,np.arange(predictions.shape[2])[None,None],-1),axis=-1)
    eligible=index>=0
    last=np.take_along_axis(state,np.maximum(index,0)[...,None,None],axis=2)[...,0,:]
    omega=np.sqrt(9.81/np.clip(last[...,27],.2,.5))
    dcm=last[...,25:27]+last[...,28:30]/omega[...,None]
    feet=last[...,31:37].reshape(*last.shape[:-1],2,3)
    center=feet[...,:2].mean(-2)+[.02,0.]
    capture=np.sum(((dcm-center)/.02)**2,-1)
    speed=np.sum((last[...,28:30]/.06)**2,-1)
    tilt=np.sum((last[...,37:39]/.08)**2,-1)
    tracking=np.mean(((last[...,31:37]-actions[None,:,:6])/.02)**2,-1)
    contacts=np.maximum(.8-last[...,23:25],0).sum(-1)
    per_model=np.where(eligible,capture+.15*speed+.2*tilt+.1*tracking+contacts,0.)
    if not np.isfinite(per_model).all():raise ValueError('Nonfinite event capture cost')
    return per_model.mean(0)+per_model.std(0),eligible


class Runtime:
    def __init__(self,folder,architecture,parent_metadata):
        self.models=[];self.actions=None
        if MODE=='old_event':
            self.ridge=RidgeRuntime(folder,architecture,parent_metadata)
            self.head=self.ridge.head
            return
        card=relocate_recorded_paths(json.loads((MODELS/'protocol.json').read_text()))
        if card['schema']!=SCHEMA or not w.same_parent_artifact(card['common_fixed_parent'],parent_metadata):
            raise ValueError('Adapted event/common base contract mismatch')
        self.device=torch.device('cuda')
        margins=[]
        for seed in card['seeds']:
            checkpoint=torch.load(MODELS/f'{MODE}_s{seed}/last.pt',map_location=self.device,weights_only=False)
            if checkpoint['schema']!=SCHEMA or checkpoint['mode']!=MODE:raise ValueError('Wrong adapted model')
            model=RepairModel(MODE).to(self.device)
            model.load_state_dict(checkpoint['state_dict'],strict=True)
            model.eval().requires_grad_(False);self.models.append(model)
            margins.append(checkpoint['calibration'])
        self.head={'calibration':np.max(margins,axis=0)}

    @torch.no_grad()
    def forecast(self,context,latent,actions):
        self.actions=np.asarray(actions).copy()
        if MODE=='old_event':return self.ridge.forecast(context,latent,actions)
        pixels,proprio=LAST_INPUT;n=len(actions)
        d={k:torch.as_tensor(np.asarray(v).copy(),device=self.device)[None].expand(n,*np.asarray(v).shape)
           for k,v in [('context',context),('pixels',pixels),('proprio',proprio)]}
        d['action']=torch.as_tensor(actions,device=self.device)
        return np.stack([(model(d)[0]*model.ystd+model.ymean).cpu().numpy() for model in self.models])

    def score(self,predictions):
        scores,eligible=capture_cost(predictions,self.actions)
        with (OUT/'event_adapter_scoring.jsonl').open('a') as f:
            f.write(json.dumps(dict(mode=MODE,event_count=predictions.shape[2],scores=scores.tolist(),
                eligible_bootstrap_candidates=eligible.tolist(),physical_objective='event_aligned_capture_plus_original_fixed_cost',
                objective_weight=1.,same_for_all_event_arms=True,confidence_is_safety_probability=False))+'\n')
        return scores


def main():
    global MODE,MODELS,OUT
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--repair-mode',choices=['hierarchy','flat','no_topdown','old_event'],required=True)
    p.add_argument('--repair-models',type=Path,required=True)
    options,remaining=p.parse_known_args();MODE=options.repair_mode;MODELS=options.repair_models.resolve()
    OUT=Path(remaining[remaining.index('--out')+1]);sys.argv=[sys.argv[0],*remaining]
    w.encode=record_encode;sim.EventRuntime=Runtime
    try:shared.main()
    finally:
        w.encode=ORIGINAL_ENCODE
        path=OUT/'result.json'
        if path.exists():
            row=relocate_recorded_paths(json.loads(path.read_text()))
            row['strategy'].update(event_adapter_mode=MODE,event_adapter_models=str(MODELS),
                event_objective='Capture geometry at predicted double support plus original fixed objective',
                common_fixed_time_and_macro_architecture='hierarchy',
                hierarchy_vs_flat_comparison_scope='Event adapter only on common H base;not full-stack Flat comparison',
                topdown_future_latent_conditioning=MODE in ['hierarchy','flat'],
                actual_repo_HJEPA_encoders_adapted=MODE!='old_event',original_checkpoints_unchanged=True)
            sources=[Path(__file__),Path(__file__).with_name('bruce_event_repair_model.py')]
            for source in sources:
                row['source_sha256'][str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
                (OUT/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(row,indent=2)+'\n')


if __name__=='__main__':main()
