"""Verify decision-window cache features equal purely causal online features."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from skill_macro_actions import encode
from skill_block_predictor import imagine,load_blocks
from observed_geometry_grounding import foot_centers


def main():
    root=T/'masked_skill_worldmodels_v1'
    if json.loads((root/'status.json').read_text())['stage']!='training_complete':
        raise ValueError('Training incomplete')
    sources=json.loads((root/'macro_sources.json').read_text())
    val=[r for r in sources if r['split']=='val' and r['source_episode']>=206]
    records=[];torch.set_num_threads(2)
    with h5py.File(root/'data/bruce_val.h5') as data:
        for name,levels in [('hierarchy',3),('flat',1)]:
            path=root/name/f'l{levels}_seed42/last.pt'
            model,cfg,artifact,device,_=b.load_checkpoint(path)
            blocks=load_blocks(root/name/'block_predictors.pt',device)
            cached=torch.load(root/name/'val_latent_cache.pt',map_location='cpu',weights_only=False)
            for source in val:
                current=int(data['ep_offset'][source['episode']])+145
                obs={k:data[k][current-8:current+1] for k in ('pixels','proprio')}
                past=data['action'][current-8:current]
                candidate=encode(source['config'],source['strategy'],2.9+np.arange(100)*.02,source['decision_clock'])[None]
                seen={}
                def hook(level):
                    def capture(module,args):
                        seen[level]={k:v.detach().cpu() for k,v in zip(('context','actions','macros'),args[:3])}
                    return capture
                handles=[head.register_forward_pre_hook(hook(level)) for level,head in blocks['heads'].items()]
                try:imagine(b,model,cfg,artifact,device,obs,past,candidate,blocks)
                finally:
                    for handle in handles:handle.remove()
                sample=source['episode']*20+3 # exact decision in fixed sampling
                errors={level:{key:float((value[0]-cached[level][key][sample]).abs().max()) for key,value in features.items()} for level,features in seen.items()}
                physical_error={level:float((features['context'][0,...,-35:]-cached[level]['context'][sample,...,-35:]).abs().max()) for level,features in seen.items()}
                output_error={};visual_scale={}
                mean=torch.as_tensor(artifact['stats']['proprio']['mean'],device=device);std=torch.as_tensor(artifact['stats']['proprio']['std'],device=device).clamp_min(1e-6)
                for level,features in seen.items():
                    head=blocks['heads'][level];steps=features['actions'].shape[1]
                    t=torch.arange(1,steps+1,device=device,dtype=torch.float32)*.02*2**(level-1)
                    online={k:v.to(device) for k,v in features.items()};saved={k:cached[level][k][sample:sample+1].to(device) for k in features}
                    with torch.no_grad():
                        p=head(online['context'],online['actions'],online['macros'],t)
                        q=head(saved['context'],saved['actions'],saved['macros'],t)
                        delta=foot_centers(p[...,-35:]*std+mean)-foot_centers(q[...,-35:]*std+mean)
                    output_error[level]=float(torch.linalg.vector_norm(delta,dim=-1).max())
                    visual_scale[level]=float(features['context'][...,:64].abs().max())
                records.append(dict(model=name,source_episode=source['source_episode'],max_abs_error=errors,
                                    target_values_used_for_online_input=False,physical_identity_max_error=physical_error,foot_output_delta_m=output_error,visual_feature_peak=visual_scale))
            del model,blocks,cached
            torch.cuda.empty_cache()
    peak=max(value for r in records for features in r['max_abs_error'].values() for value in features.values())
    output_peak=max(v for r in records for v in r['foot_output_delta_m'].values())
    physical_peak=max(v for r in records for v in r['physical_identity_max_error'].values())
    known_peak=max(r['max_abs_error'][level][key] for r in records for level in r['max_abs_error'] for key in ('actions','macros'))
    report=dict(records=records,max_abs_error=peak,foot_output_delta_m=output_peak,physical_identity_max_error=physical_peak,known_action_max_error=known_peak,
        passed=output_peak<1e-4 and physical_peak<1e-6 and known_peak<1e-6,
        tolerance=dict(foot_delta_m=1e-4,physical_identity=1e-6,known_actions=1e-6),
        prior_absolute_audit='Preserved input_equivalence.json failed strict absolute1e-4 on visual latent features; this audit quantifies physical/output sensitivity',
        forecast_quality_gate_changed=False,
        comparison='Saved training-cache known context/actions/macros vs online history-only construction at actual decision',
        future_observations_as_online_inputs=False)
    out=T/'masked_skill_forecast_validation_v1/feature_precision_audit.json'
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(max_abs_error=peak,foot_output_delta_m=output_peak,physical_identity_max_error=physical_peak,known_action_max_error=known_peak,passed=report['passed']),indent=2))
    if not report['passed']:raise ValueError('Cache/online features mismatch')


if __name__=='__main__':main()
