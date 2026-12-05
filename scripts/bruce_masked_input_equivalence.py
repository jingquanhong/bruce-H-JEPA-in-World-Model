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
                records.append(dict(model=name,source_episode=source['source_episode'],max_abs_error=errors,
                                    target_values_used_for_online_input=False))
            del model,blocks,cached
            torch.cuda.empty_cache()
    peak=max(value for r in records for features in r['max_abs_error'].values() for value in features.values())
    report=dict(records=records,max_abs_error=peak,tolerance=1e-4,passed=peak<1e-4,
        comparison='Saved training-cache known context/actions/macros vs online history-only construction at actual decision',
        future_observations_as_online_inputs=False)
    out=T/'masked_skill_forecast_validation_v1/input_equivalence.json'
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(max_abs_error=peak,passed=report['passed']),indent=2))
    if not report['passed']:raise ValueError('Cache/online features mismatch')


if __name__=='__main__':main()
