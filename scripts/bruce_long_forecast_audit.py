"""Matched 0.96s prediction audit: flat fine vs hierarchical coarse forecasts.

Both physical readouts are frozen linear probes fit on training observations.
Recorded future actions are conditioning for prediction evaluation only, never
online proposals. Short terminated episodes are explicitly censored, not padded.
"""
import argparse,json
from pathlib import Path
import h5py,numpy as np,torch
import bruce_hjepa as b
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def evaluate(checkpoint,data):
    model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    aux=torch.load(checkpoint.parent/'probes.pt',map_location='cpu',weights_only=False)
    if aux['checkpoint_sha256']!=b.digest(checkpoint):raise ValueError('Readout/checkpoint mismatch')
    level=model.num_levels;records=[];excluded=[]
    with h5py.File(data) as f:
        for ep,(offset,length) in enumerate(zip(f['ep_offset'][:],f['ep_len'][:])):
            offset=int(offset);length=int(length);count=0
            for current in range(108,length-48,12):
                phases=f['action'][offset+current:offset+current+48].reshape(48,10,13)[...,0]
                if not (phases>0).any() and current<150:continue
                start=offset+current-8;now=offset+current
                obs={k:f[k][start:now+1] for k in ('pixels','proprio')};past=f['action'][start:now]
                actions=f['action'][now:now+48][None]
                prediction=b.imagine(model,cfg,obs,past,actions,artifact,device)
                z=prediction[level][0];physical=b.apply_probe(z,aux['probes'][level])
                if level==1:physical=physical[3::4]
                truth=f['diagnostic_target'][now+1:now+49][3::4]
                records.append(dict(episode=ep,source_episode=int(f['source_episode'][ep]),current_s=current*.02,
                    prediction=physical.tolist(),truth=truth.tolist()))
                count+=1
            if not count:excluded.append(dict(episode=ep,source_episode=int(f['source_episode'][ep]),
                reason='No complete uncensored 0.96s motion window; no terminal padding'))
    summary={}
    for steps in (3,6,12):
        per_episode=[]
        for ep in sorted({r['episode'] for r in records}):
            errors=np.stack([np.asarray(r['prediction'])[:steps]-np.asarray(r['truth'])[:steps] for r in records if r['episode']==ep])
            per_episode.append(np.mean(errors**2,axis=(0,1)))
        summary[str(steps*.08)]=dict(equal_episode_rmse=dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(per_episode,axis=0)).tolist())),
            evaluated_episodes=len(per_episode),windows=len(records))
    return dict(checkpoint=str(checkpoint),checkpoint_sha256=b.digest(checkpoint),level_readout=level,
        summary=summary,records=records,excluded=excluded,readout='train-only frozen linear probe for both models',
        source='recorded future actions used only for conditional prediction audit',hardware_qualified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=T/'long_forecast_audit');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);reports={}
    for name,folder,level in [('hierarchical','long_experiment',3),('flat','flat_long_experiment',1)]:
        report=evaluate(T/f'models/{folder}/l{level}_seed42/last.pt',T/'models/long_experiment/data/bruce_val.h5')
        (a.out/f'{name}.json').write_text(json.dumps(report,indent=2));reports[name]=report['summary'];print(name,report['summary'],flush=True)
    (a.out/'summary.json').write_text(json.dumps(dict(models=reports,matched_training='same original 29 episode data, 40 epochs, seed42, same 0.96s maximum physical training horizon',
        caution='One training seed for the long-horizon comparison; short-horizon multi-seed result is reported separately'),indent=2))


if __name__=='__main__':main()
