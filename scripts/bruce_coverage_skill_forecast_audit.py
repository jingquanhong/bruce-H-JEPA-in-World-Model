"""Isolated validation of factorized physical readout; old precision gate unchanged."""
import argparse,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204';sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from skill_macro_actions import encode
from physical_skill_forecast import states
from controller_profile_blocks import imagine as block_imagine,load_blocks,profile
BLOCKS={}

def imagine(b,model,cfg,artifact,device,obs,past,candidates):
    name="hierarchy" if model.num_levels==3 else "flat"
    if name not in BLOCKS:BLOCKS[name]=load_blocks(T/"coverage_skill_worldmodels_v1"/name/"block_predictors.pt",device)
    return block_imagine(b,model,cfg,artifact,device,obs,past,candidates,BLOCKS[name],obs["controller_profile"])
from observed_geometry_grounding import foot_centers


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve();root=T/'coverage_skill_worldmodels_v1'
    deadline=time.monotonic()+3600
    while not (root/'status.json').exists() or json.loads((root/'status.json').read_text())['stage']!='training_complete':
        if time.monotonic()>deadline:raise TimeoutError('Macro training incomplete')
        time.sleep(5)
    out.mkdir(exist_ok=False);torch.set_num_threads(2);source=json.loads((root/'macro_sources.json').read_text())
    val=[r for r in source if r['split']=='val']
    if len(val)!=15:raise ValueError('Expected15box validation branches')
    files={name:root/name/f'l{level}_seed42/last.pt' for name,level in [('hierarchy',3),('flat',1)]}
    rule=json.loads((root/'protocol.json').read_text())['validation_gate']
    protocol=dict(block_sha256={name:b.digest(root/name/'block_predictors.pt') for name in ('hierarchy','flat')},checkpoint_sha256={k:b.digest(p) for k,p in files.items()},
        known_future_inputs='Chosen skill,observed controller parameters,wall elapsed time15D; no future sensor-dependent commands',
        future_observations_used_for_prediction=False,recorded_future_low_level_commands_used=False,
        split='Box4/5/6cm:previous6validation branches plus9new seed44004 wide/narrow branches;no newshape evaluation used',quality_rule=rule,
        safety_qualification=False,whole_project_complete=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n');records=[];latency={}
    with h5py.File(root/'data/bruce_val.h5') as data:
        for name,path in files.items():
            model,cfg,artifact,device,_=b.load_checkpoint(path);aux={'state_decoders':None,'checkpoint_sha256':b.digest(path)}
            if aux['checkpoint_sha256']!=b.digest(path):raise ValueError('Auxiliary hash mismatch')
            durations=[]
            for row in val:
                ep=row['episode'];offset=int(data['ep_offset'][ep]);length=int(data['ep_len'][ep]);now=offset+145
                obs={k:data[k][now-8:now+1] for k in ('pixels','proprio')};obs['controller_profile']=profile(row['config']);past=data['action'][now-8:now]
                future=encode(row['config'],row['strategy'],2.9+np.arange(100)*.02,row['decision_clock'])[None]
                begin=time.perf_counter();prediction=imagine(b,model,cfg,artifact,device,obs,past,future)
                raw,t=states(prediction,artifact,aux['state_decoders']);durations.append(time.perf_counter()-begin)
                keep=np.isclose(t/.08,np.rint(t/.08),atol=1e-7);raw=raw[0,keep];t=t[keep]
                np.savez_compressed(out/f"{name}_{row['source_episode']}.npz",**obs,past=past,candidates=future,states=raw,times=t,
                    **{f'level{k}':v for k,v in prediction.items()})
                # Evaluation targets retrieved only after predictions saved.
                available=min(100,length-146);target=data['proprio'][now+1:now+1+available]
                index=np.rint(t/.02).astype(int)-1
                for horizon in (.96,2.):
                    valid=(t<=horizon+1e-8)&(index<len(target))
                    complete=bool(valid.any() and abs(t[valid][-1]-horizon)<1e-7)
                    if not complete:
                        records.append(dict(model=name,source_episode=row['source_episode'],partition_origin=row['partition_origin'],strategy=row['strategy'],horizon_s=horizon,censored=True));continue
                    predicted=raw[valid];truth=target[index[valid]]
                    with torch.no_grad():delta=foot_centers(torch.as_tensor(predicted)).numpy()-foot_centers(torch.as_tensor(truth)).numpy()
                    records.append(dict(model=name,source_episode=row['source_episode'],partition_origin=row['partition_origin'],strategy=row['strategy'],horizon_s=horizon,censored=False,
                        foot_xyz_mse=np.mean(delta**2,axis=0).tolist(),observed35_mse=np.mean((predicted-truth)**2,axis=0).tolist(),
                        contact_correct=int(np.count_nonzero((predicted[:,30:32]>.5)==(truth[:,30:32]>.5))),contact_total=truth[:,30:32].size,
                        future_inputs_known_before_execution=True))
            latency[name]=dict(median_s=float(np.median(durations)),p95_s=float(np.quantile(durations,.95)),samples=len(durations),
                role='Desktop6 validation examples,not a controlled runtime microbenchmark orKhadas qualification')
            del model;torch.cuda.empty_cache()
    metrics={};gate={}
    for name in files:
        for horizon in (.96,2.):
            values=[r for r in records if r['model']==name and r['horizon_s']==horizon and not r['censored']]
            if not values:metrics[name+'/'+str(horizon)]=dict(branches=0);continue
            feet=np.sqrt(np.mean([r['foot_xyz_mse'] for r in values],axis=0).sum(-1))
            metrics[name+'/'+str(horizon)]=dict(branches=len(values),right_foot_center_RMSE_m=float(feet[0]),left_foot_center_RMSE_m=float(feet[1]),
                max_foot_RMSE_m=float(feet.max()),contact_accuracy=sum(r['contact_correct'] for r in values)/sum(r['contact_total'] for r in values))
        current=metrics[name+'/.96'] if name+'/.96' in metrics else metrics[name+'/0.96']
        gate[name]=bool(current.get('branches')==15 and current['max_foot_RMSE_m']<=rule['max_foot_RMSE_first096_m'] and current['contact_accuracy']>=rule['min_contact_accuracy'])
    report=dict(protocol=protocol,metrics=metrics,records=records,latency=latency,gate=gate,further_physical_tests_allowed=all(gate.values()),
        physical_trials=0,validation_only=True,model_fitted=False,independent_noise_seed_clusters=2,
        caveat='Direct latent blocks at coarse levels; fineH unchanged; physical identity at all levels;not whole-option success guarantees;2s observations censored after real termination,never padded')
    for origin in ('fresh9validation','previous6validation'):
        split_metrics={}
        for name in files:
            values=[r for r in records if r['model']==name and r['horizon_s']==.96 and not r['censored'] and r['partition_origin']==origin]
            feet=np.sqrt(np.mean([r['foot_xyz_mse'] for r in values],axis=0).sum(-1))
            split_metrics[name]=dict(branches=len(values),max_foot_RMSE_m=float(feet.max()),contact_accuracy=sum(r['contact_correct'] for r in values)/sum(r['contact_total'] for r in values))
        report[origin]=split_metrics
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(metrics=metrics,gate=gate,latency=latency),indent=2),flush=True)


if __name__=='__main__':main()
