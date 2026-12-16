"""Matched macro predictors with a real/sim shared proprioceptive auxiliary.

Frozen visual H-JEPA encoders, new direct future-latent blocks at .96/2s.
Real data supervises only the shared joint/gyro/contact encoder and local motor
auxiliary. Missing real camera/world-pose/macro labels are never fabricated.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse,copy,json,sys,time
from pathlib import Path
import h5py,numpy as np,torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1];T=ROOT.parent/'results/experiments/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'simulation'),str(ROOT/'control')]
import bruce_hjepa as b
from masked_decision_windows import decision_windows,indices,masked_average
from controller_profile_blocks import profile
from skill_macro_actions import encode
from observed_geometry_grounding import foot_centers
from bruce_offline_motor_dataset import sha
from h_jepa.loss import SIGReg


def common(p):
    """URDF angles/rates, BODY-frame gyro and two observed foot-contact bits."""
    q=F.normalize(p[...,20:24],dim=-1);u=q[...,1:];v=p[...,24:27]
    cross=torch.cross(u,v,dim=-1)
    body=v-2*q[...,:1]*cross+2*torch.cross(u,cross,dim=-1)
    return torch.cat([p[...,:20],body,p[...,30:32]],-1)


def auxiliary_data(device):
    from bruce_motor_jepa import load_data
    from native_coordinate_kernels import native_to_urdf_state
    raw,audit,_=load_data(T/'offline_motor_sensor_v1',torch.device('cpu'));result={}
    def convert(values):
        values=values.numpy();flat=values.reshape(-1,30);out=[]
        for v in flat:
            q,dq=native_to_urdf_state(v[:10].astype(float),v[10:20].astype(float))
            out.append(np.r_[q,dq,v[20:23],v[26:28].max(),v[28:30].max()])
        return torch.as_tensor(np.asarray(out).reshape(*values.shape[:-1],25),device=device,dtype=torch.float32)
    for key,d in raw.items():
        result[key]=dict(context=convert(d['history'][:,0]),target=convert(d['target'][:,1]),
            action=d['actions'][:,:4].to(device),support=d['support'].to(device))
    return result,audit


@torch.no_grad()
def cache(out,name):
    parent=T/'physical_hierarchy_worldmodels_v2'/name/('l3_seed42' if name=='hierarchy' else 'l1_seed42')/'last.pt'
    model,cfg,artifact,device,_=b.load_checkpoint(parent);model.eval();sources=relocate_recorded_paths(json.loads((T/'coverage_skill_worldmodels_v1/macro_sources.json').read_text()))
    folder=out/name;folder.mkdir();(folder/'parent').symlink_to(parent.parent.resolve(),target_is_directory=True)
    for split in ('train','val'):
        records={2:[],3:[]}
        with h5py.File(T/f'coverage_skill_worldmodels_v1/data/bruce_{split}.h5') as f:
            for row in [r for r in sources if r['split']==split]:
                ep=row['episode'];offset=int(f['ep_offset'][ep]);length=int(f['ep_len'][ep]);encoded={l:[] for l in (1,2,3) if name=='hierarchy' or l==1}
                for start in range(0,length,128):
                    end=min(length,start+128);batch=dict(pixels_level1=torch.from_numpy(f['pixels'][offset+start:offset+end]).permute(0,3,1,2)[None],
                        proprio_level1=torch.from_numpy(f['proprio'][offset+start:offset+end])[None],action_level1=torch.from_numpy(f['action'][offset+start:offset+end])[None])
                    x=b.normalize(batch,artifact,device);z=model.get_level(1).encode(dict(pixels=x['pixels_level1'],proprio=x['proprio_level1']))['embed_0'];encoded[1].append(z[0].cpu())
                    if name=='hierarchy':
                        for l in (2,3):
                            z=model.get_level(l).encode(dict(pixels=z[...,:64],proprio_input=z[...,-35:]))['embed_0'];encoded[l].append(z[0].cpu())
                encoded={l:torch.cat(v) for l,v in encoded.items()}
                for now in decision_windows(length,row['decision_clock']):
                    macros=encode(row['config'],row['strategy'],np.arange(now-8,now+100)*.02,row['decision_clock'])
                    x=b.normalize(dict(pixels_level1=torch.zeros(1,1,3,64,64),proprio_level1=torch.zeros(1,1,35),action_level1=torch.from_numpy(macros)[None]),artifact,device)
                    actions=model.get_level(1).action_embed(x['action_level1'])
                    for l,steps in ((2,24),(3,25)):
                        stride=2**(l-1);history,target,mask=indices(now,length,l,steps)
                        if name=='hierarchy':
                            jepa=model.get_level(l);actions=jepa.action_embed(jepa.action_encoder(actions.reshape(1,actions.shape[1]//2,2,99)))
                            action=actions
                        else:action=actions.reshape(1,108//stride,stride,99).mean(2)
                        z=encoded[l if name=='hierarchy' else 1];future=torch.zeros(steps,99);future[torch.from_numpy(mask)]=z[target[mask]]
                        # Macro/action indices are relative to the known9-frame prefix.
                        known=8//stride+1
                        records[l].append(dict(context=z[history],actions=action[0,known-1:known-1+steps].cpu(),
                            macros=torch.from_numpy(macros[8:8+steps*stride].reshape(steps,stride,15).mean(1)),
                            target=future,mask=torch.from_numpy(mask),profile=torch.from_numpy(profile(row['config'])),
                            session=torch.tensor(row['source_episode'])))
        data={l:{k:torch.stack([r[k] for r in rows]) for k in rows[0]} for l,rows in records.items()}
        torch.save(data,folder/(split+'_cache.pt'))
    normalization={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in artifact['stats']['proprio'].items()}
    (folder/'normalization.json').write_text(json.dumps(normalization,indent=2)+'\n')
    return dict(parent=str(parent),parent_sha256=sha(parent),source_episodes_train45_val15=True)


def mlp(a,b,width=256):return nn.Sequential(nn.Linear(a,width),nn.SiLU(),nn.Linear(width,b))


class SharedMacro(nn.Module):
    def __init__(self):
        super().__init__();self.shared=mlp(25,64,128)
        self.heads=nn.ModuleDict({str(l):nn.Sequential(nn.Linear(297+99+15+9+11+192,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,99)) for l in (2,3)})
        self.aux_action=nn.GRU(30,64,batch_first=True);self.aux=mlp(192+64+3,64);self.aux_readout=mlp(64,25,128)
        self.register_buffer('state_mean',torch.zeros(25));self.register_buffer('state_std',torch.ones(25))
        self.register_buffer('action_mean',torch.zeros(30));self.register_buffer('action_std',torch.ones(30))
        self.register_buffer('raw_mean',torch.zeros(297+99+15+9+11));self.register_buffer('raw_std',torch.ones(297+99+15+9+11))

    def encode_common(self,p):return self.shared((p-self.state_mean)/self.state_std)

    def features(self,d,times):
        n,steps,_=d['actions'].shape;t=times[None,:,None].expand(n,-1,-1)
        phase=torch.cat([t]+[f(t*k) for k in (1.,2.,4.,8.) for f in (torch.sin,torch.cos)],-1)
        return torch.cat([d['context'].flatten(1)[:,None].expand(-1,steps,-1),d['actions'],d['macros'],phase,d['profile'][:,None].expand(-1,steps,-1)],-1)

    def predict(self,d,l,times,mean,std):
        raw=(self.features(d,times)-self.raw_mean)/self.raw_std
        physical=d['context'][...,-35:]*std+mean;z=self.encode_common(common(physical)).flatten(1)
        return d['context'][:,-1:]+self.heads[str(l)](torch.cat([raw,z[:,None].expand(-1,raw.shape[1],-1)],-1))

    def auxiliary(self,d):
        z=self.encode_common(d['context']);a,_=self.aux_action((d['action']-self.action_mean)/self.action_std)
        pred=z[:,-1]+self.aux(torch.cat([z.flatten(1),a[:,-1],F.one_hot(d['support'].long(),3).float()],-1))
        y=(d['context'][:,-1]-self.state_mean)/self.state_std+self.aux_readout(pred)
        return y,pred


def train(out,name,mode,seed,updates):
    b.seed_all(seed);torch.set_num_threads(2);device=torch.device('cuda');folder=out/f'{mode}_{name}_s{seed}';folder.mkdir()
    data={s:torch.load(out/name/(s+'_cache.pt'),weights_only=False,map_location=device) for s in ('train','val')}
    normal=relocate_recorded_paths(json.loads((out/name/'normalization.json').read_text()));mean=torch.tensor(normal['mean'],device=device);std=torch.tensor(normal['std'],device=device).clamp_min(1e-6)
    aux,audit=auxiliary_data(device);model=SharedMacro().to(device)
    domains=('sim','real') if mode=='mixed' else ('sim',)
    x=torch.cat([aux[d,'train']['context'].flatten(0,1) for d in domains]);a=torch.cat([aux[d,'train']['action'].flatten(0,1) for d in domains])
    floor=torch.tensor([.03]*10+[.1]*10+[.1]*3+[.1]*2,device=device)
    model.state_mean.copy_(x.mean(0));model.state_std.copy_(torch.maximum(x.std(0),floor));model.action_mean.copy_(a.mean(0));model.action_std.copy_(a.std(0).clamp_min(.05))
    times={l:torch.arange(1,data['train'][l]['target'].shape[1]+1,device=device)*.02*2**(l-1) for l in (2,3)}
    raw=torch.cat([model.features(data['train'][l],times[l]).flatten(0,1) for l in (2,3)])
    model.raw_mean.copy_(raw.mean(0));model.raw_std.copy_(raw.std(0).clamp_min(.05));del raw
    optim=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.001);reg=SIGReg(knots=9,num_proj=32).to(device);used=set();begin=time.monotonic()
    n=len(data['train'][2]['context']);aux_domain='real' if mode=='mixed' else 'sim';ad=aux[aux_domain,'train']
    with (folder/'metrics.jsonl').open('x',buffering=1) as log:
        for step in range(updates):
            ids=torch.randint(n,(64,),device=device);optim.zero_grad(set_to_none=True);losses=[]
            for l in (2,3):
                d={k:v[ids] for k,v in data['train'][l].items()};p=model.predict(d,l,times[l],mean,std);target=d['target'];mask=d['mask']
                physical=F.smooth_l1_loss(p[...,-35:],target[...,-35:],reduction='none').mean(-1)
                feet=F.smooth_l1_loss(foot_centers(p[...,-35:]*std+mean)/.02,foot_centers(target[...,-35:]*std+mean)/.02,reduction='none').mean((-1,-2))
                visual=F.mse_loss(p[...,:64],target[...,:64],reduction='none').mean(-1)
                ps=p[...,-35:]*std+mean;ys=target[...,-35:]*std+mean
                contact=F.binary_cross_entropy_with_logits(4*(ps[...,30:32]-.5),ys[...,30:32].clamp(0,1),reduction='none').mean(-1)
                losses.append(masked_average(3*physical+2*feet+contact+.1*visual,mask))
            ai=torch.randint(len(ad['context']),(16,),device=device);used.update(ai.cpu().tolist());d={k:v[ai] for k,v in ad.items()};y,z=model.auxiliary(d);truth=(d['target']-model.state_mean)/model.state_std
            with torch.no_grad():zt=model.encode_common(d['target'])
            auxiliary=F.smooth_l1_loss(y,truth)+.1*F.mse_loss(z,zt)+.01*reg(model.encode_common(d['context'][:,-1])[None])
            loss=torch.stack(losses).mean()+.25*auxiliary
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite shared JEPA loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step()
            if (step+1)%280==0:
                row=dict(update=step+1,loss=float(loss.detach()),auxiliary_loss=float(auxiliary.detach()),wall_s=time.monotonic()-begin);log.write(json.dumps(row)+'\n');print(folder.name,json.dumps(row),flush=True)
    metrics={}
    with torch.no_grad():
        for l in (2,3):
            errors=[];masks=[];correct=0;total=0
            for start in range(0,len(data['val'][l]['context']),64):
                d={k:v[start:start+64] for k,v in data['val'][l].items()};p=model.predict(d,l,times[l],mean,std);ps=p[...,-35:]*std+mean;ys=d['target'][...,-35:]*std+mean
                errors.append((foot_centers(ps)-foot_centers(ys)).square().sum(-1));masks.append(d['mask'])
                correct+=int((((ps[...,30:32]>.5)==(ys[...,30:32]>.5))*d['mask'][...,None]).sum());total+=int(d['mask'].sum())*2
            error=torch.cat(errors);mask=torch.cat(masks);rmse=((error*mask[...,None]).sum((0,1))/mask.sum()).sqrt()
            metrics[l]=dict(horizon_s=float(times[l][-1]),foot_RMSE_m=rmse.cpu().tolist(),max_foot_RMSE_m=float(rmse.max()),contact_accuracy=correct/total)
        auxiliary_metrics={}
        for domain in ('sim','real'):
            ds=aux[domain,'val'];errors=[]
            for start in range(0,len(ds['context']),256):
                d={k:v[start:start+256] for k,v in ds.items()};y,_=model.auxiliary(d);errors.append(y*model.state_std+model.state_mean-d['target'])
            error=torch.cat(errors);auxiliary_metrics[domain]=dict(windows=len(error),joint_RMSE_rad=float(error[:,:10].square().mean().sqrt()))
    torch.save(dict(state_dict=model.cpu().state_dict(),normalization=normal,architecture=name,mode=mode,seed=seed,updates=updates,
        role='frozen_visual_JEPA_macro_blocks_with_shared_proprioceptive_real_auxiliary',parent=cache_metadata(out,name)),folder/'last.pt')
    report=dict(architecture=name,mode=mode,seed=seed,updates=updates,parameters=sum(p.numel() for p in model.parameters()),
        train_macro_windows=n,val_macro_windows=len(data['val'][2]['context']),macro_batch64_aux_batch16=True,
        actual_auxiliary_domain=aux_domain,unique_auxiliary_training_windows=len(used),
        real_shared_encoder_gradient_used=mode=='mixed',real_missing_camera_world_pose_macro_not_fabricated=True,
        macro_metrics=metrics,auxiliary_metrics=auxiliary_metrics,auxiliary_sampling_audit=audit,
        precision_gate_2cm_90pct_at096=metrics[2]['max_foot_RMSE_m']<=.02 and metrics[2]['contact_accuracy']>=.9,
        no_success_label_loss=True,future_observations_not_inputs=True,hardware=False,PPO=False,whole_project_complete=False)
    (folder/'result.json').write_text(json.dumps(report,indent=2)+'\n')


def cache_metadata(out,name):return relocate_recorded_paths(json.loads((out/'cache_metadata.json').read_text()))[name]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--updates',type=int,default=1960);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('Project private CUDA launcher required')
    a.out.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'simulation/bruce_motor_jepa.py',ROOT/'simulation/bruce_offline_motor_dataset.py',T/'offline_motor_sensor_v1/motor_sensor.h5',T/'coverage_skill_worldmodels_v1/macro_sources.json']
    protocol=dict(seeds=a.seeds,updates=a.updates,frozen_sha256={str(p):sha(p) for p in paths},
        macros_45train15val_box_only=True,real_session_groups_preserved=True,matched_two_heads_each=True,
        same_raw_history_span_per_head=True,same_macro_and_auxiliary_batch_sizes=True,auxiliary_weight=.25,
        fixed_last_weights=True,test_shapes_or_outcomes_not_fitted=True,main_controller_profile='old original reference only',
        new_rolling_detour_data_not_fitted=True,worldmodel_visual_encoders_frozen=True,
        whole_project_complete=False,hardware=False,PPO=False)
    (a.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    metadata={}
    for name in ('hierarchy','flat'):metadata[name]=cache(a.out,name)
    (a.out/'cache_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    for seed in a.seeds:
        for name in ('hierarchy','flat'):
            for mode in ('mixed','sim_only'):train(a.out,name,mode,seed,a.updates)
    if any(sha(Path(p))!=v for p,v in protocol['frozen_sha256'].items()):raise ValueError('Frozen fitting input changed')
    rows=[relocate_recorded_paths(json.loads(p.read_text())) for p in a.out.glob('*/result.json')]
    (a.out/'summary.json').write_text(json.dumps(dict(results=rows,all_arms_complete=len(rows)==4*len(a.seeds),whole_project_complete=False),indent=2)+'\n')


if __name__=='__main__':main()
