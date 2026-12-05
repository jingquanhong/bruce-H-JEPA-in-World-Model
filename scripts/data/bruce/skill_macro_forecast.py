"""Efficient trained-range skill-conditioned imagination (no feedback command guess)."""
import numpy as np,torch
from hjepa_geometry_cost import latent_proprio


@torch.no_grad()
def imagine(b,model,cfg,artifact,device,obs,past,candidates):
    count,horizon,dim=candidates.shape
    if dim!=15 or past.shape!=(8,15) or obs['proprio'].shape!=(9,35):raise ValueError('Macro history/action schema mismatch')
    if horizon%4:raise ValueError('Complete macro hierarchy blocks required')
    actions=np.concatenate([np.broadcast_to(past,(count,8,15)),candidates],1)
    batch=dict(pixels_level1=torch.as_tensor(obs['pixels'].copy()).permute(0,3,1,2)[None],
        proprio_level1=torch.as_tensor(obs['proprio'].copy())[None],action_level1=torch.as_tensor(actions.copy()))
    normalized=b.normalize(batch,artifact,device);jepa=model.get_level(1)
    z=jepa.encode(dict(pixels=normalized['pixels_level1'],proprio=normalized['proprio_level1']))['embed_0'].expand(count,-1,-1)
    action=jepa.action_embed(normalized['action_level1']);result={}
    for level in range(1,model.num_levels+1):
        jepa=model.get_level(level)
        if level>1:
            z=jepa.encode(dict(pixels=z[:,::2]))['embed_0']
            chunks=action.reshape(count,action.shape[1]//2,2,action.shape[-1]);action=jepa.action_embed(jepa.action_encoder(chunks))
        known=z.shape[1];roll=z;h=int(cfg[f'level{level}'].wm.history_size)
        steps=min(horizon//2**(level-1),int(cfg[f'level{level}'].wm.rollout_n))
        for step in range(steps):
            end=known-1+step;pred=jepa.predict(roll[:,-h:],action[:,end-h+1:end+1])[:,-1:];roll=torch.cat([roll,pred],1)
        result[level]=roll[:,known:].cpu().numpy()
    return result


def states(prediction,artifact,decoders):
    fine=latent_proprio(prediction[1],artifact)
    if len(prediction)==1:return fine,np.arange(1,fine.shape[1]+1)*.02
    import bruce_hjepa as b
    parts=[fine];times=[np.arange(1,fine.shape[1]+1)*.02]
    for level,after in ((2,.24),(3,.48)):
        z=prediction[level];p=b.apply_probe(z.reshape(-1,z.shape[-1]),decoders[level]).reshape(*z.shape[:-1],35)
        t=np.arange(1,z.shape[1]+1)*.02*2**(level-1);keep=t>after+1e-8;parts.append(p[:,keep]);times.append(t[keep])
    time=np.concatenate(times)
    if not np.all(np.diff(time)>0):raise ValueError('Overlapping macro forecast time ranges')
    return np.concatenate(parts,axis=1),time
