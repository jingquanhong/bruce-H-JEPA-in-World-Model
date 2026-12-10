"""Causal feedback-coupled candidate imagination and top-down latent search.

Simulator-independent: only current observed history, the learned model and
pure native kinematic estimation equations enter hypothetical task generation.
"""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from hjepa_online_clearance import task_vector


class ImaginedStateInvalid(ValueError):
    """A learned hypothetical state is unusable; this is not a motor fault."""


def lift_selection_due(plan_clock,first_lift,interval,feedback_ms,selected=False):
    """Reserve a complete decision interval before lift, including coarse MPC.

    The old 18ms window was skipped by an 80ms controller. Selection must occur
    before the task look-ahead reaches the swing boundary, never in midair.
    """
    latest=first_lift-max(.007,feedback_ms*.001+1e-8)
    earliest=first_lift-max(.10,interval+.025)
    return not selected and earliest-1e-8<=plan_clock<=latest


def bias_command(command,owner,target,dt=.002,tau=.10):
    """Same smooth task adjustment in imagined and actual control loops."""
    target=np.asarray(target,dtype=float)
    if target.shape!=(2,) or abs(target).max()>.025:raise ValueError('Velocity bias outside experiment bounds')
    previous=np.asarray(getattr(owner,'hjepa_velocity_bias',np.zeros(2)))
    value=previous+dt/(tau+dt)*(target-previous)
    owner.hjepa_velocity_bias=value
    command['com_velocity']=command['com_velocity'].copy()
    command['com_velocity'][:2]+=value
    return command


def native_estimate(proprio,estimate,clock):
    from native_coordinate_kernels import urdf_to_native_state
    p=np.asarray(proprio,dtype=float).copy()
    if p.shape!=(35,) or not np.isfinite(p).all():raise ImaginedStateInvalid('Invalid imagined proprio')
    q=p[20:24];norm=np.linalg.norm(q)
    if norm<.25:raise ImaginedStateInvalid('Invalid imagined quaternion')
    q/=norm;R=Rotation.from_quat(np.r_[q[1:],q[0]]).as_matrix()
    try:native,dq=urdf_to_native_state(p[:10],p[10:20])
    except ValueError as error:raise ImaginedStateInvalid(str(error)) from error
    contact=np.repeat(p[30:32]>.5,2).astype(float)
    est=estimate(native,dq,R,p[32:35],R.T@p[24:27],R.T@p[27:30],contact,clock+.6)
    state=dict(base_acc=None)
    return est,state


def propagate_proprio(proprio,dt):
    """Bridge at most one coarse interval using the decoded observed velocities."""
    p=np.asarray(proprio).copy();p[:,:10]+=dt*p[:,10:20];p[:,32:35]+=dt*p[:,27:30]
    if not np.isfinite(p).all() or np.min(np.linalg.norm(p[:,20:24],axis=1))<.25:
        raise ImaginedStateInvalid('Invalid coarse decoded observation')
    q=p[:,20:24];R=Rotation.from_quat(np.c_[q[:,1:],q[:,0]])
    xyzw=(Rotation.from_rotvec(dt*p[:,24:27])*R).as_quat();p[:,20:24]=np.c_[xyzw[:,3],xyzw[:,:3]]
    return p


@torch.no_grad()
def coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks,estimate,clock,parameters,horizon=12,state_decoders=None,verify=False):
    """Generate a task block, predict its resulting state, update feedback.

    Each candidate advances an independent cloned task state machine. Future
    contact/DCM checks use model-predicted state, never a physics-engine rollout.
    """
    if horizon not in (12,48):raise ValueError('Supported research horizons are 0.24 and 0.96 seconds')
    count=len(parameters);jepa=model.get_level(1);history=len(obs['proprio'])
    if horizon==48 and model.num_levels>1 and state_decoders is None:
        raise ValueError('Long hierarchical feedback requires train-only coarse observed-state decoders')
    batch=dict(pixels_level1=torch.as_tensor(obs['pixels'].copy()).permute(0,3,1,2)[None],
        proprio_level1=torch.as_tensor(obs['proprio'].copy())[None],
        action_level1=torch.as_tensor(past.copy())[None])
    norm=b.normalize(batch,artifact,device)
    z={1:jepa.encode(dict(pixels=norm['pixels_level1'],proprio=norm['proprio_level1']))['embed_0'].expand(count,-1,-1)}
    actions={1:jepa.action_embed(norm['action_level1']).expand(count,-1,-1)}
    known={1:z[1].shape[1]};predicted_states={}
    for level in range(2,model.num_levels+1):
        upper=model.get_level(level);lower_actions=actions[level-1]
        z[level]=upper.encode(dict(pixels=z[level-1][:,::2]))['embed_0']
        chunks=lower_actions.reshape(count,lower_actions.shape[1]//2,2,lower_actions.shape[-1])
        actions[level]=upper.action_embed(upper.action_encoder(chunks));known[level]=z[level].shape[1]
    clones=[copy.deepcopy(tasks) for _ in parameters]
    for clone,parameter in zip(clones,parameters):
        clone.config=copy.copy(tasks.config)
        if parameter.get('clearance') is not None:
            if clone.plan_clock>clone.plan.ends[0]-clone.config.feedback_prediction_ms*.001:
                raise ValueError('Cannot change lift amplitude in midair')
            clone.plan.height=clone.config.height+parameter['clearance']
    stats=artifact['stats'];pmean=np.asarray(stats['proprio']['mean']);pstd=np.maximum(stats['proprio']['std'],1e-6)
    amean=torch.as_tensor(stats['action']['mean'],device=device)
    astd=torch.as_tensor(stats['action']['std'],device=device).clamp_min(1e-6)
    raw=np.broadcast_to(obs['proprio'][-1],(count,35)).copy();commands=[]
    for step in range(horizon):
        if step:
            instant=step*.02
            if instant<=int(cfg.level1.wm.rollout_n)*.02+1e-9:
                raw=z[1][:,-1,-35:].cpu().numpy()*pstd+pmean
            else:
                level=2 if instant<=int(cfg.level2.wm.rollout_n)*.04+1e-9 else 3
                decoded,decoded_time=predicted_states[level]
                raw=propagate_proprio(decoded,instant-decoded_time)
        blocks=[]
        for i,(clone,parameter) in enumerate(zip(clones,parameters)):
            est,state=native_estimate(raw[i],estimate,clock+.02*step)
            block=[]
            for tick in range(10):
                command=clone.update(est,state,clock+.02*step+.002*tick,active=True)
                command=bias_command(command,clone,parameter['bias'])
                block.append(task_vector(command))
            blocks.append(np.asarray(block).reshape(130))
        block=np.asarray(blocks,dtype=np.float32);commands.append(block)
        current=jepa.action_embed((torch.as_tensor(block,device=device)-amean)/astd)[:,None]
        actions[1]=torch.cat([actions[1],current],1)
        for level in range(1,model.num_levels+1):
            stride=2**(level-1)
            if (step+1)%stride:continue
            current_model=model.get_level(level)
            if level>1:
                chunk=actions[level-1][:,-2:][:,None]
                macro=current_model.action_embed(current_model.action_encoder(chunk))
                actions[level]=torch.cat([actions[level],macro],1)
            if (step+1)//stride>int(cfg[f'level{level}'].wm.rollout_n):continue
            h=int(cfg[f'level{level}'].wm.history_size)
            predicted=current_model.predict(z[level][:,-h:],actions[level][:,-h:])[:,-1:]
            z[level]=torch.cat([z[level],predicted],1)
            if level>1 and state_decoders is not None:
                predicted_states[level]=(b.apply_probe(predicted[:,0].cpu().numpy(),state_decoders[level]),(step+1)*.02)
    candidates=np.stack(commands,axis=1)
    predictions={level:value[:,known[level]:].cpu().numpy() for level,value in z.items()}
    if verify:
        reference=b.imagine(model,cfg,obs,past,candidates,artifact,device)
        for level,value in predictions.items():
            # Streaming embeds one action at a time; the independent path
            # embeds the full sequence. FP32 GEMM reduction order differs.
            # Bound this numerical discrepancy, without equating bit patterns.
            np.testing.assert_allclose(value,reference[level][:,:value.shape[1]],atol=5e-5,rtol=1e-5)
    return candidates,predictions



def forecast_validity(predictions,artifact):
    """Reject unusable hypothetical trajectories before geometry/risk scoring."""
    from bruce_hardware_frames import motor_state
    stats=artifact['stats']['proprio'];z=np.asarray(predictions[1])
    p=z[...,-35:]*np.maximum(stats['std'],1e-6)+stats['mean']
    reasons=[]
    for i,trajectory in enumerate(p):
        reason=None
        if any(not np.isfinite(v[i]).all() for v in predictions.values()):reason='Nonfinite predicted latent'
        elif np.min(np.linalg.norm(trajectory[:,20:24],axis=1))<.25:reason='Predicted quaternion outside usable neighborhood'
        else:
            try:
                for row in trajectory:motor_state(row[:10],row[10:20])
            except ValueError as error:reason='Predicted motor-coordinate pose: '+str(error)
        reasons.append(reason)
    return np.array([r is None for r in reasons],dtype=bool),reasons


def predicted_motor_risk(z,cfg,artifact):
    from bruce_hardware_frames import motor_state
    stats=artifact['stats']['proprio']
    p=z[...,-35:]*np.maximum(stats['std'],1e-6)+stats['mean']
    costs=[];records=[]
    for trajectory in p:
        q,v=zip(*(motor_state(row[:10],row[10:20]) for row in trajectory))
        q=np.asarray(q);v=np.asarray(v)
        lo=np.full(10,-2.98);hi=np.full(10,2.98);lo[[0,5]]=.02;hi[[0,5]]=np.pi-.02
        speed=float(abs(v).max());angle=float(np.maximum(lo-q,q-hi).clip(0).max())
        cost=float((max(0.,speed-8.)/2.)**2+100*angle**2)
        costs.append(cost);records.append(dict(predicted_peak_motor_speed_rad_s=speed,predicted_angle_violation_rad=angle,
            torque_verified=False,thermal_load_verified=False))
    return np.asarray(costs),records


@torch.no_grad()
def top_down_score(model,predictions,goals,physical_cost,device,hierarchical=True,alignment='legacy80ms'):
    """Upper plans choose subgoals; lower predictions are encoded to match them.

    This is constrained candidate search, rather than the upstream free-action
    gradient solver. The supported candidate parameterization is shared by all
    baselines. Projected lower states and upper subgoals live in the same space.
    """
    if alignment not in ('legacy80ms','trained_overlap'):raise ValueError('Unknown hierarchy alignment')
    levels=model.num_levels
    if not hierarchical or levels==1:
        score=physical_cost+np.mean((predictions[1][:,-1]-goals[1])**2,axis=-1)
        return score,dict(levels_used=[1],subgoals=[])
    highest=levels;cost=np.mean((predictions[highest][:,-1]-goals[highest])**2,axis=-1)+.1*physical_cost
    selected=int(np.argmin(cost));events=[]
    # First common future instant is 80ms, with indices 0/1/3 at L3/L2/L1.
    common_time=.02*2**(highest-1)
    for level in range(highest-1,0,-1):
        upper=model.get_level(level+1)
        if alignment=='trained_overlap':
            upper_dt=.02*2**level;lower_dt=upper_dt/2
            overlap=min(predictions[level+1].shape[1]*upper_dt,predictions[level].shape[1]*lower_dt)
            common_time=np.floor((overlap+1e-9)/upper_dt)*upper_dt
            if common_time<upper_dt:raise ValueError('No aligned trained subgoal horizon')
            source_index=round(common_time/upper_dt)-1;target_index=round(common_time/lower_dt)-1
        else:
            source_index=max(2**(highest-1-level)-1,0)
            target_index=2**(highest-level)-1
        subgoal=predictions[level+1][selected,source_index]
        lower=torch.as_tensor(predictions[level][:,target_index:target_index+1],device=device)
        projected=upper.encode(dict(pixels=lower))['embed_0'][:,0].cpu().numpy()
        distance=np.mean((projected-subgoal)**2,axis=-1)
        cost=physical_cost+distance
        events.append(dict(upper_level=level+1,lower_level=level,upper_candidate=selected,
            future_s=common_time,subgoal=subgoal.tolist(),distance=distance.tolist()))
        selected=int(np.argmin(cost))
    return cost,dict(levels_used=list(range(highest,0,-1)),alignment=alignment,subgoals=events)
