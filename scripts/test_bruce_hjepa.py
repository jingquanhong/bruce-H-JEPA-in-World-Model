"""Contracts that matter for offline robot-world-model planning."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bruce_hjepa as bruce


def fixture_file(path):
    with h5py.File(path,'w') as f:
        f['ep_len'] = np.array([24]*5)
        f['ep_offset'] = np.arange(5)*24
        f['ep_success'] = np.array([True,True,False,True,False])
        f['pixels'] = np.zeros((120,8,8,3),dtype='u1')
        f['action'] = np.repeat(np.arange(5,dtype='f4'),24)[:,None]*np.ones((120,300),dtype='f4')
        f['task_action']=np.ones((120,130),dtype='f4')*.01
        f['proprio'] = np.zeros((120,32),dtype='f4')
        f['controller_base_position']=np.tile([.123,0.,.4],(120,1)).astype('f4')
        f['foot_bounds'] = np.zeros((120,2,2,3),dtype='f4')
        f['physical_diagnostics'] = np.zeros((120,11),dtype='f4')
        qpos = np.zeros((120,17),dtype='f4');qpos[:,3]=1.
        f['qpos'] = qpos
        f['root_control_force'] = np.zeros((120,6),dtype='f4')
        f['timestamp_s'] = np.tile(np.arange(24)*.02,5)
        f.attrs['metadata'] = json.dumps(dict(action_dim=300,proprio_dim=32,
            obstacle=dict(height_z_m=.04,depth_x_m=.05,width_y_m=.5),
            episode_sources=[dict(success=bool(s),checks=dict(verified=bool(s)))
                for s in f['ep_success'][:]]))


def test_split_and_normalizer_have_no_validation_leak(tmp_path):
    source = tmp_path/'source.h5'
    fixture_file(source)
    out = tmp_path/'experiment'
    report = bruce.prepare(source,out)
    assert set(report['splits']['train']['trajectory_hashes']).isdisjoint(report['splits']['val']['trajectory_hashes'])
    cfg = bruce.config()
    ds = bruce.dataset(out/'data','train',cfg)
    assert ds.column_names == list(bruce.OBS_KEYS)
    stats = bruce.build_normalizer_artifact(cfg,ds)
    np.testing.assert_allclose(stats['stats']['action']['mean'],1.)
    assert 'diagnostic_target' not in stats['stats']
    for ep,start in ds.clip_indices:
        assert start+ds.last_level['span'] <= ds.lengths[ep]
    with pytest.raises(ValueError,match='exactly one split'):
        bruce.prepare(source,tmp_path/'bad',train_ids=(0,1,2),val_ids=(2,3,4))


def test_probe_targets_use_quaternion_and_pre_action_geometry(tmp_path):
    path=tmp_path/'source.h5'
    fixture_file(path)
    with h5py.File(path,'r+') as f:
        f['physical_diagnostics'][:,2]=42. # deliberately unrelated motor current
        f['foot_bounds'][0,:,0,0]=.123
        q=f['qpos'][1];q[3]=np.cos(np.pi/12);q[4]=np.sin(np.pi/12);f['qpos'][1]=q
        targets=bruce.diagnostic_targets(f,np.array([0,1,24]))
    assert targets[0,1]==0. and abs(targets[1,1]-30.)<1e-4
    np.testing.assert_allclose(targets[1,2:4],.123)
    assert np.isnan(targets[[0,2],2:]).all()


def test_task_inputs_and_flat_hierarchy_use_equal_windows(tmp_path):
    source=tmp_path/'source.h5';fixture_file(source)
    out=tmp_path/'task'
    bruce.prepare(source,out,action_space='task')
    deep=bruce.dataset(out/'data','train',bruce.config(3,'task'))
    flat=bruce.dataset(out/'data','train',bruce.config(1,'task'))
    assert deep.clip_indices==flat.clip_indices
    assert deep.last_level['span']==flat.last_level['span']==21
    assert deep[0]['action_level1'].shape[-1]==130
    assert 'motor_action_diagnostic' not in deep.column_names


def test_paired_group_cannot_cross_splits_and_pose_is_observed(tmp_path):
    source=tmp_path/'source.h5';fixture_file(source)
    with pytest.raises(ValueError,match='group crosses'):
        bruce.prepare(source,tmp_path/'bad',episode_groups={'0':'same','3':'same'})
    out=tmp_path/'structured'
    bruce.prepare(source,out,action_space='task',profile='structured')
    with h5py.File(out/'data/bruce_train.h5') as f:
        assert f['proprio'].shape[-1]==35
        np.testing.assert_allclose(f['proprio'][:,-3],.123)
        np.testing.assert_allclose(f['diagnostic_target'][:,0],0.)


def test_residual_identity_model_preserves_observed_coordinates():
    torch.set_num_threads(2)
    cfg=bruce.config(3,'task','structured')
    module=bruce.TrainingModule(cfg)
    jepa=module.model.get_level(1)
    proprio=torch.randn(2,3,35)
    z=jepa.encode(dict(pixels=torch.randn(2,3,3,64,64),proprio=proprio))['embed_0']
    torch.testing.assert_close(z[...,64:],proprio)
    for level in (1,2,3):
        state=torch.randn(2,3,99);action=torch.randn(2,3,99)
        torch.testing.assert_close(module.model.get_level(level).predict(state,action),state)
    batch=dict(pixels_level1=torch.randn(2,21,3,64,64),proprio_level1=torch.randn(2,21,35),action_level1=torch.randn(2,21,130))
    result=bruce.hjepa_forward(module,batch,'test',cfg,normalize_batch=lambda _:None)
    result['loss'].backward()
    for level in (1,2,3):
        grad=[p.grad for p in module.model.get_level(level).parameters() if p.grad is not None]
        assert grad and sum(g.abs().sum() for g in grad)>0


def test_geometry_decoder_translation_rotation_and_causal_velocity():
    from bruce_geometry_decoder import decode_geometry,constant_velocity_geometry
    p=np.zeros(35);p[20]=1.;p[32:]=[0.,0.,.4]
    before=decode_geometry(p)
    translated=p.copy();translated[32]+=.1
    after=decode_geometry(translated)
    np.testing.assert_allclose(after[[0,2,3,4,5]]-before[[0,2,3,4,5]],.1)
    rotated=p.copy();rotated[20]=np.cos(np.pi/12);rotated[21]=np.sin(np.pi/12)
    assert abs(decode_geometry(rotated)[1]-30.)<1e-8
    p[27]=.1
    future=constant_velocity_geometry(p,3)
    np.testing.assert_allclose(future[:,0],.1*.02*np.arange(1,4))


def test_supported_and_invalid_commands_and_abstention(tmp_path):
    action = np.zeros((2,8,10,30),dtype='f4')
    action[:,:,:,10] = action[:,:,:,15] = 1.57
    action = action.reshape(2,8,300)
    training = action[0].copy()
    assert bruce.support_check(action,training)[0]['passed']
    action[1].reshape(8,10,30)[:,:,20:] = 20.
    result = bruce.support_check(action,training)
    assert result[0]['passed'] and not result[1]['passed']
    assert not result[1]['speed_bounds']
    action[0,0,0] = np.nan
    with pytest.raises(ValueError,match='finite'):
        bruce.support_check(action,training)


def test_crossing_cost_rewards_feasible_forward_progress():
    hold=np.array([0.,0.,-.04,-.04,.055,.055,0.,0.])
    advance=np.array([.02,0.,-.04,.08,.055,.175,0.,.06])
    predictions={1:np.stack([hold,advance])[:,None,:]}
    cost,details=bruce.candidate_cost(predictions,{1:np.zeros(8)},{},dict(near=.08,depth=.05,height=.04),decoder=lambda x:x)
    assert cost[1]<cost[0]
    assert details[1]['predicted_box_penetration_m']==0.
    assert details[1]['progress_cost']<details[0]['progress_cost']


class AdditiveJEPA:
    """Exact known dynamics z_next=z+action, testing timing independently of NN."""
    def __init__(self,upper=False):
        self.upper = upper
        self.action_embed = nn.Identity()
    def action_encoder(self,x):
        return x.sum(2)
    def encode(self,info):
        if self.upper:
            return dict(embed_0=info['pixels'])
        return dict(embed_0=info['proprio'][...,:1])
    def predict(self,z,a):
        return z+a[...,:1]


class AdditiveHierarchy:
    num_levels = 3
    def get_level(self,level):
        return AdditiveJEPA(upper=level>1)


def test_imagination_exact_command_timing_all_three_levels():
    # H=9 gives three level-3 history observations, all before any future action.
    obs = dict(pixels=np.zeros((9,64,64,3),dtype='u1'),proprio=np.zeros((9,32),dtype='f4'))
    obs['proprio'][:,0] = np.arange(9)
    past = np.zeros((8,300),dtype='f4')
    past[:,0] = 1.
    candidates = np.zeros((2,8,300),dtype='f4')
    candidates[0,:,0],candidates[1,:,0] = 2.,-1.
    artifact = dict(stats={k:dict(mean=np.zeros(d,dtype='f4'),std=np.ones(d,dtype='f4')) for k,d in [('action',300),('proprio',32)]})
    cfg = bruce.config()
    pred = bruce.imagine(AdditiveHierarchy(),cfg,obs,past,candidates,artifact,'cpu')
    for level in (1,2,3):
        stride = 2**(level-1)
        np.testing.assert_allclose(pred[level][0,:,0],8+2*stride*np.arange(1,8//stride+1))
        np.testing.assert_allclose(pred[level][1,:,0],8-stride*np.arange(1,8//stride+1))
    np.testing.assert_array_equal(obs['proprio'][:,0],np.arange(9))
    assert pred[3][0,0,0] != pred[3][1,0,0]
    with pytest.raises(ValueError,match='alignment'):
        bruce.imagine(AdditiveHierarchy(),cfg,obs,past[:-1],candidates,artifact,'cpu')


def test_checkpoint_model_uses_real_hjepa_and_all_levels_backpropagate():
    torch.set_num_threads(2)
    cfg = bruce.config()
    module = bruce.TrainingModule(cfg)
    assert type(module.model).__name__ == 'HJEPA'
    batch = dict(pixels_level1=torch.randn(2,21,3,64,64),proprio_level1=torch.randn(2,21,32),
                 action_level1=torch.randn(2,21,300))
    result = bruce.hjepa_forward(module,batch,'test',cfg,normalize_batch=lambda _:None)
    result['loss'].backward()
    for level in (1,2,3):
        gradients = [p.grad for p in module.model.get_level(level).parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        assert sum(g.abs().sum() for g in gradients)>0


def test_task_action_interface_retains_stance_and_rejects_phase_jumps():
    sys.path.insert(0,str(Path(__file__).resolve().parent/'data/bruce'))
    from hjepa_task_reference import task_block_to_references
    block=np.zeros((10,13));block[:,0]=1.;block[:,3]=.4
    block[:,7:10]=[0.,-.07,0.];block[:,10:13]=[.05,.07,.05]
    before=block[0].copy()
    block[:,10]+=np.arange(10)*.0001
    refs=task_block_to_references(block,before,dict(body_rot_matrix=np.eye(3)))
    np.testing.assert_allclose(refs[2]['right_foot_velocity'],0.)
    np.testing.assert_allclose(refs[2]['left_foot_velocity'],[.05,0.,0.])
    assert len(refs)==10 and refs[0]['phase'][0]==1.
    assert 'goal_positions' not in refs[0] and 'goal_torques' not in refs[0]
    assert bruce.support_check(block.reshape(1,1,130),block.reshape(1,130))[0]['passed']
    block[0,0]=4.
    assert not bruce.support_check(block.reshape(1,1,130),block.reshape(1,130))[0]['passed']
    with pytest.raises(ValueError,match='phase'):
        task_block_to_references(block,before,{})
