"""Causality/continuity checks for online clearance proposals; no physics I/O."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from native_crossing_tasks import NativeCrossingTasks
from hjepa_online_clearance import propose,task_vector


def fixture():
    args=json.loads((ROOT/'output/bruce_hjepa_paired_20261204/collection/test_ood_group3_h5_seed9404_reference/arguments.json').read_text())
    args.update(pre_balance_forward_shift_m=0.,pre_balance_height_change_m=0.,support_gate=False)
    config=SimpleNamespace(**args)
    feet=np.array([[0.,-.065,.025],[0.,.065,.025]])
    est=dict(com_position=np.array([.02,0.,.38]),com_velocity=np.zeros(3),body_rot_matrix=np.eye(3))
    for side,foot in zip(('right','left'),feet):
        est[side+'_ankle_position']=foot.copy();est[side+'_foot_position']=foot.copy()
    tasks=NativeCrossingTasks(config,{})
    tasks.prepare(est);tasks.plan_clock=tasks.plan.ends[0]-.02
    return tasks,est,dict(base_acc=np.zeros(3))


def test_online_candidates_change_clearance_without_mutating_live_controller():
    tasks,est,state=fixture()
    clock=tasks.plan_clock;amplitude=tasks.plan.height;config_clearance=tasks.config.clearance
    candidates=propose(tasks,est,state,2.98)
    assert candidates.shape==(3,12,130) and np.isfinite(candidates).all()
    np.testing.assert_allclose(candidates[0,0,:13],candidates[2,0,:13])
    # Identical past/start; future left-foot Z differs in the online proposals.
    z=candidates.reshape(3,120,13)[:,-1,12]
    assert z[0]<z[1]<z[2]
    assert tasks.plan_clock==clock and tasks.plan.height==amplitude
    assert tasks.config.clearance==config_clearance
    assert tasks.landing.segments==[None,None]
    np.testing.assert_allclose(est['com_position'],[.02,0.,.38])


def test_current_state_changes_online_proposals():
    tasks,est,state=fixture()
    original=propose(tasks,est,state,2.98)
    est['com_position'][0]+=.004
    changed=propose(tasks,est,state,2.98)
    assert np.max(abs(changed-original))>1e-5


def test_task_vector_excludes_measured_fields():
    command=dict(phase=np.array([1]),com_position=np.arange(3),com_velocity=np.arange(3)+3,
        right_foot_position=np.arange(3)+6,left_foot_position=np.arange(3)+9,
        measured_future_state=np.full(35,999.))
    np.testing.assert_array_equal(task_vector(command),np.r_[1,np.arange(12)])
