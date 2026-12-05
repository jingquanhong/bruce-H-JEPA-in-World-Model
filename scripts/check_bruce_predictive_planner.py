"""Pure-array/native-math check using an already recorded development start."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import cv2
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from native_wbc_private import NativeWBCPrivate
from native_crossing_tasks import NativeCrossingTasks
from hjepa_predictive_feedback import native_estimate,coupled_candidates,predicted_motor_risk,top_down_score
from hjepa_geometry_cost import foot_bounds,latent_proprio
from bruce_geometry_decoder import decode_geometry


def main():
    run=ROOT/'output/bruce_hjepa_thesis_20261204/development_geometry_v2/000_box_fixed_s9601'
    args=json.loads((run/'result.json').read_text())['arguments']
    config=SimpleNamespace(**args)
    fixture=json.loads(Path(config.fixture).read_text());ctl=NativeWBCPrivate(Path(config.repo),fixture)
    with np.load(run/'trace.npz') as trace:
        current=149;start=current-8;indices=np.arange(start,current+1)*10
        proprio=np.c_[trace['controller_proprio'][indices],trace['state'][indices,3:6]].astype('f4')
        actions=np.c_[trace['state'][:,1],trace['tasks'][:,:12]].reshape(-1,130).astype('f4')
        past=actions[start:current]
        replay_proprio=np.c_[trace['controller_proprio'][:current*10],trace['state'][:current*10,3:6]]
    video=cv2.VideoCapture(str(run/'execution.mp4'));pixels=[]
    video.set(cv2.CAP_PROP_POS_FRAMES,start)
    for i in range(9):
        good,im=video.read();assert good
        rgb=cv2.cvtColor(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        pixels.append(np.asarray(Image.fromarray(rgb).resize((64,64),Image.Resampling.BOX)))
    video.release();obs=dict(pixels=np.asarray(pixels),proprio=proprio)
    tasks=NativeCrossingTasks(config,{k:np.asarray(v) for k,v in fixture['PLANNER_COMMAND'].items()})
    for i,p in enumerate(replay_proprio):
        clock=i*.002;est,state=native_estimate(p,ctl.estimate,clock)
        if clock>=2. and tasks.plan is None:tasks.prepare(est)
        tasks.update(est,state,clock,active=tasks.plan is not None)
    before_clock=tasks.plan_clock
    checkpoint=ROOT/'output/bruce_hjepa_paired_20261204/residual_experiment/l3_seed42/last.pt'
    model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
    parameters=[dict(clearance=.02,bias=[0.,0.]),dict(clearance=.04,bias=[-.02,0.])]
    candidates,predictions=coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks,ctl.estimate,2.98,parameters,verify=True)
    assert candidates.shape==(2,12,130) and tasks.plan_clock==before_clock
    assert not hasattr(tasks,'hjepa_velocity_bias')
    raw=latent_proprio(predictions[1],artifact);bounds=foot_bounds(raw);geometry=decode_geometry(raw)
    np.testing.assert_allclose(bounds[:,:,0:2,0,0],geometry[:,:,2:4],atol=1e-8)
    risk,details=predicted_motor_risk(predictions[1],cfg,artifact)
    aux=__import__('torch').load(checkpoint.parent/'probes.pt',map_location='cpu',weights_only=False)
    scores,subgoals=top_down_score(model,predictions,aux['goal_embeddings'],risk,device)
    assert np.isfinite(scores).all() and len(subgoals['subgoals'])==2
    result=dict(feedback_coupling_self_consistent=True,live_task_mutation=False,
        hierarchy_levels=subgoals['levels_used'],subgoals=len(subgoals['subgoals']),
        candidate_shape=list(candidates.shape),motor_risk=details,
        future_truth_used=False,hardware_access=False)
    b.save_json(ROOT/'output/bruce_hjepa_thesis_20261204/predictive_planner_checks.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
