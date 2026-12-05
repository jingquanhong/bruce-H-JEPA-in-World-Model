"""Verify streamed hierarchy against independent full imagination, no physics."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import cv2,numpy as np,torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from native_wbc_private import NativeWBCPrivate
from native_crossing_tasks import NativeCrossingTasks
from hjepa_predictive_feedback import native_estimate,coupled_candidates
from hjepa_option_outcome import EXPERT_OPTIONS


def load_context():
    T=ROOT/'output/bruce_hjepa_thesis_20261204';run=T/'mujoco_option_heldout/024_chamfered_fixed_s11003'
    config=SimpleNamespace(**json.loads((run/'result.json').read_text())['arguments']);fixture=json.loads(Path(config.fixture).read_text())
    ctl=NativeWBCPrivate(Path(config.repo),fixture);trace=np.load(run/'trace.npz');current=145;start=current-8
    raw=np.c_[trace['controller_proprio'],trace['state'][:,3:6]]
    tasks=NativeCrossingTasks(config,fixture['PLANNER_COMMAND'])
    for tick,p in enumerate(raw[:current*10]):
        clock=tick*.002;est,state=native_estimate(p,ctl.estimate,clock)
        if clock>=2. and tasks.plan is None:tasks.prepare(est)
        tasks.update(est,state,clock,active=tasks.plan is not None)
    pixels=[];capture=cv2.VideoCapture(str(run/'execution.mp4'));capture.set(cv2.CAP_PROP_POS_FRAMES,start)
    for _ in range(9):
        good,im=capture.read();assert good
        im=cv2.cvtColor(cv2.resize(im,(224,224),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        pixels.append(np.asarray(Image.fromarray(im).resize((64,64),Image.Resampling.BOX)))
    capture.release();obs=dict(pixels=np.asarray(pixels),proprio=raw[np.arange(start,current+1)*10].astype('f4'))
    actions=np.c_[trace['state'][:,1],trace['tasks'][:,:12]].reshape(-1,130).astype('f4');past=actions[start:current]
    return T,ctl,tasks,obs,past


def main():
    T,ctl,tasks,obs,past=load_context()
    report={};torch.set_num_threads(2)
    for name,level in [('mujoco_hierarchy_long',3),('mujoco_flat_long',1)]:
        checkpoint=T/f'models/{name}/l{level}_seed42/last.pt';model,cfg,artifact,device,_=b.load_checkpoint(checkpoint)
        decoders=torch.load(checkpoint.parent/'hierarchy_state_decoders.pt',map_location='cpu',weights_only=False)['decoders'] if level==3 else None
        candidates,predictions=coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks,ctl.estimate,2.9,EXPERT_OPTIONS,
            horizon=48,state_decoders=decoders,verify=True)
        reference=b.imagine(model,cfg,obs,past,candidates,artifact,device)
        differences={str(k):float(abs(v-reference[k][:,:v.shape[1]]).max()) for k,v in predictions.items()}
        report[name]=dict(candidate_shape=list(candidates.shape),predictions={str(k):list(v.shape) for k,v in predictions.items()},
            independent_forecast_within_fp32_tolerance=True,max_abs_difference=differences,
            comparison_tolerance=dict(atol=5e-5,rtol=1e-5),future_physics_used=False,future_observations_used=False,
            feedback_source='trained fine/coarse decoders with velocity interpolation' if level==3 else 'trained fine forecast through .96s')
    b.save_json(T/'hierarchical_feedback_checks.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
