"""Fit a fast candidate proposal to logged imagination scores; no PPO/RL."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts/data/bruce'))
from hjepa_proposal import network,features
import bruce_hjepa as b


def collect(runs):
    rows=[];groups=[]
    for run in runs:
        events=json.loads((run/'hjepa_mpc.json').read_text())['decisions']
        result=json.loads((run/'result.json').read_text());measured=result['geometry_input']['perception']['envelope']
        obstacle={k:measured[k] for k in ('near','depth','height','width')}
        for i,event in enumerate(events,1):
            score=np.asarray(event['scores']);valid=np.asarray(event['permitted'])
            if valid.sum()<2:continue
            f=np.load(run/f'hjepa_mpc_{i:04d}.npz')
            x=features(f['proprio'][-1],event['plan_clock_s'],obstacle,event['parameters'])
            centered=(score[valid]-np.min(score[valid]))/max(np.std(score[valid]),.01)
            rows.extend(zip(x[valid],centered));groups.append((len(rows)-int(valid.sum()),len(rows)))
    if not rows:raise ValueError('No valid teacher scores')
    x,y=zip(*rows);return np.asarray(x),np.asarray(y,dtype='f4')[:,None],groups


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',type=Path,nargs='+',required=True)
    p.add_argument('--val',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--loss',choices=('regression','ranking'),default='regression')
    p.add_argument('--width',type=int,choices=(64,128),default=64)
    a=p.parse_args()
    if set(map(lambda x:x.resolve(),a.train))&set(map(lambda x:x.resolve(),a.val)):raise ValueError('Episode split overlap')
    a.out.mkdir(parents=True,exist_ok=False);torch.manual_seed(42);torch.set_num_threads(2)
    x,y,groups=collect(a.train);vx,vy,vgroups=collect(a.val)
    mean=x.mean(0);std=np.maximum(x.std(0),.001);train=torch.from_numpy((x-mean)/std);target=torch.from_numpy(y)
    val=torch.from_numpy((vx-mean)/std);model=network(a.width);optim=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    n=max(e-s for s,e in groups);index=np.zeros((len(groups),n),dtype=int);mask=np.zeros_like(index,dtype=bool)
    for j,(s,e) in enumerate(groups):index[j,:e-s]=np.arange(s,e);mask[j,:e-s]=True
    index=torch.from_numpy(index);mask=torch.from_numpy(mask)
    target_probability=torch.softmax((-target[:,0][index]/.5).masked_fill(~mask,-1e9),dim=1)
    best=None;best_loss=float('inf');started=time.perf_counter()
    for epoch in range(400):
        model.train();optim.zero_grad();predicted=model(train)
        if a.loss=='ranking':
            logits=(-predicted[:,0][index]).masked_fill(~mask,-1e9)
            loss=-(target_probability*torch.log_softmax(logits,dim=1)).sum(1).mean()
        else:loss=torch.nn.functional.smooth_l1_loss(predicted,target)
        loss.backward();optim.step()
        model.eval()
        with torch.no_grad():
            prediction=model(val).numpy()[:,0]
            value=float(np.mean([vy[s+np.argmin(prediction[s:e]),0]-vy[s:e,0].min() for s,e in vgroups])) if a.loss=='ranking' else float(torch.nn.functional.smooth_l1_loss(torch.from_numpy(prediction[:,None]),torch.from_numpy(vy)))
        if value<best_loss:best_loss=value;best={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best)
    with torch.no_grad():pred=model(val).numpy()[:,0]
    regret=[float(vy[s+np.argmin(pred[s:e]),0]-vy[s:e,0].min()) for s,e in vgroups]
    agreement=[int(np.argmin(pred[s:e])==np.argmin(vy[s:e,0])) for s,e in vgroups]
    artifact=dict(state_dict=best,width=a.width,mean=mean,std=std,train_episodes=list(map(str,a.train)),val_episodes=list(map(str,a.val)),
        teacher='hierarchical predictive MPC scores, not measured future outcomes',hardware_qualified=False)
    torch.save(artifact,a.out/'proposal.pt')
    b.save_json(a.out/'report.json',dict(train_samples=len(x),val_samples=len(vx),train_episodes=len(a.train),val_episodes=len(a.val),
        validation_selection='validation teacher regret' if a.loss=='ranking' else 'validation smooth L1',loss_type=a.loss,val_loss=best_loss,
        top1_teacher_agreement=float(np.mean(agreement)),mean_teacher_regret=float(np.mean(regret)),
        top3_teacher_coverage=float(np.mean([int(np.argmin(vy[s:e,0]) in np.argsort(pred[s:e])[:3]) for s,e in vgroups])),
        physical_success_verified=False,teacher_scores_are_beliefs=True,wall_s=time.perf_counter()-started,
        independent_unit='whole trajectory, correlated decisions within trajectory'))
    print((a.out/'report.json').read_text())


if __name__=='__main__':main()
