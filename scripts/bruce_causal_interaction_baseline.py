"""Capacity-matched causal state x strategy baseline, no JEPA forecast input.

Separately frozen while the test batch runs, before its comparison is read.
It prevents a linear state-only head's missing interactions from masquerading
as a world-model benefit. Existing model readouts are never changed.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,torch
from scipy.optimize import minimize
from scipy.special import expit
from bruce_late_outcome_pipeline import examples
from late_outcome_features import probability


def interaction(x):
    # q/dq/IMU/contact/position35 + observed geometry6. Strategy features are
    # columns41:43. Add the action interaction without additional sensors.
    sign=(2*x[:,41]-1)[:,None]
    return np.c_[x,sign*x[:,:41]]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    if (root/'test_comparison.json').exists():raise RuntimeError('Declare this baseline before inspecting test comparison')
    rows=json.loads((root/'calibration/summary.json').read_text())['results'];x,y,records=examples(rows)
    value=interaction(x['causal_only']);train=np.array([r['split']=='train' for r in records]);val=~train
    mean=value[train].mean(0);std=np.maximum(value[train].std(0),.01)
    design=np.c_[(value[train]-mean)/std,np.ones(train.sum())];penalty=1/(.1*train.sum())
    def objective(w):
        z=design@w;loss=np.mean(np.logaddexp(0,z)-y[train]*z)+.5*penalty*(w[:-1]@w[:-1])
        grad=design.T@(expit(z)-y[train])/len(z);grad[:-1]+=penalty*w[:-1];return loss,grad
    solved=minimize(objective,np.zeros(design.shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=3000))
    if not solved.success:raise RuntimeError(solved.message)
    head=dict(mean=mean,std=std,coefficient=solved.x[:-1],intercept=float(solved.x[-1]),method='causal_interaction')
    path=root/'causal_interaction_baseline.pt'
    if path.exists():raise FileExistsError(path)
    torch.save(head,path);sha=hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(feature_dim=value.shape[1],model_feature_dim=84,regularization_C=.1,std_floor=.01,
        fit_train_only=True,test_comparison_exists_at_freeze=False,head_sha256=sha,
        world_model_used=False,validation_brier=float(np.mean((probability(head,value[val])-y[val])**2)),
        frozen_unix_s=time.time(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        caveat='Additional baseline declared during test execution, before reading its outcomes; original protocol remains intact')
    (root/'causal_interaction_fit.json').write_text(json.dumps(report,indent=2)+'\n')
    deadline=time.monotonic()+1800
    while not (root/'test_comparison.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('No test comparison')
        time.sleep(5)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:raise ValueError('Baseline changed')
    rows=json.loads((root/'test/summary.json').read_text())['results'];tx,ty,trecords=examples(rows)
    score=probability(head,interaction(tx['causal_only']));selection=[]
    for parent in dict.fromkeys(r['parent'] for r in trecords):
        ids=[i for i,r in enumerate(trecords) if r['parent']==parent];i=ids[int(np.argmax(score[ids]))]
        selection.append(dict(parent=parent,strategy=trecords[i]['strategy'],success=bool(ty[i]),scores=score[ids].tolist()))
    result=json.loads((root/'test_comparison.json').read_text());result['methods']['causal_interaction']=dict(
        successes=sum(r['success'] for r in selection),conditions=len(selection),brier=float(np.mean((score-ty)**2)),selections=selection)
    result['causal_interaction_baseline']=report
    (root/'comparison_with_interaction.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:dict(successes=v['successes'],conditions=v['conditions']) for k,v in result['methods'].items()},indent=2),flush=True)


if __name__=='__main__':main()
