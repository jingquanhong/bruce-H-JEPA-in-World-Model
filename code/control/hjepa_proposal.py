"""Small teacher-distilled candidate ranker; all proposals still face JEPA/risk.

Inputs are current encoder/IMU odometry, plan clock and depth envelope. Teacher
scores are model beliefs, not labels that a physical rollout will succeed.
"""
import numpy as np
import torch


def features(proprio,plan_clock,obstacle,parameters):
    p=np.asarray(proprio,dtype=np.float32)
    context=np.concatenate((p,[plan_clock]+[obstacle[k] for k in ('near','depth','height','width')]))
    return np.stack([np.concatenate((context,[0. if q['clearance'] is None else q['clearance']]+q['bias']))
        for q in parameters]).astype('f4')


def network(width=64):return torch.nn.Sequential(torch.nn.Linear(43,width),torch.nn.Tanh(),
    torch.nn.Linear(width,32),torch.nn.Tanh(),torch.nn.Linear(32,1))


class ProposalRanker:
    def __init__(self,path):
        self.artifact=torch.load(path,map_location='cpu',weights_only=False)
        self.model=network(self.artifact.get('width',64));self.model.load_state_dict(self.artifact['state_dict']);self.model.eval()

    @torch.no_grad()
    def shortlist(self,proprio,plan_clock,obstacle,parameters,previous_bias):
        x=features(proprio,plan_clock,obstacle,parameters)
        score=self.model(torch.from_numpy((x-self.artifact['mean'])/self.artifact['std']))[:,0].numpy()
        number=2 if len(parameters)<=4 else 6 if len(parameters)>9 else 3
        chosen=[int(i) for i in np.argsort(score)[:number]]
        # Keep the incumbent and zero correction available for the validated
        # model to assess, even if the distilled proposal puts them last.
        for target in (previous_bias,np.zeros(2)):
            nearest=min(range(len(parameters)),key=lambda i:np.linalg.norm(np.asarray(parameters[i]['bias'])-target)
                +(0 if parameters[i]['clearance'] in (None,.02) else 1))
            if nearest not in chosen:chosen.append(nearest)
        return sorted(chosen),score.tolist()
