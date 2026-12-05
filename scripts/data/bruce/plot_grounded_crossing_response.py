"""Plot archived COM reconstruction against actual transmitted task references."""
import argparse,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model_based_crossing import CrossingPlan


def main(folder):
    cfg=json.loads((folder/'runtime-source/config.json').read_text())
    p=json.loads((folder/'preview-ready.json').read_text())
    plan=CrossingPlan(np.array(p['com0']),np.array(p['feet0']),far=cfg['near']+cfg['depth'],
        height=cfg['height'],clearance=cfg['clearance'],landing_margin=cfg['margin'],transfer=cfg['transfer'],
        swing=cfg['swing'],middle=cfg['middle'],swing_profile=cfg['profile'],x_delay=cfg['x_delay'],cop_outward_bias=cfg['cop_bias'])
    start=json.loads((folder/'cross-start.json').read_text())['monotonic']
    response=np.load(folder/'grounded-com-response.npz')['response'];response=response[response[:,0]>=start-.02]
    commands=[json.loads(s) for s in (folder/'task-commands.jsonl').read_text().splitlines()]
    commands=[r for r in commands if r['stage']=='crossing']
    times=np.array([r['monotonic']-start for r in commands]);clock=[r['plan_clock_s'] for r in commands]
    refs=[plan.sample(t) for t in clock];dcm=np.array([r[1][:2]+r[2][:2]/plan.omega for r in refs])
    actual=response[:,1:3]+response[:,4:6]/plan.omega
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,layout='constrained')
    for k,ax in enumerate(axes):
        ax.plot(times,dcm[:,k]*100,label='Planned DCM')
        ax.plot(response[:,0]-start,actual[:,k]*100,label='Reconstructed measured DCM')
        tol=2.5 if k==0 else .4
        ax.fill_between(times,100*dcm[:,k]-tol,100*dcm[:,k]+tol,alpha=.15,label='Existing lift-off tolerance')
        ax.axvspan(1.,times[-1],color='#c85a50',alpha=.12,label='Plan clock frozen; foot stayed down')
        ax.set_ylabel(('Forward' if k==0 else 'Lateral')+' DCM (cm)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8,loc='upper left');axes[1].set_xlabel('Seconds after crossing request started')
    axes[0].set_title(folder.name+': physical first-lift failure')
    fig.suptitle('Grounded sensor reconstruction; recorded attitude seeded, not motion capture',fontsize=10)
    fig.savefig(folder/'first_lift_response.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);main(p.parse_args().folder)
