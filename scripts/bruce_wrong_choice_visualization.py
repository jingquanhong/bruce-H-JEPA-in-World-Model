"""Explain one archived wrong choice, with real truncated/counterfactual traces."""
import json,sys
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
from observed_geometry_grounding import foot_centers


def main():
    name='opposed_wedges_narrow_s42001';run=T/'skill_block_shape_exploration_v1'/(name+'_hierarchy')
    bypass=T/'skill_block_shape_counterfactual_v1'/name
    decision=json.loads((run/'typed_strategy_decision.json').read_text());clock=decision['clock']
    with np.load(run/'skill_block_imagination.npz') as z:
        prediction=z['observed_states'];times=z['times']
    with torch.no_grad():pred=foot_centers(torch.tensor(prediction)).numpy()
    actual=[]
    for path in (run,bypass):
        with np.load(path/'trace.npz') as z:
            ids=np.rint((clock+times)/.002).astype(int);keep=ids<len(z['state']);ids=ids[keep]
            obs=np.c_[z['controller_proprio'][ids],z['state'][ids,3:6]]
        with torch.no_grad():feet=foot_centers(torch.tensor(obs)).numpy()
        actual.append((times[keep],feet))
    out=T/'skill_block_shape_exploration_v1/media';out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    env=json.loads((run/'perception.json').read_text())['envelope']
    colors=['#d55e00','#0072b2'];labels=['cross:selected,failed','bypass:unselected,actual success']
    for side,title in enumerate(('Right sole','Left sole')):
        ax=axes[0,side];ax.add_patch(Rectangle((env['near'],env['y_min']),env['depth'],env['y_max']-env['y_min'],color='gray',alpha=.3,label='Observed obstacle envelope'))
        for option in range(2):
            ax.plot(pred[option,:,side,0],pred[option,:,side,1],ls='--',color=colors[option],label=labels[option]+' forecast')
            _,v=actual[option];ax.plot(v[:,side,0],v[:,side,1],color=colors[option],label=labels[option]+' observed')
        ax.set(xlabel='X(m)',ylabel='Y(m)',title=title+' horizontal center path');ax.set_aspect('equal',adjustable='datalim');ax.grid(alpha=.2)
        ax=axes[1,side]
        for option in range(2):
            ax.plot(times,pred[option,:,side,2]*100,ls='--',color=colors[option],label=labels[option]+' forecast')
            t,v=actual[option];ax.plot(t,v[:,side,2]*100,color=colors[option],label=labels[option]+' observed')
        ax.axhline(env['height']*100,color='gray',ls=':',label='Obstacle top (not a collision test by itself)')
        ax.set(xlabel='Seconds after decision',ylabel='Sole-center height(cm)',title=title+' predicted vs observed height');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7)
    fig.suptitle('Archived H wrong choice: cross cost2.26 vs bypass41.68\nPosthoc paired diagnostic; future observations used only to evaluate saved forecasts',fontsize=12)
    path=out/'wrong_choice_forecast_vs_observed.png';fig.savefig(path,dpi=150);plt.close(fig)
    (out/'wrong_choice_visualization_provenance.json').write_text(json.dumps(dict(prediction_source=str(run/'skill_block_imagination.npz'),
        actual_cross=str(run),actual_bypass=str(bypass),prediction_saved_before_commit=True,
        truncated_failed_trace_not_padded=True,role='One posthoc causal-forecast diagnostic,not aggregate generalization evidence'),indent=2)+'\n')
    print(str(path))


if __name__=='__main__':main()
