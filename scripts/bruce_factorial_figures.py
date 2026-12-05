"""Publication-style plots from immutable paired trial statistics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204';OUT=T/'figures'
COLORS=dict(fixed='#8798ac',flat='#d69d43',hjepa='#397e99')


def main():
    OUT.mkdir(exist_ok=True);report=json.loads((T/'factorial_shape_robustness/statistics.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    methods=['fixed','flat','hjepa'];heights=[.02,.03,.04];x=np.arange(3)
    for j,m in enumerate(methods):
        values=[]
        for h in heights:
            rows=[r for r in report['rows'] if r['method']==m and r['height_m']==h];values.append(sum(r['success'] for r in rows))
        axes[0].bar(x+(j-1)*.24,np.array(values)/15,width=.23,color=COLORS[m],label=m)
        for k,n in enumerate(values):axes[0].text(x[k]+(j-1)*.24,n/15+.025,f'{n}/15',ha='center',fontsize=8)
        means=[]
        for seed in range(15001,15006):
            rows=[r for r in report['rows'] if r['method']==m and r['seed']==seed];means.append(np.mean([r['success'] for r in rows]))
        axes[1].plot(range(15001,15006),means,'o-',label=m,color=COLORS[m])
    axes[0].set(xticks=x,xticklabels=['2 cm','3 cm','4 cm'],ylim=(0,1.15),ylabel='Physical task success',xlabel='Obstacle height')
    axes[1].set(xticks=range(15001,15006),xticklabels=['1','2','3','4','5'],ylim=(0,1.05),ylabel='Success across 9 shape/height conditions',xlabel='Independent perturbation seed')
    axes[0].legend();axes[1].legend();fig.suptitle('3 shape families excluded from fitting x 3 heights x 5 new seeds; 135 paired executions\nShared seeds correlate conditions; no claim of significant superiority',fontsize=11)
    fig.savefig(OUT/'factorial_shape_success.png',dpi=180);plt.close(fig)
    sensitivity=json.loads((T/'parameter_sensitivity/statistics.json').read_text());variants=list(dict.fromkeys(r['variation'] for r in sensitivity['rows']))
    grid=np.array([[next(r['success'] for r in sensitivity['rows'] if r['variation']==v and r['method']==m) for v in variants] for m in methods])
    fig,ax=plt.subplots(figsize=(12,3.8),layout='constrained');ax.imshow(grid,vmin=0,vmax=1,cmap='RdYlGn',aspect='auto')
    for i in range(3):
        for j in range(len(variants)):ax.text(j,i,'success' if grid[i,j] else 'failure',ha='center',va='center',fontsize=8,color='white')
    ax.set(xticks=np.arange(len(variants)),xticklabels=[v.replace('_','\n') for v in variants],yticks=range(3),yticklabels=methods,
        title='One-factor sensitivity at 4 cm, one shared new seed (14001)\nSevere learned-selector failures retained; descriptive conditional experiment')
    fig.savefig(OUT/'parameter_sensitivity.png',dpi=180);plt.close(fig)
    names=['full hierarchy','no hierarchy goal','no outcome readout'];counts=[8,7,3]
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained');ax.bar(names,np.array(counts)/9,color=['#397e99','#8798ac','#d69d43'])
    for i,n in enumerate(counts):ax.text(i,n/9+.025,f'{n}/9',ha='center')
    ax.set(ylim=(0,1.1),ylabel='Success',title='Ablations on the earlier 9-condition benchmark\nMost observed benefit depends on supervised outcome readout')
    fig.savefig(OUT/'option_ablation.png',dpi=180);plt.close(fig)
    source=dict(factorial=str(T/'factorial_shape_robustness/statistics.json'),sensitivity=str(T/'parameter_sensitivity/statistics.json'),
        ablation=[str(T/n/'statistics.json') for n in ['mujoco_option_heldout','option_no_hierarchy','option_no_outcome']],hardware_actuated=False)
    (OUT/'factorial_figure_sources.json').write_text(json.dumps(source,indent=2)+'\n')


if __name__=='__main__':main()
