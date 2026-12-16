"""Readable views of the same paired traces, without shifting or smoothing data.

This standalone exporter leaves all frozen experiment/plot sources unchanged.
An overlay uses complementary line styles and staggered marker positions;
small multiples share identical time/value axes for direct comparison.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
P=ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'
METHODS=('hierarchy','rule','flat')
NAMES=dict(hierarchy='H-JEPA',rule='Strong rule',flat='Flat model')
COLORS=dict(hierarchy='#1763b5',rule='#d97900',flat='#269368')
TITLES=['Observed torso tilt (deg)','Observed COM speed (m/s)',
    'Rear ankle forward X (m)','Mean ankle lateral Y (m)']
STYLES=dict(hierarchy=dict(linestyle=(0,(1,3)),linewidth=1.8,marker='o'),
    rule=dict(linestyle=(0,(8,5)),linewidth=1.9,marker='s'),
    flat=dict(linestyle='-',linewidth=1.5,marker='^'))


def main():
    provenance=relocate_recorded_paths(json.loads((P/'reliability64_visuals_v1/curve_provenance.json').read_text()))
    seed=provenance['curves']['seed']
    rows=relocate_recorded_paths(json.loads((P/'common_capture_expansion_report_v1/report.json').read_text()))['cumulative_results']
    rows+=relocate_recorded_paths(json.loads((P/'reliability64_cases_v1/summary.json').read_text()))['results']
    traces={};inputs={}
    for method in METHODS:
        row=next(r for r in rows if r['seed']==seed and r['method']==method)
        path=Path(row['run'])/'step_observations.npz'
        inputs[method]=dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path) as z:
            t=z['clock'].copy();s=z['state']
            values=np.stack([np.rad2deg(np.arccos(np.clip(s[:,39],-1.,1.))),
                np.linalg.norm(s[:,28:31],axis=-1),np.minimum(s[:,31],s[:,34]),
                (s[:,32]+s[:,35])/2])
        assert values.shape==(4,len(t)) and np.isfinite(values).all()
        traces[method]=(t,values)
    out=P/'reliability64_curve_views_v2';out.mkdir(exist_ok=False)
    max_time=max(t[-1] for t,y in traces.values())
    limits=[]
    for metric in range(4):
        low=min(y[metric].min() for t,y in traces.values())
        high=max(y[metric].max() for t,y in traces.values())
        margin=max((high-low)*.08,1e-4)
        limits.append((low-margin,high+margin))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,8.2),constrained_layout=True)
    for metric,ax in enumerate(axes.flat):
        # Solid foundation remains visible in the dashed/dotted gaps. Markers
        # are sampled at different recorded times; their values are unchanged.
        for method in ('flat','rule','hierarchy'):
            t,y=traces[method];i=METHODS.index(method)
            style=dict(STYLES[method])
            style.update(markevery=(20+i*45,155),markersize=4.5,
                markerfacecolor='white',markeredgewidth=1.1)
            ax.plot(t,y[metric],color=COLORS[method],label=NAMES[method],**style)
        ax.set(title=TITLES[metric],xlabel='Simulation time (s)',xlim=(0,max_time),ylim=limits[metric])
        ax.grid(alpha=.18);ax.legend(loc='upper left',ncol=3,fontsize=9,handlelength=3.2)
    fig.suptitle(f'Paired bypass example, seed {seed} | solid / dashed / dotted with distinct markers',fontsize=14)
    fig.savefig(out/'paired_curves_overlay.png',dpi=190)
    fig.savefig(out/'paired_curves_overlay.svg')
    plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(14,10.5),sharex=True,sharey='row',constrained_layout=True)
    for metric in range(4):
        for column,method in enumerate(METHODS):
            ax=axes[metric,column];t,y=traces[method]
            ax.plot(t,y[metric],color=COLORS[method],linewidth=1.3)
            ax.set(xlim=(0,max_time),ylim=limits[metric])
            if metric==0:ax.set_title(NAMES[method],color=COLORS[method],fontweight='bold')
            if column==0:ax.set_ylabel(TITLES[metric])
            if metric==3:ax.set_xlabel('Simulation time (s)')
            ax.grid(alpha=.2)
    fig.suptitle(f'Same paired example, seed {seed} | separate columns, identical axes in each row',fontsize=14)
    fig.savefig(out/'paired_curves_separated.png',dpi=190)
    fig.savefig(out/'paired_curves_separated.svg')
    fig.savefig(out/'paired_curves_separated.pdf')
    plt.close(fig)
    (out/'figure_provenance.json').write_text(json.dumps(dict(seed=seed,inputs=inputs,
        scope='Same illustrative paired bypass example as original plot;not aggregate statistics',
        transformations='Same four physical quantities as original;no offsets,time shifts,normalization or smoothing',
        overlay='Different colors,line patterns and staggered real-sample marker positions',
        separated='Same X axis and same per-metric Y range across all methods'),ensure_ascii=False,indent=2)+'\n')
    (out/'notes.txt').write_text('三种方法曲线可读性修订\n'+
        'paired_curves_overlay.png：绿色实线、橙色虚线、蓝色点线，配不同形状标记。\n'+
        'paired_curves_separated.png：三方法各占一列，每行坐标范围完全一致，不存在互相覆盖。\n'+
        'SVG/PDF支持放大或论文排版。仍为原来的91402配对绕行案例；原数据与experiments结果保持不变。\n')
    print(out)


if __name__=='__main__':main()
