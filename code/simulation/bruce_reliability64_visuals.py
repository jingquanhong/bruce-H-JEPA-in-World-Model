"""Export existing paired results, actual video frames and observed-state curves."""

from tools.project_paths import relocate as relocate_recorded_paths
import csv
import json
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
P = ROOT.parent/'results/experiments/bruce_hjepa_finish_20261206'


def sheet(run, path, title):
    capture = cv2.VideoCapture(str(run/'execution.mp4'))
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps<=0 or count<6:
        raise ValueError('Video frames unavailable')
    indices = np.linspace(0,count-1,6).round().astype(int)
    canvas = np.full((550,960,3),245,dtype=np.uint8)
    cv2.putText(canvas,title,(10,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(20,20,20),1)
    provenance = []
    for number,index in enumerate(indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES,int(index));ok,frame=capture.read()
        if not ok:
            raise ValueError('Failed reading real recorded frame')
        y = 45+(number//3)*250; x=(number%3)*320
        canvas[y:y+224,x:x+320] = cv2.resize(frame,(320,224))
        cv2.putText(canvas,f'Simulation t={index/fps:.2f}s',(x+5,y+243),
            cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1)
        provenance.append(dict(frame=int(index),simulation_time_s=float(index/fps)))
    capture.release()
    if not cv2.imwrite(str(path),canvas):
        raise ValueError('Image write failed')
    return dict(source=str(run/'execution.mp4'),frame_indices=provenance,
        frame_selection='Six equally spaced recorded video frames;no synthetic frames')


def main():
    out = P/'reliability64_visuals_v1';out.mkdir(exist_ok=False)
    rows = relocate_recorded_paths(json.loads((P/'common_capture_expansion_report_v1/report.json').read_text()))['cumulative_results']
    rows += relocate_recorded_paths(json.loads((P/'reliability64_cases_v1/summary.json').read_text()))['results']
    assert len(rows)==192 and len({(r['seed'],r['method']) for r in rows})==192
    with (out/'experiment_index_192.csv').open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','method','family','width','height','expected_route','success','outcome','run','video'])
        writer.writeheader()
        for row in rows:
            r=relocate_recorded_paths(json.loads((Path(row['run'])/'result.json').read_text()))
            writer.writerow(dict({k:row.get(k,'') for k in writer.fieldnames if k not in ('video','success','outcome')},
                success=r['success'],outcome=r['outcome'],video=str(Path(row['run'])/'execution.mp4')))
    provenance = {}
    for route in ('cross','bypass'):
        chosen = next(r for r in rows if r['method']=='hierarchy' and r['success'] and r['expected_route']==route)
        provenance[route] = sheet(Path(chosen['run']),out/f'{route}_keyframes.png',
            f'H-JEPA actual recorded {route}; seed{chosen["seed"]}; simulation')
    seeds = sorted({r['seed'] for r in rows})
    selected = next(seed for seed in seeds if all(any(r['seed']==seed and r['method']==m and
        r['success'] and r['expected_route']=='bypass' for r in rows) for m in ('hierarchy','rule','flat')))
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    names=dict(hierarchy='H-JEPA',rule='Strong rule',flat='Flat model')
    for method in names:
        row=next(r for r in rows if r['seed']==selected and r['method']==method)
        with np.load(Path(row['run'])/'step_observations.npz') as z:
            t=z['clock'];s=z['state']
            values=[np.rad2deg(np.arccos(np.clip(s[:,39],-1,1))),
                np.linalg.norm(s[:,28:31],axis=-1),np.minimum(s[:,31],s[:,34]),(s[:,32]+s[:,35])/2]
            for ax,y in zip(axes.flat,values):
                ax.plot(t,y,label=names[method],linewidth=1,alpha=.85)
    titles=['Observed torso tilt (deg)','Observed COM speed (m/s)',
        'Rear ankle forward X (m)','Mean ankle lateral Y (m)']
    for ax,title in zip(axes.flat,titles):
        ax.set(title=title,xlabel='Simulation time (s)');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(f'Paired bypass example, seed{selected};actual observed traces, not aggregate evidence')
    fig.savefig(out/'paired_observed_curves.png',dpi=160);plt.close(fig)
    provenance['curves']=dict(seed=selected,selection='First paired bypass seed where all three succeed',
        source='step_observations.npz;controller-observed states',
        limitation='Illustrative success example;all failures remain in192-episode table')
    (out/'curve_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    (out/'notes.txt').write_text('全部192次为累计64组配对条件×3方法，成功失败均列入索引。\n'+
        '关键帧直接取自已有真实仿真录屏；曲线来自一个三方法均成功的配对绕行例子，不替代整体成功率。\n'+
        '完整多方法累计统计见reliability64_report_v1/report.json；该目录仅导出已有结果，没有重新仿真。\n')
    print(out)


if __name__=='__main__':
    main()
