"""Produce a synchronized evidence video and plots from the fixed new-seed pair."""
import argparse,hashlib,json
from pathlib import Path
import cv2,imageio.v2 as imageio,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--final-study',action='store_true');final=parser.parse_args().final_study
    study=T/('support_relative_handoff_confirmation_v1' if final else 'support_relative_confirmation_v1');out=study/'media';out.mkdir(exist_ok=True)
    report=json.loads((study/'statistics.json').read_text())
    if not report['all_causal_control_prefixes_equal']:raise ValueError('Control-prefix audit failed')
    methods=['baseline','support_relative','planned_height'] if final else ['baseline','support_relative']
    case='opposed_wedges_narrow_s46001' if final else 'low_arch_narrow_s45002'
    runs=[study/f'{case}_{method}' for method in methods]
    labels=['Original reference','Support-relative reference']+(['Support + planned height'] if final else [])
    results=[json.loads((p/'result.json').read_text()) for p in runs]
    captures=[cv2.VideoCapture(str(p/'execution.mp4')) for p in runs]
    lengths=[int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in captures]
    if not all(c.isOpened() and abs(c.get(cv2.CAP_PROP_FPS)-50)<.01 for c in captures):raise ValueError('Invalid source video')
    width,height=480,360;font=cv2.FONT_HERSHEY_SIMPLEX
    video=out/('wedges_s46001_three_controller_comparison.mp4' if final else 'low_arch_s45002_control_comparison.mp4')
    with imageio.get_writer(video,fps=25,codec='libx264',macro_block_size=None) as writer:
        try:
            for i in range(0,max(lengths),2):
                canvas=np.full((height+108,width*len(runs),3),245,dtype='u1')
                for k,(cap,label,r,n) in enumerate(zip(captures,labels,results,lengths)):
                    x=k*width
                    cv2.putText(canvas,label,(x+12,25),font,.65,(25,25,25),2,cv2.LINE_AA)
                    if i<n:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
                        if not ok:raise ValueError('Missing archived source frame')
                        canvas[42:42+height,x:x+width]=cv2.cvtColor(cv2.resize(frame,(width,height)),cv2.COLOR_BGR2RGB)
                    else:
                        canvas[42:42+height,x:x+width]=225
                        cv2.putText(canvas,'TRIAL ENDED',(x+100,165),font,.8,(100,30,30),2,cv2.LINE_AA)
                        cv2.putText(canvas,r['outcome'],(x+100,200),font,.6,(80,40,40),1,cv2.LINE_AA)
                        cv2.putText(canvas,f'End: {n/50:.2f}s',(x+100,235),font,.6,(50,50,50),1,cv2.LINE_AA)
                    text='SUCCESS: full bypass + 3s stable hold' if r['success'] else 'FAILED: original stop criterion'
                    cv2.putText(canvas,text,(x+10,height+65),font,.53,(20,95,35) if r['success'] else (120,35,35),1,cv2.LINE_AA)
                full_counts=' | '.join(f"{m}: {report['methods'][m]['successes']}/8" for m in methods) if final else '4/8 original, 6/8 candidate'
                cv2.putText(canvas,f't={i/50:.2f}s | Selected example; full study: {full_counts}',(12,height+95),font,.52,(30,30,30),1,cv2.LINE_AA)
                writer.append_data(canvas)
                if i==300:imageio.imwrite(out/'comparison_preview.png',canvas)
        finally:
            for cap in captures:cap.release()
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    colors=['#b15a4b','#287e9c','#548a3b'][:len(runs)]
    for run,label,color in zip(runs,labels,colors):
        with np.load(run/'trace.npz') as z:
            time=z['state'][:,0];task=z['tasks'];state=z['state']
            axes[0,0].plot(time,state[:,6],color=color,label=label)
            axes[0,1].plot(time,task[:,18],color=color,label=label)
            axes[1,0].plot(time,state[:,2],color=color,label=label)
    axes[0,0].set(title='Observed COM forward position',ylabel='x (m)',xlim=(3.4,7.3))
    axes[0,1].set(title='Observed COM forward velocity',ylabel='m/s',xlim=(3.4,7.3))
    axes[1,0].axhline(15,color='#777',ls='--',label='Unchanged 15 degree stop')
    axes[1,0].set(title='Physical base tilt',ylabel='degrees',xlabel='simulation time (s)',xlim=(3.4,7.3))
    axes[1,0].legend(fontsize=7)
    counts=[report['methods'][m]['successes'] for m in methods] if final else [report['baseline_successes'],report['candidate_successes']]
    bars=axes[1,1].bar(['Original','Support-relative']+(['Combined'] if final else []),counts,color=colors)
    for b,n in zip(bars,counts):axes[1,1].text(b.get_x()+b.get_width()/2,n+.1,f'{n}/8',ha='center')
    axes[1,1].set(ylim=(0,8.8),ylabel='Successful full bypasses',title='All8 conditions / 4 noise seeds / 2 shapes')
    for ax in axes.flat[:3]:ax.axvline(3.508,color='#888',ls=':',lw=.8)
    axes[0,0].legend(fontsize=8);fig.suptitle('Controller-only comparison; no learned-model advantage claim')
    fig.savefig(out/'control_comparison.png',dpi=150);plt.close(fig)
    provenance=dict(source_videos=[str(p/'execution.mp4') for p in runs],
        source_sha256={str(p/'execution.mp4'):hashlib.sha256((p/'execution.mp4').read_bytes()).hexdigest() for p in runs},
        source_fps=50,output_fps=25,edits='Synchronized side-by-side,resizing,labels; ended trial shown as end card,never fake held pose',
        role=f'Selected illustrative new-noise case; complete{24 if final else 16} executions in statistics.json',
        all_successes_require_zero_base_actuation=True,model_training=False,hardware=False,PPO=False,
        whole_project_complete=False)
    (out/'media_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(video)


if __name__=='__main__':main()
