"""Evidence-only comparison video and scientific plots from archived runs."""
import json
from pathlib import Path
import cv2
import numpy as np
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/bruce_hjepa_thesis_20261204'


def main():
    root=T/'skill_block_shape_exploration_v1';report=json.loads((root/'statistics.json').read_text())
    out=root/'media';out.mkdir(exist_ok=True)
    rows=[];captures=[]
    for method,label in [('height_rule','Height rule'),('flat','Flat JEPA'),('hierarchy','H-JEPA')]:
        row=next(r for r in report['results'] if r['id']==f'low_arch_narrow_s42001_{method}')
        cap=cv2.VideoCapture(row['video'])
        if not cap.isOpened():raise ValueError('Missing archived video')
        rows.append((row,label));captures.append(cap)
    lengths=[int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in captures]
    fps=[c.get(cv2.CAP_PROP_FPS) for c in captures]
    if not all(abs(f-50)<.01 for f in fps):raise ValueError('Expected original50Hz videos')
    width,height=384,288
    video=out/'low_arch_narrow_paired_comparison.mp4'
    writer=imageio.get_writer(video,fps=25,codec='libx264',macro_block_size=None)
    font=cv2.FONT_HERSHEY_SIMPLEX
    try:
        for i in range(0,max(lengths),2):
            canvas=np.full((height+104,width*3,3),245,dtype=np.uint8)
            for column,(cap,(row,label),length) in enumerate(zip(captures,rows,lengths)):
                x=column*width
                cv2.putText(canvas,label,(x+12,23),font,.65,(25,25,25),2,cv2.LINE_AA)
                strategy=row['strategy'] if i/50>=2.9 else 'pending'
                cv2.putText(canvas,'Strategy: '+strategy,(x+12,45),font,.48,(30,30,30),1,cv2.LINE_AA)
                if i<length:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,frame=cap.read()
                    if not ok:raise ValueError('Unreadable source frame')
                    frame=cv2.cvtColor(cv2.resize(frame,(width,height)),cv2.COLOR_BGR2RGB)
                    canvas[56:56+height,x:x+width]=frame
                else:
                    canvas[56:56+height,x:x+width]=225
                    cv2.putText(canvas,'TRIAL ENDED',(x+45,155),font,.68,(90,25,25),2,cv2.LINE_AA)
                    cv2.putText(canvas,row['outcome'],(x+25,188),font,.46,(75,35,35),1,cv2.LINE_AA)
                    cv2.putText(canvas,f'End: {length/50:.2f} s',(x+80,218),font,.48,(45,45,45),1,cv2.LINE_AA)
                text='SUCCESS: audited3s stable hold' if row['success'] else 'FAILED: original label retained'
                cv2.putText(canvas,text,(x+8,height+76),font,.43,(20,95,35) if row['success'] else (115,30,30),1,cv2.LINE_AA)
            cv2.putText(canvas,f'Simulation t={i/50:.2f}s | Illustrative paired case; see all24 outcomes',(12,height+98),font,.44,(20,20,20),1,cv2.LINE_AA)
            writer.append_data(canvas)
            if abs(i/50-3.6)<.011:imageio.imwrite(out/'paired_case_thumbnail.png',canvas)
    finally:
        writer.close()
        for capture in captures:capture.release()
    (out/'media_provenance.json').write_text(json.dumps(dict(source_videos=[r['video'] for r,_ in rows],
        source_fps=50,output_fps=25,edits='Resize,labels,side-by-side only; terminated trials replaced by explicit end cards,never fake holding frames',
        case_role='Selected illustrative success and matched failure; not entire test result',
        original_videos_preserved=True,base_support_force_zero=True),indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    names=['Height rule','Flat JEPA','H-JEPA'];keys=['height_rule','flat','hierarchy']
    values=[report['methods'][k]['successes'] for k in keys]
    bars=axes[0].bar(names,values,color=['#888','#d99b42','#347da8'])
    for bar,value in zip(bars,values):axes[0].text(bar.get_x()+bar.get_width()/2,value+.1,f'{value}/8',ha='center')
    axes[0].set(ylim=(0,8),ylabel='Successful physical simulations',title='All8 conditions per method,2 noise seeds')
    raw=json.loads((T/'masked_skill_forecast_validation_v1/report.json').read_text())['metrics']
    axes[1].bar(['H-JEPA','Flat JEPA'],[100*raw[k+'/0.96']['max_foot_RMSE_m'] for k in ('hierarchy','flat')],color=['#347da8','#d99b42'])
    axes[1].axhline(2,color='#a33',ls='--',label='Original2cm gate remains failed')
    axes[1].set(ylabel='Max foot-center RMSE(cm)',title='Prior isolated validation6 branches')
    axes[1].legend(fontsize=8)
    fig.suptitle('Exploratory error-to-decision study; no established population superiority',fontsize=11)
    fig.savefig(out/'exploration_and_failed_gate.png',dpi=160);plt.close(fig)
    print(str(video))


if __name__=='__main__':main()
