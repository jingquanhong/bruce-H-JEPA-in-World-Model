"""Auditable scientific figures from actual physics trajectories and decisions."""
import json
from pathlib import Path
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'output/bruce_hjepa_thesis_20261204'


def frame(path,time):
    capture=cv2.VideoCapture(str(path));capture.set(cv2.CAP_PROP_POS_MSEC,time*1000);good,image=capture.read();capture.release()
    if not good:raise ValueError(f'Video frame missing: {path} {time}')
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)


def main():
    out=T/'figures';out.mkdir(exist_ok=True)
    run=T/'mujoco_option_heldout/026_chamfered_hjepa_s11003';result=json.loads((run/'result.json').read_text());trace=np.load(run/'trace.npz')
    if not result['success']:raise ValueError('Selected example is not a complete crossing')
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for axis,time in zip(axes.flat,[0.,2.,2.9,3.2,3.5,3.8,4.3,7.2]):
        axis.imshow(frame(run/'execution.mp4',time));axis.set_title(f'{time:.1f} s');axis.axis('off')
    fig.suptitle('MuJoCo: 4cm high, 5cm deep chamfered beam; autonomous sensor feedback\nReal physics rollout, no root control force; three-second recovery included')
    fig.tight_layout();fig.savefig(out/'successful_4cm_sequence.png',dpi=150);plt.close(fig)
    physics=trace['physics'];t=physics[:,0];far=result['metrics']['required_foot_rear_x_m'];height=result['obstacle']['height_z_m']
    fig,axes=plt.subplots(3,2,figsize=(12,10))
    for k,name in enumerate(['right','left']):
        axes[0,0].plot(t,trace['foot_bounds'][:,k,0,0],label=name)
        axes[0,1].plot(t,trace['foot_bounds'][:,k,0,2],label=name)
    axes[0,0].axhline(far,color='black',ls='--',label='Required rear X')
    axes[0,1].axhline(height,color='black',ls='--',label='Obstacle height')
    q=trace['truth_robot_state'][:,4:8];tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,1:3]**2).sum(1),-1,1)))
    axes[1,0].plot(trace['truth_robot_state'][:,0],tilt,label='Physical body tilt');axes[1,0].axhline(15,color='black',ls='--',label='Trial threshold')
    axes[1,1].plot(t,physics[:,1],label='Peak motor speed per 20ms');axes[1,1].axhline(10,color='black',ls='--',label='Operating guard')
    axes[2,0].plot(t,physics[:,3],label='Absolute base control wrench');axes[2,1].plot(t,physics[:,6]*.02,label='Continuous stable hold')
    for ax,label in zip(axes.flat,['Full foot rear X (m)','Foot bottom Z (m)','Tilt (degrees)','Motor speed (rad/s)','Applied base control force (N)','Stable hold (s)']):
        ax.set(xlabel='Simulation time (s)',ylabel=label);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Strict success diagnostics from actual engine state, not predicted outcomes')
    fig.tight_layout();fig.savefig(out/'successful_4cm_physics.png',dpi=160);plt.close(fig)
    events=json.loads((run/'hjepa_mpc.json').read_text())['decisions'];initial=events[0]
    fig,ax=plt.subplots(figsize=(9,4));scores=initial['selected_option_success_score'];labels=[f"clear={p['clearance']:.3f}\nbias={p['bias']}" for p in initial['parameters']]
    colors=['#447e99' if i==initial['selected_index'] else '#b7bdc6' for i in range(len(scores))]
    ax.bar(labels,scores,color=colors);ax.set(ylim=(0,1),ylabel='Uncalibrated completion score',title='Same observed history; four imagined expert options\nChosen option highlighted; alternatives were not physically executed in this trial')
    fig.tight_layout();fig.savefig(out/'interpretable_option_selection.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for axis,(family,index) in zip(axes,[('roof_offset',8),('triple',17),('chamfered',26)]):
        path=next((T/'mujoco_option_heldout').glob(f'{index:03d}_{family}_hjepa_*/execution.mp4'))
        axis.imshow(frame(path,1.8));axis.set_title(family);axis.axis('off')
    fig.suptitle('Actual held-out collision geometry; all model fitting used rectangular boxes')
    fig.tight_layout();fig.savefig(out/'heldout_shape_scenes.png',dpi=160);plt.close(fig)
    (out/'figure_sources.json').write_text(json.dumps(dict(success_example=str(run),physics_source=str(run/'trace.npz'),
        selected_option_event=initial,hardware_actuated=False,images_are_actual_rendered_frames=True),indent=2))
    print(out)


if __name__=='__main__':main()
