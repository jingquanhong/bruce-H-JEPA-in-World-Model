"""Post-hoc readout diagnosis; never fit on the counterfactual evaluation bank."""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/data/bruce')]
import bruce_hjepa as b
from bruce_geometry_decoder import decode_geometry
from hjepa_geometry_cost import latent_proprio
from bruce_late_forecast_report import physical_targets


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('suite',type=Path);a=p.parse_args()
    out=a.suite/'readout_diagnosis';out.mkdir(exist_ok=False)
    T=a.suite.parent;settings={};records=[];violations=[]
    for name,folder,level in [('long_flat','mujoco_flat_long',1),('long_hierarchy','mujoco_hierarchy_long',3)]:
        checkpoint=T/'models'/folder/f'l{level}_seed42/last.pt'
        artifact=torch.load(checkpoint.parent/'normalizer.pt',map_location='cpu',weights_only=False)
        # Normalizer artifacts carry configuration-independent physical stats.
        decoder=None
        if level==3:
            readout=torch.load(checkpoint.parent/'hierarchy_state_decoders.pt',map_location='cpu',weights_only=False)
            if readout['checkpoint_sha256']!=b.digest(checkpoint) or not readout['train_only_fit']:raise ValueError('Readout provenance failed')
            decoder=readout['decoders'][3]
        settings[name]=(artifact,decoder)
    for case in json.loads((a.suite/'summary.json').read_text())['results']:
        if case['strategy']!='cross':continue
        run=Path(case['run']);meta=json.loads((run/'counterfactual_forecasts.json').read_text());current=round(meta['clock_s']/.02)
        with np.load(run/'counterfactual_forecasts.npz') as forecast:
            for strategy in ('cross','bypass'):
                with np.load(run.with_name(case['parent']+'_'+strategy)/'trace.npz') as trace:truth=physical_targets(trace,current)[3::4]
                for name,(artifact,decoder) in settings.items():
                    if not meta['models'][name]['strategies'][strategy]['valid']:continue
                    key=f'{name}__{strategy}__'
                    try:
                        if decoder is None:
                            observed=latent_proprio(forecast[key+'level1'],artifact)[3::4]
                        else:observed=b.apply_probe(forecast[key+'level3'],decoder)
                        prediction=decode_geometry(observed)
                    except ValueError as error:
                        violations.append(dict(parent=case['parent'],strategy=strategy,model=name,readout='observed-state kinematics',reason=str(error)));continue
                    original=forecast[key+'coarse_geometry']
                    if name=='long_flat':original=original[3::4]
                    if np.any((original[:,1]<0)|(original[:,1]>180)):
                        violations.append(dict(parent=case['parent'],strategy=strategy,model=name,readout='original diagnostic linear probe',
                            reason='tilt outside physically defined0..180deg',min_tilt=float(original[:,1].min()),max_tilt=float(original[:,1].max())))
                    for horizon in (.24,.48,.96):
                        n=round(horizon/.08)
                        if len(truth)<n:continue
                        for label,predicted in [('observed_state_kinematics',prediction),('original_diagnostic_probe',original)]:
                            records.append(dict(parent=case['parent'],strategy=strategy,model=name,horizon_s=horizon,readout=label,
                                mse=np.mean((predicted[:n]-truth[:n])**2,axis=0).tolist()))
    metrics={}
    for record in records:
        key=f"{record['model']}/{record['readout']}/{record['horizon_s']}";metrics.setdefault(key,[]).append(record['mse'])
    metrics={k:dict(branches=len(v),rmse=dict(zip(b.PROBE_NAMES,np.sqrt(np.mean(v,axis=0)).tolist()))) for k,v in metrics.items()}
    report=dict(post_hoc_diagnostic=True,fit=False,weights_changed=False,physics_rerun=False,records=records,metrics=metrics,violations=violations,
        interpretation='Original geometric probe extrapolation is not equivalent to learned dynamics divergence. Existing train-only observed-state readout plus deterministic URDF geometry provides a diagnostic alternative; no H-JEPA superiority claim.',
        deployment_change=False,limitations=['Readout definitions differ between levels; this is not a new frozen model benchmark','No complete-option or calibrated outcome prediction','Short/long training lineages remain different'])
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4));columns=[2,3,6,7]
    for j,name in enumerate(settings):
        v=metrics[f'{name}/observed_state_kinematics/0.96']['rmse']
        ax.bar(np.arange(4)+(j-.5)*.3,[1000*v[b.PROBE_NAMES[k]] for k in columns],.3,label=name)
    ax.set_xticks(np.arange(4),['R rear X','L rear X','R bottom Z','L bottom Z']);ax.set_ylabel('RMSE (mm)');ax.legend();ax.grid(axis='y',alpha=.2)
    ax.set_title('0.96 s: observed-state readout + URDF geometry\nPost-hoc diagnostic, existing frozen readouts; no new fit')
    fig.tight_layout();fig.savefig(out/'kinematic_readout_comparison.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(metrics={k:v for k,v in metrics.items() if 'observed_state' in k and '0.96' in k},violations=len(violations)),indent=2))


if __name__=='__main__':main()
