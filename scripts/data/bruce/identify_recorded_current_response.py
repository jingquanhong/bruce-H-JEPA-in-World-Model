"""Identify force-command/current timing from archived data; never opens hardware.

Current-to-torque uses the factory constant, not independent torque calibration.
Read timestamps bound host exchanges, not individual device sample instants.
Fit on standing data, evaluate the untouched attempted weight transfer.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    schema=json.loads((a.episode/'motor-exchanges-schema.json').read_text())
    dtype=np.dtype([tuple(x[:2])+((tuple(x[2]),) if len(x)>2 else ()) for x in schema['dtype']])
    binary=a.episode/'motor-exchanges.bin';raw=np.fromfile(binary,dtype=dtype,count=binary.stat().st_size//dtype.itemsize)
    commands=[json.loads(s) for s in (a.episode/'actual-motor-commands.jsonl').read_text().splitlines()]
    ct=np.array([r['monotonic'] for r in commands]);drive=np.array([r['raw_motor_request'] for r in commands])
    cross=json.loads((a.episode/'cross-start.json').read_text())['monotonic']
    rt=(raw['read_begin_monotonic_ns'].astype(float)+raw['read_end_monotonic_ns'])*.5e-9
    valid=raw['valid'].all(axis=1)&(raw['status']==128).all(axis=1)
    valid&=np.isfinite(raw['position_rad']).all(axis=1)&np.isfinite(raw['velocity_rad_s']).all(axis=1)&np.isfinite(raw['iq_A']).all(axis=1)
    raw=raw[valid];rt=rt[valid]
    grid=np.arange(max(ct[0]+1.,rt[0]),min(ct[-1],rt[-1]),.001)
    def interp(values):return np.stack([np.interp(grid,rt,values[:,k]) for k in range(10)],axis=1)
    position=interp(raw['position_rad']);velocity=interp(raw['velocity_rad_s']);measured=.35*interp(raw['iq_A'])
    train=grid<cross;test=grid>=cross
    if train.sum()<100 or test.sum()<100:raise ValueError('Need separate standing and crossing-attempt windows')
    rows=[];best=None;nominal=None
    for lag_ms in np.arange(0.,8.01,.5):
        index=np.searchsorted(ct,grid-lag_ms*.001,side='right')-1
        index=np.maximum(index,0);u=drive[index]
        request=u[:,:10]+3.5*(u[:,10:20]-position)+.35*(u[:,20:]-velocity)
        for tau_ms in (0.,.25,.5,1.,2.,5.,10.,20.):
            alpha=1. if not tau_ms else .001/(tau_ms*.001+.001)
            predicted=lfilter([alpha],[1.,-(1-alpha)],request,axis=0,
                zi=((1-alpha)*request[0])[None,:])[0]
            error=predicted-measured
            record=dict(command_lag_ms=float(lag_ms),current_response_tau_ms=tau_ms,
                standing_rmse_Nm=float(np.sqrt(np.mean(error[train]**2))),
                held_out_transfer_rmse_Nm=float(np.sqrt(np.mean(error[test]**2))))
            rows.append(record)
            if best is None or record['standing_rmse_Nm']<best[0]['standing_rmse_Nm']:best=(record,predicted.copy())
            if tau_ms==10. and (nominal is None or record['standing_rmse_Nm']<nominal[0]['standing_rmse_Nm']):nominal=(record,predicted.copy())
    estimate,predicted=best;nom,old=nominal
    # Independently fit the factory force-PD equation at the selected delay.
    idx=np.maximum(0,np.searchsorted(ct,grid-estimate['command_lag_ms']*.001,side='right')-1);u=drive[idx]
    fits=[]
    for k in range(10):
        X=np.column_stack((u[:,k],u[:,k+10]-position[:,k],u[:,k+20]-velocity[:,k],np.ones(len(grid))))
        coef=np.linalg.lstsq(X[train],measured[train,k],rcond=None)[0]
        fit=X@coef
        fits.append(dict(motor=k+1,feedforward_scale=float(coef[0]),kp_Nm_rad=float(coef[1]),kd_Nm_s_rad=float(coef[2]),bias_Nm=float(coef[3]),
            design_condition=float(np.linalg.cond(X[train])),held_out_rmse_Nm=float(np.sqrt(np.mean((fit[test]-measured[test,k])**2)))))
    np.savez_compressed(a.out/'aligned_force_response.npz',time=grid-cross,position=position,velocity=velocity,
        measured_torque=measured,predicted_torque=predicted,nominal_10ms_torque=old,drive=u)
    report=dict(scope=__doc__,hardware_actuated=False,episode=str(a.episode),
        standing_samples=int(train.sum()),held_out_transfer_samples=int(test.sum()),
        selected_by_standing_only=estimate,best_10ms_model_selected_by_standing_only=nom,
        held_out_error_ratio_10ms_to_selected=nom['held_out_transfer_rmse_Nm']/estimate['held_out_transfer_rmse_Nm'],
        per_motor_unconstrained_factory_gain_fit=fits,
        per_motor_selected_transfer_rmse_Nm=np.sqrt(np.mean((predicted[test]-measured[test])**2,axis=0)).tolist(),
        exchange_duration_p95_ms=float(np.percentile((raw['read_end_monotonic_ns']-raw['read_begin_monotonic_ns'])*1e-6,95)),
        limitations=['Factory .35 Nm/A assumed, no load-cell measurement','Individual device sample time unavailable',
            'Only standing and double-support transfer; no identified single-support behavior','Position-error excitation can be too small to identify Kp independently',
            'This fits current loop and publication delay, not mechanical inertia, backlash or a successful trajectory'],grid_search=rows)
    (a.out/'current_response_identification.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(2,2,figsize=(12,6),sharex=True,layout='constrained')
    mask=(grid-cross>-.15)&(grid-cross<1.35)
    for k,ax in zip((3,4,8,9),axes.ravel()):
        ax.plot(grid[mask]-cross,measured[mask,k],label='Measured current x factory Kt',lw=1.)
        ax.plot(grid[mask]-cross,predicted[mask,k],label='Standing-identified model',lw=1.)
        ax.plot(grid[mask]-cross,old[mask,k],label='Assumed 10 ms model',alpha=.8,lw=1.)
        ax.set_title('Motor '+str(k+1));ax.set_ylabel('Torque estimate (Nm)');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);axes[1,0].set_xlabel('Seconds after cross start');axes[1,1].set_xlabel('Seconds after cross start')
    fig.suptitle('Held-out physical transfer attempt: current-loop model comparison')
    fig.savefig(a.out/'current_response_validation.png',dpi=160);plt.close(fig)
    print(json.dumps({k:report[k] for k in ('selected_by_standing_only','best_10ms_model_selected_by_standing_only','held_out_error_ratio_10ms_to_selected','exchange_duration_p95_ms')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episode',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
