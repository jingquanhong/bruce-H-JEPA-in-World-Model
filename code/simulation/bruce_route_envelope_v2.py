"""Self-supervised observed-prefix extrema readouts for macro forecasts.

Long-horizon forecasts silently omit early terminated futures. An additional
readout predicts the peak observed joint speed and torso tilt in the available
macro prefix (at most60s). It never consumes success or termination labels and
never fabricates post-termination frames. Its targets are prefix extrema,
not a calibrated probability of surviving an unobserved future.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import bruce_macro_route_model as macro
import bruce_step_worldmodel as w


def observed_extrema(clocks, states, decision_clock):
    selected = (clocks >= decision_clock-1e-8) & (clocks <= decision_clock+60.)
    values = np.asarray(states)[selected]
    if not len(values):
        raise ValueError('No factual future observations')
    tilt = np.rad2deg(np.arccos(np.clip(values[:,39], -1., 1.)))
    return np.array([np.abs(values[:,10:20]).max(), tilt.max()], dtype=np.float64)


def features(latent, actions):
    """Fixed representation plus known geometry/option interactions."""
    a = np.asarray(actions, dtype=np.float64)
    route = a[:,15]
    height = a[:,20]/.02
    width = (a[:,19]-a[:,18])/.2
    geometry = np.stack([height, width, route, height*route, width*route,
        height*width, height*width*route, a[:,16]/.1, a[:,17]/.1,
        a[:,23]/.05], axis=-1)
    z = np.asarray(latent, dtype=np.float64).reshape(1,-1)
    return np.c_[np.repeat(z,len(a),axis=0), geometry]


def train(collections, out):
    out.mkdir(exist_ok=False)
    cases = []
    frozen = {str(Path(__file__).resolve()): w.sha(Path(__file__))}
    for collection in collections:
        protocol = relocate_recorded_paths(json.loads((collection/'protocol.json').read_text()))
        summary = relocate_recorded_paths(json.loads((collection/'summary.json').read_text()))
        if summary['software_errors'] or not summary['source_integrity']:
            raise ValueError('Invalid route collection')
        for name in ('protocol.json','summary.json'):
            frozen[str(collection/name)] = w.sha(collection/name)
        cases.extend(protocol['cases'])
    train_seeds = {c['seed'] for c in cases if c['split']=='train'}
    val_seeds = {c['seed'] for c in cases if c['split']=='val'}
    if train_seeds & val_seeds:
        raise ValueError('Source-seed partition leakage')
    parent_metadata = {}; metrics = {}; target_audit = []
    for architecture in ('hierarchy','flat'):
        parent, artifact, device, parent_metadata[architecture] = w.load_parent(architecture)
        rows = []
        for case in cases:
            run = Path(case['run'])
            event = relocate_recorded_paths(json.loads((run/'macro_route_decisions.jsonl').read_text().splitlines()[0]))
            with np.load(run/'macro_route_000.npz') as context, np.load(run/'step_observations.npz') as observed:
                z = w.encode(parent,artifact,device,context['pixels'],context['proprio'],architecture)
                latent = np.concatenate([z[level].mean(0).cpu().numpy() for level in (2,3)])
                action = context['actions'][event['selected']:event['selected']+1]
                x = features(latent,action)[0]
                y = observed_extrema(observed['clock'],observed['state'],event['clock'])
                rows.append(dict(x=x,y=y,split=case['split'],seed=case['seed']))
                if architecture=='hierarchy':
                    target_audit.append(dict(run=str(run),seed=case['seed'],split=case['split'],
                        observed_frames=int(((observed['clock']>=event['clock']) &
                            (observed['clock']<=event['clock']+60.)).sum()),
                        target_peak_speed_rad_s=float(y[0]),target_peak_tilt_deg=float(y[1])))
            for name in ('macro_route_decisions.jsonl','macro_route_000.npz','step_observations.npz'):
                frozen[str(run/name)] = w.sha(run/name)
        x = np.stack([r['x'] for r in rows if r['split']=='train'])
        y = np.stack([r['y'] for r in rows if r['split']=='train'])
        vx = np.stack([r['x'] for r in rows if r['split']=='val'])
        vy = np.stack([r['y'] for r in rows if r['split']=='val'])
        mean = x.mean(0); std = np.maximum(x.std(0),.1)
        weights = np.r_[np.full(128,.05),np.ones(10)]
        tx = np.c_[(x-mean)/std*weights,np.ones(len(x))]
        tv = np.c_[(vx-mean)/std*weights,np.ones(len(vx))]
        coefficients = []
        for seed in (42,43,44):
            rng = np.random.default_rng(seed)
            # Positive Bayesian bootstrap keeps every observed prefix in fit.
            sample_weights = rng.exponential(1.,len(x))+.1
            gram = tx@tx.T
            dual = np.linalg.solve(gram+.1*np.diag(1./sample_weights),y)
            coefficients.append(tx.T@dual)
        coefficients = np.stack(coefficients)
        predictions = tv@coefficients.mean(0)
        error = np.abs(predictions-vy)
        calibration = np.quantile(error,.8,axis=0)
        np.savez_compressed(out/f'{architecture}.npz',mean=mean,std=std,weights=weights,
            coefficients=coefficients,calibration=calibration)
        metrics[architecture] = dict(training_prefixes=len(x),validation_prefixes=len(vx),
            validation_MAE=error.mean(0).tolist(),validation_80pct_abs_residual=calibration.tolist(),
            target_order=['peak_joint_speed_rad_s','peak_torso_tilt_deg'])
        del parent
        torch.cuda.empty_cache()
    changed = [p for p,h in frozen.items() if w.sha(Path(p))!=h]
    if changed:
        raise ValueError('Fit inputs changed')
    protocol = dict(schema='observed_macro_prefix_envelope_v2',collections=[str(c) for c in collections],
        parent=parent_metadata,frozen_sha256=frozen,targets=target_audit,metrics=metrics,
        success_labels_used=False,termination_labels_used=False,post_termination_padding=False,
        fitted_readouts_per_architecture=3,fit='Matched ridge readouts with positive bootstrap weights',
        old_real_use='Inherited frozen JEPA/macro predictors;no new real data in envelope fitting',
        PPO=False,hardware=False)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(metrics),flush=True)


class EnvelopeRuntime(macro.Runtime):
    def __init__(self, folder, architecture, envelope_folder):
        super().__init__(folder,architecture)
        self.architecture = architecture
        card = relocate_recorded_paths(json.loads((envelope_folder/'protocol.json').read_text()))
        if card['schema']!='observed_macro_prefix_envelope_v2':
            raise ValueError('Envelope schema mismatch')
        parent = card['parent'][architecture]
        if not w.same_parent_artifact(parent, self.model.parent_metadata):
            raise ValueError('Frozen parent mismatch')
        self.head = dict(np.load(envelope_folder/f'{architecture}.npz'))

    def forecast(self, context, proprio, pixels, candidates):
        result = super().forecast(context,proprio,pixels,candidates)
        model = self.model
        z = w.encode(model.parent,model.artifact,model.device,pixels,proprio,self.architecture)
        latent = np.concatenate([z[level].mean(0).cpu().numpy() for level in (2,3)])
        x = features(latent,candidates); head = self.head
        x = np.c_[(x-head['mean'])/head['std']*head['weights'],np.ones(len(x))]
        result['prefix_envelope'] = np.einsum('nf,sfk->snk',x,head['coefficients'])
        result['prefix_calibration'] = head['calibration']
        return result


def score(predictions, actions):
    base, uncertainty = macro.route_score(predictions,actions)
    envelope = predictions['prefix_envelope']
    conservative = envelope.mean(0)+envelope.std(0)+predictions['prefix_calibration']
    speed = np.maximum(conservative[:,0]-8.,0.)/.5
    tilt = np.maximum(conservative[:,1]-10.,0.)/5.
    return base+speed**2+2*tilt**2, uncertainty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',nargs='+',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    train(args.collection,args.out)


if __name__=='__main__':
    main()
