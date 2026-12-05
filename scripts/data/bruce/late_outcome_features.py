"""Fixed late-decision success-readout features, shared offline and online.

The no-world-model control receives the same current causal proprioception,
observed geometry and strategy parameters. Future outcome labels never enter
these features. JEPA adds its action-conditional 0.24s geometric predictions.
"""
import numpy as np


def features(proprio, geometry, strategy, prediction=None):
    if strategy not in ('cross','bypass'):raise ValueError('Unknown strategy')
    p=np.asarray(proprio,dtype=float)
    if p.shape!=(35,) or not np.isfinite(p).all():raise ValueError('Causal35D observation required')
    base=np.r_[p,[geometry[k] for k in ('height','depth','near','width','y_min','y_max')],
        [strategy=='cross',strategy=='bypass'],geometry['height']+.06 if strategy=='cross' else .06]
    if prediction is None:return base
    from bruce_geometry_decoder import decode_geometry
    pred=np.asarray(prediction)
    if pred.shape!=(12,8) or not np.isfinite(pred).all():raise ValueError('Expected a finite0.24s geometry forecast')
    # Fixed five times, no complete-option result/probe or family/seed label.
    delta=pred[[1,3,5,7,11]]-decode_geometry(p)
    return np.r_[base,delta.reshape(-1)]


def probability(head,x):
    z=(np.asarray(x)-head['mean'])/head['std']@head['coefficient']+head['intercept']
    return 1/(1+np.exp(-np.clip(z,-30,30)))
