"""Nominal future reference hypothesis; NEVER changes actual contact guards.

Predicted contact states are used in risk scoring, not as perfect observations
that stall the hypothetical reference clock. Actual low-level task/contact gates
remain enabled and may wait. This is a planning hypothesis, not a safety claim.
"""
import copy
from hjepa_predictive_feedback import coupled_candidates


def nominal_phase_clone(tasks):
    clone=copy.deepcopy(tasks);clone.config=copy.deepcopy(tasks.config)
    clone.config.support_gate=False
    return clone


def nominal_coupled_candidates(b,model,cfg,artifact,device,obs,past,tasks,estimate,clock,parameters,**kwargs):
    return coupled_candidates(b,model,cfg,artifact,device,obs,past,nominal_phase_clone(tasks),estimate,clock,parameters,**kwargs)
