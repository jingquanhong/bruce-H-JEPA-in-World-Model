"""Remove an unphysical action-parameter factorization from latent dynamics.

Native crossing/detour references and release gates use near+depth (far),
never the two values separately. This canonicalizes the perceived controller
parameters only; the actual depth map/scene for collision risk is untouched.
"""
import numpy as np


def canonicalize(value):
    x=np.asarray(value,dtype=np.float32).copy()
    if x.shape[-1]!=15:raise ValueError('Expected known controller macro15')
    prepared=x[...,3]>.001
    far=x[...,4]+x[...,5]
    x[...,4]=np.where(prepared,far-.07,x[...,4])
    x[...,5]=np.where(prepared,.07,x[...,5])
    return x


def imagine(b,model,cfg,artifact,device,obs,past,candidates,blocks):
    from skill_block_predictor import imagine as underlying
    return underlying(b,model,cfg,artifact,device,obs,canonicalize(past),canonicalize(candidates),blocks)
