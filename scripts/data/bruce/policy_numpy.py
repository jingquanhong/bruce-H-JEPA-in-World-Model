"""CPU policy inference with NumPy only; no robot I/O or control enable calls."""
import numpy as np


class NumpyPolicy:
    def __init__(self, path):
        with np.load(path) as data:
            self.layers=[(data[f'weight_{i}'],data[f'bias_{i}']) for i in range(3)]
        self.observation_dimension=self.layers[0][0].shape[1]

    def __call__(self, observation):
        x=np.asarray(observation,dtype=np.float32)
        if x.shape[-1]!=self.observation_dimension or not np.isfinite(x).all():
            raise ValueError('Observation shape or finite-value check failed')
        for i,(weight,bias) in enumerate(self.layers):
            x=x@weight.T+bias
            if i<2:
                x=np.maximum(x,0)+np.expm1(np.minimum(x,0))
        return x
