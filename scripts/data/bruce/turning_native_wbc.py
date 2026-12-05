"""Offline native walking needs its stance hip yaw free to turn the body."""
import os
from native_wbc_private import NativeWBCPrivate


class TurningNativeWBCPrivate(NativeWBCPrivate):
    def __init__(self,*args,**kwargs):
        # Fixed hip-yaw pose hold is an optional straight-walking posture
        # modifier, not a motor angle/torque/velocity or balance guard.
        os.environ['BRUCE_STATIONARY_HIP_YAW_HOLD']='0'
        super().__init__(*args,**kwargs)
