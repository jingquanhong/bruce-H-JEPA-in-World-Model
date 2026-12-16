"""Finite crossing/bypass options with an explicit strategy identity.

Both plans start from the same saved causal launch estimate. Selection is only
allowed before first lift; switching in midair is deliberately unsupported.
"""
import copy
import numpy as np
from native_crossing_tasks import NativeCrossingTasks
from diagonal_detour_tasks import DiagonalDetourTasks


class TypedStrategyTasks(NativeCrossingTasks):
    def prepare(self,est,**kwargs):
        self.strategy_launch_state=copy.deepcopy(est)
        self.strategy_launch_template=copy.deepcopy(self)
        super().prepare(est,**kwargs)
        self.strategy_events=[]

    def strategy_candidate(self,strategy):
        if strategy not in ('cross','bypass'):raise ValueError('Unknown strategy')
        if self.plan_clock>self.plan.ends[0]-.007:raise ValueError('Strategy changes require both feet before lift')
        clone=copy.deepcopy(self.strategy_launch_template)
        clone.__class__=NativeCrossingTasks if strategy=='cross' else DiagonalDetourTasks
        clone.strategy_events=[]
        clone.config.terminal_height_mode='planned'
        if strategy=='bypass':
            clone.lateral_prepared=True;clone.lateral_prepare_clock=None
            clone.config.diagonal_constrain_capture=True;clone.config.diagonal_release_after_far=True
        clone.prepare(copy.deepcopy(self.strategy_launch_state))
        # Preserve the already executed support-gate history and clock. The
        # candidate's full plan was generated from the original launch state,
        # not from invented future sensor data.
        for key in ('plan_clock','gate_wait','gate_passed','gates','gate_fault'):
            setattr(clone,key,copy.deepcopy(getattr(self,key)))
        return clone

    def commit_strategy(self,clone,strategy,clock):
        if self.plan_clock>self.plan.ends[0]-.007:raise ValueError('Cannot commit a strategy in midair')
        event=dict(kind='typed_strategy_commit',strategy=strategy,clock=clock,
            launch_observation_cached=True,base_actuation=False)
        self.__class__=clone.__class__
        self.__dict__=copy.deepcopy(clone.__dict__)
        self.strategy_events.append(event)
