"""Late options with exactly the same COM-transfer prefix.

The common transfer is the verified diagonal expert's transfer. A crossing
option raises the swing and allows the foot above the obstacle; bypass retains
the side constraint. Neither choice resets COM, gate history, or time.
"""
import copy
from diagonal_detour_tasks import DiagonalDetourTasks
from native_crossing_tasks import NativeCrossingTasks
from native_dcm_landing import DCMLanding
from typed_strategy_tasks import TypedStrategyTasks
from terminal_contact_recovery import RecoveryDiagonal,RecoveryNative


class SharedTransferTasks(RecoveryDiagonal):
    default_strategy='bypass'

    def commit_strategy(self,clone,strategy,clock):
        TypedStrategyTasks.commit_strategy(self,clone,strategy,clock)
        self.strategy_events[-1].update(launch_observation_cached=False,common_transfer_prefix_preserved=True)

    def prepare(self,est,**kwargs):
        self.config.diagonal_constrain_capture=True;self.config.diagonal_release_after_far=True
        try:
            super().prepare(est,**kwargs)
            self.bypass_admissible=True;self.default_strategy='bypass'
        except ValueError as error:
            if 'separate lateral gait' not in str(error):raise
            self.bypass_admissible=False;self.default_strategy='cross'
            if hasattr(self.config,'wide_crossing_clearance'):
                clearance=float(self.config.wide_crossing_clearance)
                if not .001<=clearance<=.06:raise ValueError('Crossing clearance outside declared bank')
                self.config.clearance=clearance
            NativeCrossingTasks.prepare(self,est,**kwargs)
        self.strategy_events.append(dict(kind='shared_transfer_default',strategy=self.default_strategy,
            bypass_admissible=self.bypass_admissible))

    def strategy_candidate(self,strategy):
        if strategy not in ('cross','bypass'):raise ValueError('Unknown strategy')
        if strategy=='bypass' and not self.bypass_admissible:raise ValueError('Observed width requires a separate lateral gait')
        if self.plan_clock>self.plan.ends[0]-.007:raise ValueError('No strategy switch in midair')
        clone=copy.deepcopy(self)
        if strategy=='cross':
            clone.__class__=RecoveryNative
            clone.plan.height=self.config.height+self.config.clearance
            landing=DCMLanding.__new__(DCMLanding);landing.__dict__=copy.deepcopy(self.landing.__dict__)
            landing.__dict__.pop('lateral_limits',None);landing.__dict__.pop('early_lateral',None)
            clone.landing=landing
        else:clone.__class__=RecoveryDiagonal
        return clone
