"""Development option: lower crossing apex without altering the shared prefix.

Bypass keeps its original clearance. This is an analytic expert-bank change,
not a learned policy, and does not change actual contact or actuator guards.
"""
from shared_transfer_strategy import SharedTransferTasks


class CrossingClearanceTasks(SharedTransferTasks):
    def strategy_candidate(self, strategy):
        clone = super().strategy_candidate(strategy)
        if strategy == 'cross':
            clearance = float(getattr(self.config, 'crossing_option_clearance', .02))
            if not .015 <= clearance <= .06:
                raise ValueError('Development crossing clearance outside declared range')
            clone.config.clearance = clearance
            clone.plan.height = clone.config.height + clearance
            clone.crossing_option_clearance = clearance
        return clone
