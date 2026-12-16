"""Bypass laterally, then reuse observed crouch and adaptive forward capture.

The faulty forward-cycle handoff is avoided without suppressing physical
guards. The forward swing remains outside the observed obstacle envelope;
the independent physical horizontal-route audit still decides bypass success.
"""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import bruce_posture_transition_sim as posture
from bruce_recovery_replanning import dcm_support_margin

ORIGINAL_TASK = posture.PostureTransitionTasks
ORIGINAL_ACTION = posture.action_vector


def handoff_ready(est, soles, obstacle_y_max, padding, omega, elapsed):
    feet = posture.a.e.margin.multi.anchors_from_est(est)
    bounds = [v @ est[side + '_foot_rot_matrix'].T + feet[i]
              for i, (side, v) in enumerate(zip(('right', 'left'), soles))]
    clear = min(b[:, 1].min() for b in bounds) > obstacle_y_max + .015 + padding
    return bool(clear and elapsed >= 1.
        and np.asarray(est['foot_contacts']).reshape(2, 2).any(1).all()
        and np.linalg.norm(est['com_velocity'][:2]) < .035
        and est['body_rot_matrix'][2, 2] > .995
        and dcm_support_margin(est, omega) >= .004)


def _dynamic_padding(config):
    base_padding = float(getattr(config, 'bypass_side_padding_m', .035))
    if not 0. <= base_padding <= .05:
        raise ValueError('Bypass side padding outside0..50mm')
    extra_depth = max(0., float(getattr(config, 'depth', .05)) - .05)
    return min(.05, base_padding + extra_depth)


class LateralCaptureBypass(ORIGINAL_TASK):
    def prepare(self, est, **kwargs):
        if not hasattr(self, 'original_route'):
            requested = getattr(self.config, 'step_route', 'auto')
            self.original_route = ('cross' if self.config.height <= .045 else 'bypass') if requested == 'auto' else requested
            self.config.step_route = self.original_route
        if self.original_route != 'bypass' or getattr(self, 'forward_handoff', False):
            return super().prepare(est, **kwargs)
        # Inflate only the planning envelope. Physics geometry and the depth
        # observation remain unchanged and are retained in their raw archives.
        padding = _dynamic_padding(self.config)
        observed = self.config.obstacle_y_max
        self.config.obstacle_y_max = observed + padding
        try:
            return super().prepare(est, **kwargs)
        finally:
            self.config.obstacle_y_max = observed

    def prepare_cross(self, est):
        # The reused forward capture moves around the side, so its nominal
        # swing clears the floor. Actual obstacle collisions still fail.
        if self.original_route != 'bypass':
            return super().prepare_cross(est)
        height = self.config.height
        self.config.height = 0.
        try:
            value = super().prepare_cross(est)
        finally:
            self.config.height = height
        self.strategy_events[-1].update(kind='bypass_forward_capture',
            external_route='bypass', observed_obstacle_height_m=height,
            planning_floor_clearance_m=self.config.clearance)
        path = Path(self.config.out) / 'route_replanning.jsonl'
        lines = path.read_text().splitlines()
        lines[-1] = json.dumps(self.strategy_events[-1])
        path.write_text('\n'.join(lines) + '\n')
        return value

    def update(self, est, state, clock, **kwargs):
        if (getattr(self, 'original_route', None) == 'bypass'
                and not getattr(self, 'forward_handoff', False) and self.plan is not None):
            padding = _dynamic_padding(self.config)
            ready = handoff_ready(est, self.soles, self.config.obstacle_y_max,
                padding, self.plan.omega, self.plan_clock - self.plan.ends[3])
            self.handoff_since = (clock if getattr(self, 'handoff_since', None) is None else self.handoff_since) if ready else None
            if self.handoff_since is not None and clock - self.handoff_since >= .25:
                self.forward_handoff = True
                self.log_transition(event='bypass_lateral_to_crouch', clock=clock,
                    side_padding_m=padding, observed_com=est['com_position'].tolist(),
                    observed_velocity=est['com_velocity'].tolist(),
                    original_route='bypass', physics_reinitialized=False)
                self.stage += 1
                self.plan = self.landing = self.terminal = self.ready_since = None
                self.plan_clock = self.gate_wait = 0.
                self.gate_passed.clear()
                self.gate_fault = False
                self.transfer_velocity_integral[:] = 0.
                self.selected_route = 'cross'
                # Enter preparation directly. The parent recovery loop assumes
                # prepare creates a plan, whereas crouching intentionally waits.
                self.prepare(est)
            elif ready:
                # The parent dwell clock must not start a new forward cycle
                # before this handoff's own measured quarter-second dwell.
                self.ready_since = None
        # A handoff may remove the old plan within this callback.
        kwargs['active'] = self.plan is not None
        return super().update(est, state, clock, **kwargs)


def action_vector(*args, **kwargs):
    action = ORIGINAL_ACTION(*args, **kwargs)
    if action[22] == 8.:
        action[22] = 9.
    return action


def main():
    posture.PostureTransitionTasks = LateralCaptureBypass
    posture.action_vector = action_vector
    posture.FAMILY = 'lateral_crouch_forward_capture_v1'
    posture.SCHEMA = 'lateral_crouch_capture_feedback24_v11'
    out = Path(sys.argv[sys.argv.index('--out') + 1])
    try:
        posture.main()
    finally:
        path = out / 'result.json'
        if path.exists():
            r = relocate_recorded_paths(json.loads(path.read_text()))
            events = r.get('strategy', {}).get('events', [])
            bypass = bool(events and events[0]['kind'] == 'lateral')
            if bypass:
                verified = r.get('detour_route_audit', {}).get('horizontal_detour_verified', False)
                if r['success'] and not verified:
                    r.update(success=False, outcome='detour_route_not_satisfied')
                r['strategy'].update(type='bypass', qualified_bypass=bool(r['success'] and verified))
            r['strategy'].update(lateral_then_crouch_then_forward=True,
                original_physical_guards_unchanged=True, matched_learned_model_available=False)
            source = Path(__file__)
            r['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (out / 'source_snapshot' / source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(r, indent=2) + '\n')


if __name__ == '__main__':
    main()
