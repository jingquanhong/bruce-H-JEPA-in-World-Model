"""Conservative forward increments after full lateral clearance of the beam."""

from tools.project_paths import relocate as relocate_recorded_paths
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import bruce_planar_handoff_detour as planar


class ShortForwardDetour(planar.PlanarCaptureDetour):
    def prepare(self, est, **kwargs):
        base = planar.recovery.base
        feet = base.anchors_from_est(est)
        center = feet[:, :2].mean(0)
        if not hasattr(self, 'route_height'):
            self.route_height = float(est['com_position'][2])
            self.near_x = feet[:, 0].copy()
            self.route_y = float(self.config.obstacle_y_max) + max(abs(v[:, 1]).max() for v in self.soles) + .065 + .025
            # Existing 7.5 cm landing margin still clears the entire physical
            # sole. Drop only the extra 4.5 cm beyond that configured margin.
            self.route_x = self.config.near + self.config.depth + self.config.margin
        bounds = [vertices @ est[side + '_foot_rot_matrix'].T + feet[i]
                  for i, (side, vertices) in enumerate(zip(('right', 'left'), self.soles))]
        clear = min(b[:, 1].min() for b in bounds) > self.config.obstacle_y_max + .015
        targets = feet.copy()
        if not clear:
            step = min(.04, max(.015, self.route_y - center[1]))
            targets[:, 1] = center[1] + step + [-.065, .065]
            targets[:, 0] = self.near_x
        else:
            step = float(getattr(self.config, 'forward_increment_m', .04))
            if not .02 <= step <= .05:
                raise ValueError('Short forward increment must be in 2..5 cm')
            targets[:, 0] = np.minimum(feet[:, 0] + step, self.route_x)
            targets[:, 1] = center[1] + [-.065, .065]
            self.done = bool((targets[:, 0] >= self.route_x - 1e-8).all())
        self.baseplan['com_position'] = est['com_position'].copy()
        self.baseplan['com_position'][2] = self.route_height
        self.baseplan['com_velocity'] = np.zeros(3)
        base.NativeCrossingTasks.prepare(self, est, landing_targets_world=targets,
            local_origin_xy=True, obstacle_height=0., enable_landing=False)
        self.plan.launch_margin = float(getattr(self.config, 'capture_launch_margin', .04))
        self.plan.planar_forward_capture = bool(clear)
        self.plan.forward_capture_margin = float(getattr(self.config, 'forward_capture_margin', .02))
        planar.FORWARD_ACTIVE = bool(clear)
        self.recovery = None
        self.strategy_events.append(dict(stage=self.stage, clock=float(est['time_stamp'][0])-.6,
            kind='forward' if clear else 'lateral', estimated_center=center.tolist(), footholds=targets.tolist(),
            observed_y_max=float(self.config.obstacle_y_max), route_height=self.route_height,
            route_x=self.route_x, route_y=self.route_y, whole_soles_clear_observed_side=bool(clear),
            footholds_fixed_during_swing=True, highlevel_worldmodel_used=False,
            forward_increment_m=float(getattr(self.config, 'forward_increment_m', .04))))
        with (Path(self.config.out)/'route_replanning.jsonl').open('a') as f:
            f.write(json.dumps(self.strategy_events[-1])+'\n')


if __name__ == '__main__':
    original = planar.PlanarCaptureDetour
    planar.PlanarCaptureDetour = ShortForwardDetour
    out = Path(sys.argv[sys.argv.index('--out')+1])
    try:
        planar.main()
    finally:
        planar.PlanarCaptureDetour = original
        path = out/'result.json'
        if path.exists():
            value = relocate_recorded_paths(json.loads(path.read_text()))
            source = Path(__file__)
            value['strategy']['short_forward_increment_m'] = .04
            value['source_sha256'][str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
            (out/'source_snapshot'/source.name).write_bytes(source.read_bytes())
            path.write_text(json.dumps(value, indent=2)+'\n')
