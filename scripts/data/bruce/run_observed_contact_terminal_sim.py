"""Opt-in terminal task injection for local MuJoCo experiments only."""
import hashlib
import json
import runpy
import sys
from pathlib import Path
import numpy as np
from native_crossing_tasks import NativeCrossingTasks
from native_crossing_feedback import corrected_com_velocity
from observed_contact_terminal import ObservedContactTerminal


def main():
    arguments = sys.argv
    out = Path(arguments[arguments.index('--out')+1])
    instances = []
    original = NativeCrossingTasks.update

    def update(self, est, state, clock, *args, **kwargs):
        command = original(self, est, state, clock, *args, **kwargs)
        if (self.plan is None or self.terminal is None
                or int(command['phase'][0]) != 0):
            return command
        if self.config.tracking_law != 'legacy' or self.config.feedback != 1.:
            raise ValueError('Experiment requires unchanged native DS gains and feedback=1')
        if not hasattr(self, '_observed_terminal'):
            self._observed_terminal = ObservedContactTerminal(
                self.plan.omega, float(self.plan.com0[2]), self.config.stand_forward)
            instances.append(self._observed_terminal)
        c, v, a = self._observed_terminal.sample(clock, est, self.reference_origin)
        ref = (4, c, v, a)
        velocity, correction = corrected_com_velocity(
            ref, est['com_position']-self.reference_origin, 0, est['body_rot_matrix'])
        command['com_position'] = c+self.reference_origin
        command['com_velocity'] = velocity
        self.last_correction = correction
        return command

    paths = [Path(__file__), Path(__file__).with_name('observed_contact_terminal.py')]
    sources = {p: p.read_bytes() for p in paths}
    NativeCrossingTasks.update = update
    try:
        runpy.run_path(str(Path(__file__).with_name('run_late_strategy_sim.py')), run_name='__main__')
    finally:
        NativeCrossingTasks.update = original
        if instances:
            np.savez_compressed(out/'observed_terminal_diagnostics.npz',
                                rows=np.asarray([r for instance in instances for r in instance.diagnostics]))
        if (out/'result.json').exists():
            path = out/'result.json'; result = json.loads(path.read_text())
            result['experimental_terminal'] = dict(
                name='observed_active_toe_heel_dcm', default_promoted=False,
                measured_contacts_only=True, physics_truth_used=False,
                records=sum(len(x.diagnostics) for x in instances))
            for p, data in sources.items():
                result['source_sha256'][str(p)] = hashlib.sha256(data).hexdigest()
                (out/'source_snapshot'/p.name).write_bytes(data)
            path.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
