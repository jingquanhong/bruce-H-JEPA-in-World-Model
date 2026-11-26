"""Small regression checks for data integrity and actuator constraints."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from train_crossing_verified import timeout_bootstrap
from qualification import BEAR_TO_JOINT_RIGHT, BEAR_TO_JOINT_LEFT
from crossing_verified_env import crossed_full_feet


def main(run):
    r = torch.tensor([1., 1., 1.])
    v = torch.tensor([10., 10., 10.])
    result = timeout_bootstrap(r, v, torch.tensor([True, False, False]),
                              torch.tensor([False, True, False]), .9)
    assert torch.equal(result, torch.tensor([1., 10., 1.]))
    # A numerically failed terminal state must not poison unrelated PPO samples.
    result = timeout_bootstrap(torch.tensor([1.]), torch.tensor([float('nan')]),
                               torch.tensor([True]), torch.tensor([False]), .9)
    assert torch.equal(result, torch.tensor([1.]))
    # A base beyond the box does not certify that the trailing heel cleared it.
    bounds = torch.tensor([[[.19, 0., 0.], [.17, 0., 0.]],
                           [[.19, 0., 0.], [.20, 0., 0.]]])
    base = torch.tensor([[.3, 0., .4], [.3, 0., .4]])
    assert torch.equal(crossed_full_feet(bounds, base, .18), torch.tensor([False, True]))
    files = sorted((run / 'traces').glob('*.h5'))
    assert files
    # Check each stored transition, including terminal qpos and command limits.
    count = 0
    terminal_count = 0
    for path in files:
        with h5py.File(path) as h:
            for key in ('qpos', 'next_qpos', 'qvel', 'action', 'reward', 'reward_components', 'torque'):
                assert np.isfinite(h[key][:]).all(), (path, key)
            tau = h['torque'][:]
            motor = np.concatenate((tau[..., :5] @ BEAR_TO_JOINT_RIGHT,
                                    tau[..., 5:] @ BEAR_TO_JOINT_LEFT), -1) / .35
            assert np.abs(motor).max() < 29.89 + .001
            assert np.abs(tau).max() <= 10.501
            assert np.abs(h['root_control_force'][:]).max() < 1e-7
            if 'motor_torque_substeps' in h:
                motor_tau=h['motor_torque_substeps'][:]
                assert motor_tau.shape[-2:] == (4,10)
                assert np.isfinite(motor_tau).all()
                assert np.all(np.abs(motor_tau) <= h['motor_envelope_substeps'][:]+1e-4)
                assert np.allclose(motor_tau[:,:,-1]/.35,motor,atol=1e-4)
                if 'motor_command_velocity' in h:
                    command_v=h['motor_command_velocity'][:]
                    assert np.max(np.abs(command_v)) <= 4.001
                    same_episode=h['episode_id'][1:]==h['episode_id'][:-1]
                    if same_episode.any():
                        assert np.max(np.abs(np.diff(command_v,axis=0)[same_episode]/.02)) <= 5.02
                from koala_actuator import PROFILE
                assert h['motor_dose_proxy'][:].max() <= PROFILE['squared_torque_budget_Nm2_s']+.01
            assert np.allclose(h['reward'][:], h['reward_components'][:].sum(-1), atol=1e-5)
            done = h['terminated'][:] | h['truncated'][:]
            # For nonterminal transitions, next qpos must be the next input state.
            if len(done) > 1:
                assert np.allclose(h['next_qpos'][:-1][~done[:-1]],
                                   h['qpos'][1:][~done[:-1]], atol=1e-6)
            count += int(np.prod(h['reward'].shape))
            terminal_count += int(done.sum())
    print(json.dumps(dict(passed=True, transitions=count, terminal_transitions=terminal_count,
                          checks=['finite_data', 'motor_differential_current', 'zero_root_actuation',
                                  'reward_sum', 'terminal_bootstrap', 'state_continuity'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    main(p.parse_args().run)
