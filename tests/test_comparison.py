import copy
import numpy as np
from scara.simulation import Simulation, Settings


def test_two_cycles_no_sync_or_divergence():
    s = Simulation()
    s.run(16)
    assert s.linear_valid and len(s.events) == 1
    for j in (1, 2):
        assert max(abs(r[f'q_rad_{j}']-r[f'q_linear_rad_{j}']) for r in s.history) < np.deg2rad(.1)


def test_separate_feedback_and_sync():
    s = Simulation()
    s.state[6] += .01
    s.control(.01)
    assert s.linear_command[0] < s.command[0]
    s.sync_linear()
    assert s.pid is not s.linear_pid
    s.control(.01)
    np.testing.assert_array_equal(s.command, s.linear_command)
    assert Settings.from_dict({}).independent_pid


def test_common_voltage_stops_only_linear_model():
    s = Simulation(Settings(independent_pid=False))
    s.state[6] += .53
    s.step()
    np.testing.assert_array_equal(s.command, s.linear_command)
    assert not s.linear_valid and np.isnan(s.history[-1]['q_linear_rad_1'])
    s.step()
    assert s.t == .02
    s.sync_linear()
    s.step()
    assert s.linear_valid


def test_mode_switch_and_gain_edit():
    s = Simulation()
    s.run(.1)
    cfg = copy.deepcopy(s.settings)
    cfg.pid.kp[0] += 1
    previous = s.pid.integral.copy()
    s.apply_settings(cfg)
    np.testing.assert_array_equal(s.pid.integral, previous)
    assert np.any(s.state[4:6])
    cfg.mode = 'torque'
    s.apply_settings(cfg)
    s.step()
    cfg.mode = 'pid'
    s.apply_settings(cfg)
    assert not np.any(s.state[[4,5,10,11]])
