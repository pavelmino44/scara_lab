"""Joint travel, contact mechanics and rejection of invalid input."""
from copy import deepcopy
import numpy as np
import pytest
from scara.model import Robot
from scara.simulation import Settings, Simulation
from scara.trajectory import Trajectory


@pytest.mark.parametrize('mode', ['voltage', 'torque', 'pid'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_stop_both_models_and_release(mode, sign):
    robot = Robot(plane='horizontal', q2_limit_deg=90)
    tr = Trajectory([[0, 15, 85*sign], [.02, 15, 90*sign], [2, 15, 90*sign]], 'step', False)
    s = Settings(robot=robot, trajectory=tr, mode=mode, manual=[0, sign*2])
    s.pid.kp[1], s.pid.kd[1] = 500, 0  # force an overshoot at the step
    sim = Simulation(s)
    sim.run(.3)
    assert sim.linear_valid
    for row in sim.history:
        assert max(abs(row[k]) for k in ('q_rad_2', 'q_linear_rad_2')) <= np.pi/2
    assert {e['linear'] for e in sim.events if e['kind'] == 'q2_stop'} == {False, True}
    assert sim.history[-1]['q2_at_limit'] == 1
    assert np.all(sim.state[[1, 7]] == sign*np.pi/2)
    assert np.all(sim.state[[3, 9]] == 0.)
    if mode == 'pid':
        s.trajectory = Trajectory([[0, 15, 80*sign], [1, 15, 80*sign]])
    else:
        s.manual[1] *= -1
    sim.apply_settings(s, restart_trajectory=True)
    sim.run(.06)
    assert np.all(np.abs(sim.state[[1, 7]]) < np.pi/2)
    assert sim.history[-1]['q2_at_limit'] == 0


def test_impact_conserves_free_momentum_and_dissipates_kinetic_energy():
    sim = Simulation(Settings(robot=Robot(plane='horizontal'), mode='torque', linear_enabled=False))
    sim.state[1] = sim.settings.robot.q2_limit - .0002
    sim.state[2:4] = [.4, 1.]
    def momentum():
        return (sim.model.mass(sim.state[:2]) @ sim.state[2:4])[0]
    before = momentum()
    energy = sim.model.energy(sim.state[:2], sim.state[2:4])
    sim.step(.0003)
    assert sim.state[3] == 0.
    assert momentum() == pytest.approx(before, abs=1e-5)
    assert sim.model.energy(sim.state[:2], sim.state[2:4]) < energy


def test_trajectory_rejection_and_atomic_limit_update():
    for value in (0, 180, -10, np.nan, True):
        with pytest.raises(ValueError, match='Предел'):
            Robot(q2_limit_deg=value).validate()
    with pytest.raises(ValueError, match='строка 2'):
        Simulation(Settings(trajectory=Trajectory([[0, 0, 0], [1, 0, 360]])))
    with pytest.raises(ValueError, match='строка 2'):
        Simulation(Settings(trajectory=Trajectory([[0, .8, 0], [1, .1, 0]], loop=False,
                                                   coordinate_space='cartesian')))
    with pytest.raises(ValueError, match='Начальная'):
        Simulation(Settings(initial_offset_deg=[0, 106]))
    with pytest.raises(ValueError, match='опора'):
        Simulation(Settings(linear_reference='fixed', linear_q_deg=[0, -166]))
    sim = Simulation(Settings(mode='voltage', manual=[0, 6], robot=Robot(plane='horizontal')))
    sim.run(.4)
    state = sim.state.copy()
    new = deepcopy(sim.settings)
    new.robot.q2_limit_deg = 65.
    with pytest.raises(ValueError, match='Текущая поза'):
        sim.apply_settings(new)
    np.testing.assert_array_equal(sim.state, state)
    assert sim.settings.robot.q2_limit_deg == 165.
