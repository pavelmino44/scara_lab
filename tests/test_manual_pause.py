"""Regression tests for the separate experiment and cyclogram clocks."""
from copy import deepcopy
import json
import numpy as np
import pytest
from scara.model import Robot
from scara.simulation import Settings, Simulation
from scara.trajectory import Trajectory


def switch(sim, mode, **kwargs):
    settings = deepcopy(sim.settings)
    settings.mode = mode
    for name, value in kwargs.items():
        setattr(settings, name, value)
    sim.apply_settings(settings)


@pytest.mark.parametrize('mode', ['voltage', 'torque'])
def test_horizontal_rest_with_moving_cycle(mode):
    tr = Trajectory([[0, -.2, .6], [4, .4, .6], [8, .4, 0], [12, -.2, 0], [16, -.2, .6]],
                    coordinate_space='cartesian')
    sim = Simulation(Settings(robot=Robot(plane='horizontal', l2=.4), trajectory=tr))
    start = sim.state.copy()
    switch(sim, mode)
    sim.run(.8)
    np.testing.assert_array_equal(sim.state, start)
    assert sim.t == pytest.approx(.8) and sim.trajectory_time(sim.t) == 0.
    assert sim.linear_valid
    for row in sim.history:
        for j in (1, 2):
            assert row[f'tau_linear_Nm_{j}'] == 0.
            if mode == 'voltage':
                assert row[f'i_linear_A_{j}'] == 0.


@pytest.mark.parametrize('reference', ['trajectory', 'fixed'])
def test_manual_pose_is_distinct_from_paused_setpoint_and_resumes(reference, tmp_path):
    sim = Simulation(Settings(linear_reference=reference, linear_q_deg=[11.234, 72.4],
                              initial_offset_deg=[3., -2.], independent_pid=False))
    sim.run(.15)
    pose = sim.state[:2].copy()
    phase = sim.t
    target = sim.reference(sim.t)
    prior = sim.linear_reference(sim.t)
    assert not np.allclose(pose, target[0])
    assert np.linalg.norm(target[1]) > 0
    switch(sim, 'voltage', manual=[1., 0.])
    sim.run(.06)
    switch(sim, 'torque', manual=[.4, .1])
    sim.run(.06)
    assert not np.allclose(sim.state[:2], pose)
    np.testing.assert_array_equal(sim.linear_reference(sim.t), [pose, [0., 0.], [0., 0.]])
    np.testing.assert_array_equal(sim.reference(sim.t), [target[0], [0., 0.], [0., 0.]])
    assert sim.trajectory_time(sim.t) == phase
    sim.export(tmp_path)
    events = json.loads((tmp_path/'events.json').read_text())
    assert events['trajectory_paused'] and events['trajectory_time_s'] == phase
    matrices = json.loads((tmp_path/'linearization.json').read_text())
    np.testing.assert_array_equal(matrices['q_ref_rad'], pose)
    assert matrices['v_ref_rad_s'] == matrices['a_ref_rad_s2'] == [0., 0.]
    assert json.loads((tmp_path/'settings.json').read_text())['linear_reference'] == reference
    switch(sim, 'pid')
    assert sim.settings.linear_q_deg == [11.234, 72.4]
    assert not sim.settings.independent_pid
    np.testing.assert_allclose(sim.reference(sim.t), target)
    np.testing.assert_allclose(sim.linear_reference(sim.t), prior)
    sim.step()
    assert sim.trajectory_time(sim.t) == pytest.approx(phase+.01)


def test_manual_start_reset_and_explicit_new_cycle():
    sim = Simulation(Settings(mode='voltage', initial_offset_deg=[5., -4.]))
    sim.run(.08)
    sim.reset()
    np.testing.assert_allclose(np.rad2deg(sim.fixed_pose), [25., 56.])
    assert sim.trajectory_time(sim.t) == 0
    sim.run(.07)
    settings = deepcopy(sim.settings)
    settings.mode = 'pid'
    settings.trajectory = Trajectory([[0., 30., 5.], [1., 35., 7.]], loop=False)
    sim.apply_settings(settings, restart_trajectory=True)
    assert sim.trajectory_time(sim.t) == 0 and sim.fixed_pose is None
    np.testing.assert_allclose(np.rad2deg(sim.reference(sim.t)[0]), [30., 5.])


def test_resume_preserves_full_turns():
    sim = Simulation(Settings(trajectory=Trajectory([[0, 0, 30], [2, 360, 30]])))
    sim.run(2.12)
    target = sim.reference(sim.t)
    assert target[0][0] > 2*np.pi
    switch(sim, 'voltage')
    sim.run(.04)
    switch(sim, 'pid')
    np.testing.assert_allclose(sim.reference(sim.t), target)
