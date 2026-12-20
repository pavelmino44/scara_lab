import copy
import json
import numpy as np
import pytest
from scara.model import Dynamics, Robot
from scara.trajectory import Trajectory
from scara.simulation import Settings, Simulation


@pytest.mark.parametrize('elbow', ['positive', 'negative'])
@pytest.mark.parametrize('lengths', [(.5, .5), (.7, .3)])
def test_inverse_kinematics_round_trip(elbow, lengths):
    model = Dynamics(Robot(l1=lengths[0], l2=lengths[1]))
    rng = np.random.default_rng(42)
    for _ in range(50):
        q = rng.uniform([-np.pi, -model.p.q2_limit], [np.pi, model.p.q2_limit])
        xy = model.forward(q)[-1]
        recovered = model.inverse_kinematics(xy, elbow)
        assert np.allclose(model.forward(recovered)[-1], xy, atol=1e-12)
        assert recovered[1] >= 0 if elbow == 'positive' else recovered[1] <= 0


@pytest.mark.parametrize('xy', [(1.1, 0), (0, 0), (float('nan'), 0)])
def test_unreachable_and_invalid_points(xy):
    model = Dynamics(Robot(l1=.7, l2=.3))
    with pytest.raises(ValueError):
        model.inverse_kinematics(xy)


@pytest.mark.parametrize('elbow', ['positive', 'negative'])
def test_folded_origin_and_stretched_boundary(elbow):
    model = Dynamics()
    with pytest.raises(ValueError, match='недостижима'):
        model.inverse_kinematics([0, 0], elbow, [.7, 0])
    q = model.inverse_kinematics([model.p.inner_radius, 0], elbow, [.7, 20.])
    assert abs(q[1]) == pytest.approx(model.p.q2_limit)
    assert np.allclose(model.forward(q)[-1], [model.p.inner_radius, 0], atol=1e-14)
    q = model.inverse_kinematics([1, 0], elbow)
    assert np.allclose(q, 0)


def cartesian_settings():
    s = Settings()
    s.trajectory = Trajectory([[0, .65, .25], [2, .45, .5], [4, .3, .3],
                               [6, .65, .25], [8, .65, .25]],
                              'quintic', True, 'cartesian', 'positive')
    s.validate()
    return s


def test_cartesian_nodes_and_joint_derivatives():
    s = cartesian_settings()
    model, tr = Dynamics(s.robot), s.trajectory
    for t, x, y in tr.points:
        q, v, a = tr.sample(t)
        assert np.allclose(model.forward(q)[-1], [x, y], atol=1e-12)
        assert np.allclose(v, 0)
        assert np.allclose(a, 0)
    t, h = .7, 1e-5
    q, v, a = tr.sample(t)
    assert np.allclose(v, (tr.sample(t+h)[0]-tr.sample(t-h)[0])/(2*h), atol=1e-8)
    assert np.allclose(a, (tr.sample(t+h)[1]-tr.sample(t-h)[1])/(2*h), atol=1e-8)


def test_angular_unwrap_and_continuous_winding_loop():
    s = Settings()
    s.trajectory = Trajectory([[0, .6, 0], [1, 0, .6], [2, -.6, 0],
                               [3, 0, -.6], [4, .6, 0]], 'quintic', True, 'cartesian')
    s.validate()
    tr = s.trajectory
    assert np.max(np.abs(np.diff(tr._q[:, 0]))) < np.pi
    assert tr.sample(4)[0][0]-tr.sample(0)[0][0] == pytest.approx(2*np.pi)
    assert np.allclose(tr.sample(4-1e-6)[0], tr.sample(4+1e-6)[0], atol=1e-9)
    assert tr.sample(8)[0][0]-tr.sample(0)[0][0] == pytest.approx(4*np.pi)
    joint = Trajectory(tr.joint_points(), 'quintic', True)
    assert np.allclose(joint.sample(5.2)[0], tr.sample(5.2)[0])


def test_length_changes_recompute_angles_and_reject_atomically():
    sim = Simulation(cartesian_settings())
    old_angles = sim.settings.trajectory._q.copy()
    updated = copy.deepcopy(sim.settings)
    updated.robot.l1 = updated.robot.l2 = .6
    sim.apply_settings(updated)
    assert not np.allclose(sim.settings.trajectory._q, old_angles)
    for (_, x, y), q in zip(sim.settings.trajectory.points, sim.settings.trajectory._q):
        assert np.allclose(sim.model.forward(q)[-1], [x, y])
    old_state, old_settings = sim.state.copy(), sim.settings.to_dict()
    bad = copy.deepcopy(sim.settings)
    bad.robot.l1 = bad.robot.l2 = .1
    with pytest.raises(ValueError, match='строка 1'):
        sim.apply_settings(bad)
    assert sim.settings.to_dict() == old_settings
    assert np.array_equal(sim.state, old_state)


def test_cartesian_serialization_export_and_closed_loop(tmp_path):
    s = cartesian_settings()
    sim = Simulation(Settings.from_dict(s.to_dict()))
    assert max(sim.run(8)['rmse_deg']) < .5
    sim.export(tmp_path)
    saved = Settings.from_dict(json.loads((tmp_path/'settings.json').read_text()))
    assert saved.trajectory.coordinate_space == 'cartesian'
    assert saved.trajectory.points == s.trajectory.points
    assert np.allclose(saved.trajectory._q, s.trajectory._q)
    joints = np.loadtxt(tmp_path/'cyclogram_joints.csv', delimiter=',', skiprows=1)
    inputs = np.loadtxt(tmp_path/'cyclogram_input.csv', delimiter=',', skiprows=1)
    for q, xy in zip(joints[:, 1:], inputs[:, 1:]):
        assert np.allclose(sim.model.forward(np.deg2rad(q))[-1], xy, atol=1e-12)


def test_cartesian_larger_geometry_not_rejected_before_binding():
    tr = Trajectory([[0, 1.5, 0], [1, 1.5, .2]], loop=False, coordinate_space='cartesian')
    s = Settings(robot=Robot(l1=1., l2=1.), trajectory=tr)
    s.validate()
    assert np.all(np.isfinite(s.trajectory.sample(.4)[0]))
