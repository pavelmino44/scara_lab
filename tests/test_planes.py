import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from scara.simulation import Simulation, Settings
from scara.model import Robot, Dynamics


def test_horizontal_dynamics():
    d = Dynamics(Robot(l1=.7, l2=.4, plane='horizontal'))
    zero = Dynamics(Robot(l1=.7, l2=.4, g=0))
    q, v, a = np.array([.3,.8]), np.array([.5,-.4]), np.array([1.,-.1])
    np.testing.assert_array_equal(d.gravity(q), [0,0])
    np.testing.assert_allclose(d.inverse(q,v,a),zero.inverse(q,v,a))
    np.testing.assert_allclose(d.linearize(q,v,a),zero.linearize(q,v,a))
    np.testing.assert_allclose(d.linearize(q,v*0,a*0)[2],np.zeros((2,2)))
    assert d.energy(q,v*0) == 0
    assert Settings.from_dict({'robot': {'g': 5}}).robot.plane == 'vertical'
    with pytest.raises(ValueError):
        Dynamics(Robot(plane='wrong'))


def test_free_motion():
    sim = Simulation(Settings(robot=Robot(plane='horizontal'),mode='torque'))
    start = sim.state.copy()
    sim.run(.3)
    # A moving Taylor reference need not preserve equilibria away from it.
    np.testing.assert_allclose(sim.state[:6], start[:6], atol=1e-12)
    fixed = Simulation(Settings(robot=Robot(plane='horizontal'), mode='torque',
                                linear_reference='fixed'))
    fixed.run(.3)
    np.testing.assert_allclose(fixed.state, start, atol=1e-12)
    falling = Simulation(Settings(mode='torque'))
    falling.run(.3)
    assert np.linalg.norm(falling.state[:2]-start[:2]) > .1


def test_plane_switch():
    from scara.gui import Window, W
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    w.timer.stop()
    w.params['robot.g'].setValue(3.71)
    w.sim.run(.05)
    original, t = w.sim.state.copy(), w.sim.t
    w.plane.setCurrentIndex(1)
    np.testing.assert_array_equal(original,w.sim.state)
    assert w.sim.t == t
    assert not w.params['robot.g'].isEnabled()
    cfg = Settings.from_dict(w.sim.settings.to_dict())
    assert cfg.robot.plane == 'horizontal' and cfg.robot.g == 3.71
    w.sim.step()
    assert w.sim.history[-1]['horizontal'] == 1
    assert w.sim.history[-1]['g_in_plane_m_s2'] == 0
    w.plane.setCurrentIndex(0)
    assert w.sim.settings.robot.in_plane_g == 3.71
    assert w.params['robot.g'].isEnabled()
    w.close()
    app.processEvents()
