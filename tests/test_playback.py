"""Timing contracts independent of the test machine's speed."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
from types import SimpleNamespace
import numpy as np
import pytest
from scara import gui
from scara.simulation import Simulation, Settings
from scara.trajectory import Trajectory


@pytest.fixture
def playback(monkeypatch):
    app = gui.W.QApplication.instance() or gui.W.QApplication([])
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(gui, 'time', SimpleNamespace(perf_counter=lambda: clock.now))
    tr = Trajectory([[0, 20, 60], [.25, 21, 60], [.5, 20, 60]])
    w = gui.Window(Settings(trajectory=tr))
    w.timer.stop()
    w.show()
    app.processEvents()
    yield w, clock
    w.close()
    w.deleteLater()
    app.processEvents()


def test_speed_switch_after_repeats_keeps_controller_samples(playback):
    w, clock = playback
    w.toggle()
    expected = 0.
    for rate in (1., 1., 2., 4., .5, .25, .1):
        w.speed.setCurrentIndex(w.speed.findData(rate))
        # Advance the wall clock in exact 1/8 s increments.
        for _ in range(8):
            clock.now += .125
            w.tick()
        expected += rate
        assert w.sim.t == pytest.approx(expected)
        assert w.actual_rate == pytest.approx(rate)
        assert f'{rate:.2f}×' in w.rate_label.text()
    times = np.array([row['t_s'] for row in w.sim.history])
    np.testing.assert_allclose(np.diff(times), w.sim.settings.control_dt)
    assert len(times) == round(expected/.01)+1
    w.toggle()
    clock.now += 20
    w.tick()
    assert w.sim.t == pytest.approx(expected)
    assert w.actual_rate is None
    w.toggle()
    clock.now += .125
    w.tick()
    assert w.sim.t == pytest.approx(expected+.01)


def test_overload_and_rate_change(playback, monkeypatch):
    w, clock = playback
    # Simulate a slow host. Each control sample consumes the entire callback allowance.
    step = w.safe_step
    def slow_step():
        clock.now += .03
        return step()
    monkeypatch.setattr(w, 'safe_step', slow_step)
    w.toggle()
    for _ in range(25):
        clock.now += .02
        w.tick()
    assert w.actual_rate < .3
    assert w.budget > .1
    assert 'медленнее' in w.live_note.text()
    w.speed.setCurrentIndex(w.speed.findData(.1))
    assert w.actual_rate is None and w.budget == 0
    before = w.sim.t
    clock.now += .05
    w.tick()
    assert w.sim.t == before
    w.reset()
    assert w.running and w.sim.t == 0 and w.budget == 0


def test_preview_preserves_spikes_and_gaps():
    ts = np.arange(20001)
    y = np.zeros(len(ts))
    y[90], y[91], y[200] = 100, -20, np.nan
    x, preview = gui.display_samples(ts, y)
    assert len(x) < 900 and np.all(np.diff(x) >= 0)
    assert x[0] == 0 and x[-1] == ts[-1]
    assert np.isnan(preview).any() and np.nanmin(preview) == -20 and np.nanmax(preview) == 100
    np.testing.assert_equal(y[x], preview)


def test_visible_tab_refreshes_while_paused(playback):
    w, _ = playback
    w.sim.run(.15)
    w.render()
    w.plots.setCurrentIndex(1)
    x, u = w.curves['u_V', 1][0].getData()
    assert x[-1] == pytest.approx(.15)
    assert u[-1] == w.sim.history[-1]['u_V_1']


@pytest.mark.parametrize('mode,independent,ref', [
    ('pid', True, 'trajectory'), ('pid', False, 'fixed'),
    ('voltage', False, 'trajectory'), ('torque', False, 'fixed')])
def test_fast_equations_match_matrix_equations(mode, independent, ref):
    s = Settings(mode=mode, independent_pid=independent, linear_reference=ref)
    s.robot.l2 = .37
    s.motors.n = [15., 28.]
    sim = Simulation(s)
    sim.command = np.array([1., -2.])
    sim.linear_command = np.array([2., 3.])
    rng = np.random.default_rng(42)
    for t in (0., .6, 8.6, 24.9):
        y = rng.normal(size=12)
        q, v, i, ql, vl, il = y.reshape(6, 2)
        qr, vr, ar = sim.linear_reference(t)
        model = sim.model
        M, D, K = model.linearize(qr, vr, ar)
        mr = model.inverse(qr, vr, ar)
        m, gain, J, b = sim._actuator()
        if mode == 'torque':
            J = b = np.zeros(2)
            tau = taul = sim.command
            di = dil = np.zeros(2)
        else:
            tau, taul = gain*i, gain*il
            ul = sim.linear_command if mode == 'pid' and independent else sim.command
            di = (sim.command-m['R']*i-m['n']*m['ke']*v)/m['L']
            dil = (ul-m['R']*il-m['n']*m['ke']*vl)/m['L']
        a = np.linalg.solve(model.mass(q)+np.diag(J), tau-model.B(q, v)@v-model.gravity(q)-b*v)
        al = ar+np.linalg.solve(M+np.diag(J), taul-mr-J*ar-b*vl-D@(vl-vr)-K@(ql-qr))
        np.testing.assert_allclose(sim.rhs(t, y), np.r_[v, a, di, vl, al, dil], rtol=1e-12, atol=1e-11)
