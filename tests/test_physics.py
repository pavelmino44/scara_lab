"""Independent numerical/physical checks, not GUI implementation tests."""
import copy
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scara.model import Dynamics, Robot
from scara.simulation import Settings, Simulation
from scara.trajectory import Trajectory


def jacobian(f, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    E = np.eye(len(x))*h
    return np.column_stack([(f(x+e)-f(x-e))/(2*h) for e in E])


def test_equal_length_matches_pdf():
    p = Robot(m1=1.3, m2=.9, l1=.6, l2=.6)
    d = Dynamics(p)
    q, v = np.array([.3, .7]), np.array([.4, -.6])
    m1, m2, l, g = p.m1, p.m2, p.l1, p.g
    a1 = m1*l*l/3+4*m2*l*l/3
    a2, a3, a4 = m2*l*l, m2*l*l/3, m2*l*l/2
    assert np.allclose(d.mass(q), [[a1+a2*np.cos(q[1]), a3+a4*np.cos(q[1])],
                                  [a3+a4*np.cos(q[1]), a3]])
    assert np.allclose(d.coriolis(q, v), m2*l*l*np.sin(q[1])*
                       np.array([-v[0]*v[1]-.5*v[1]**2, .5*v[0]**2]))
    c1, c2 = (m1/2+m2)*g*l, m2*g*l/2
    assert np.allclose(d.gravity(q), [c1*np.cos(q[0])+c2*np.cos(q.sum()), c2*np.cos(q.sum())])


@pytest.mark.parametrize('unequal', [False, True])
def test_analytic_linearization_is_jacobian(unequal):
    d = Dynamics(Robot(l2=.8 if unequal else .5))
    q, v, a = np.array([.6, -.8]), np.array([1.2, -.4]), np.array([-.7, .9])
    A1, A2, A3 = d.linearize(q, v, a)
    assert np.allclose(A1, jacobian(lambda z: d.inverse(q, v, z), a), atol=1e-8)
    assert np.allclose(A2, jacobian(lambda z: d.inverse(q, z, a), v), atol=1e-8)
    assert np.allclose(A3, jacobian(lambda z: d.inverse(z, v, a), q), atol=1e-8)


def test_energy_identity_and_positive_inertia():
    rng = np.random.default_rng(42)
    d = Dynamics(Robot(l1=.7, l2=.4, m1=2, m2=.8))
    for _ in range(25):
        q, v = rng.normal(size=(2, 2))
        assert np.linalg.eigvalsh(d.mass(q)).min() > 0
        h = 1e-6
        Mdot = (d.mass(q+h*v)-d.mass(q-h*v))/(2*h)
        # v^T (Mdot - 2B) v = 0 for an energy-consistent manipulator.
        assert abs(v @ (Mdot-2*d.B(q, v)) @ v) < 1e-8
        gradV = jacobian(lambda z: np.array([d.energy(z, np.zeros(2))]), q)[0]
        assert np.allclose(gradV, d.gravity(q), atol=1e-8)


def test_unforced_mechanical_energy_conservation():
    # Oscillate about the downward pose without hitting the inelastic stop.
    s = Settings(mode='torque', linear_enabled=False,
                 trajectory=Trajectory([[0, -75, 25], [2, -75, 25]]))
    sim = Simulation(s)
    sim.state[2:4] = [.5, -.8]
    e0 = sim.model.energy(sim.state[:2], sim.state[2:4])
    sim.run(2.)
    assert not any(e['kind'] == 'q2_stop' for e in sim.events)
    energies = np.array([r['energy_J'] for r in list(sim.history)[1:]])
    assert np.max(np.abs(energies-e0)) < 2e-6


def test_motor_state_matrix_matches_full_nonlinear_jacobian():
    s = Settings(mode='voltage')
    sim = Simulation(s)
    q, v, a = np.array([.4, -.6]), np.array([.8, -.3]), np.array([.7, -.5])
    m, gain, inertia, damping = sim._actuator()
    iref = (sim.model.inverse(q, v, a)+inertia*a+damping*v)/gain
    y = np.r_[q, v, iref]
    A, B = sim.model.state_matrices(q, v, a, s.motors)
    sim.command = np.array([8., 2.])
    fn = lambda z: sim.rhs(0, np.r_[z, z])[:6]
    assert np.allclose(A, jacobian(fn, y), atol=1e-7)
    def command_rhs(u):
        sim.command = u
        return fn(y)
    assert np.allclose(B, jacobian(command_rhs, sim.command.copy()), atol=1e-7)


def test_electromechanical_power_balance():
    sim = Simulation(Settings(mode='voltage', linear_enabled=False))
    sim.state[:6] = [.2, -.4, .5, -.7, 1.2, -.8]
    sim.command = np.array([5., -4.])
    m = sim.settings.motors.arrays()
    y = sim.state[:6].copy()
    energy = lambda z: np.array([sim.model.energy(z[:2], z[2:4], z[4:6], sim.settings.motors)])
    dE = float((jacobian(energy, y) @ sim.rhs(0, sim.state)[:6])[0])
    power = sim.command@y[4:6]-np.sum(m['R']*y[4:6]**2)-np.sum(m['b']*(m['n']*y[2:4])**2)
    assert dE == pytest.approx(power, abs=1e-7)


def test_rk4_against_independent_adaptive_solver():
    s = Settings(mode='voltage', manual=[6., -1.5], linear_enabled=False)
    s.motors.L = [.001, .003]  # Stiffer than defaults.
    sim = Simulation(s)
    sim.control(s.control_dt)
    y0 = sim.state.copy()
    reference = solve_ivp(sim.rhs, [0, .3], y0, method='DOP853', rtol=2e-10, atol=1e-12)
    sim.run(.3)
    assert np.allclose(sim.state[:6], reference.y[:6, -1], rtol=1e-5, atol=1e-6)


def test_linear_error_decreases_quadratically():
    errors = []
    for eps in (.02, .01):
        s = Settings(mode='torque', linear_reference='fixed', initial_offset_deg=np.rad2deg([eps, -.5*eps]).tolist())
        qstar = np.deg2rad(s.linear_q_deg)
        s.manual = Dynamics(s.robot).gravity(qstar).tolist()
        sim = Simulation(s)
        sim.run(.2)
        errors.append(np.linalg.norm(sim.state[:2]-sim.state[6:8]))
    assert 3.8 < errors[0]/errors[1] < 4.2


def test_stiff_motor_friction_with_zero_rotor_inertia():
    s = Settings(mode='voltage', linear_enabled=False)
    s.robot = Robot(m1=.4, m2=.2, l1=.3, l2=.3)
    s.motors.J = [0., 0.]
    s.motors.b = [.02, .02]
    sim = Simulation(s)
    reference = solve_ivp(sim.rhs, [0, .02], sim.state.copy(), method='Radau',
                          rtol=1e-10, atol=1e-12)
    sim.run(.02)
    assert reference.success
    assert np.allclose(sim.state[:6], reference.y[:6, -1], rtol=1e-6, atol=1e-8)


def test_default_tracking_and_export(tmp_path):
    sim = Simulation()
    metrics = sim.run(8.)
    assert max(metrics['rmse_deg']) < .2
    assert metrics['saturation_fraction'] == 0
    sim.export(tmp_path)
    assert (tmp_path/'signals.csv').read_text().count('\n') == 802
    assert Settings.from_dict(__import__('json').loads((tmp_path/'settings.json').read_text())) == sim.settings


def test_parameter_jump_preserves_state_and_logs_event():
    sim = Simulation()
    sim.run(.05)
    y = sim.state.copy()
    s = copy.deepcopy(sim.settings)
    s.robot.m2 *= 2
    sim.apply_settings(s)
    assert np.array_equal(sim.state, y)
    assert sim.events[-1]['t_s'] == pytest.approx(.05)
    sim.run(.05)
    assert np.all(np.isfinite(sim.state))


def test_cyclogram_derivatives_and_periodicity():
    tr = Trajectory()
    q, v, a = tr.sample(.7)
    h = 1e-4
    assert np.allclose(v, (tr.sample(.7+h)[0]-tr.sample(.7-h)[0])/(2*h), atol=1e-7)
    assert np.allclose(a, (tr.sample(.7+h)[1]-tr.sample(.7-h)[1])/(2*h), atol=1e-7)
    assert np.allclose(tr.sample(tr.duration)[0], tr.sample(0)[0])
    assert np.allclose(tr.sample(2)[1:], 0)
    with pytest.raises(ValueError):
        Trajectory([[0, 0, 0], [1, 1, 1]], loop=True)
    with pytest.raises(ValueError):
        Trajectory([[0, 0, 0], [0, 1, 1]])


def test_pid_antiwindup():
    from scara.control import PID, PIDSettings
    controller = PID()
    p = PIDSettings(kp=[50, 50], ki=[30, 30], kd=[0, 0])
    for _ in range(1000):
        u, raw = controller.update(np.ones(2), np.zeros(2), np.zeros(2), p, np.array([2, 2]), .01)
    assert np.allclose(controller.integral, 0)
    assert np.allclose(u, 2)


def test_invalid_parameters_rejected():
    s = Settings()
    s.motors.L[0] = 0
    with pytest.raises(ValueError):
        Simulation(s)
    with pytest.raises(ValueError):
        Dynamics(Robot(m1=-1))


def test_unequal_rods_from_center_of_mass_velocities():
    # Build mass matrix from COM Jacobians and central moments of inertia.
    rng = np.random.default_rng(42)
    for _ in range(100):
        a,b = rng.uniform(.1,2.,2)
        m,n = rng.uniform(.1,5.,2)
        d = Dynamics(Robot(l1=a, l2=b, m1=m, m2=n))
        q,v,acc = rng.uniform(-3.,3.,(3,2))
        def mass_gravity(x):
            u,w = x[0],x.sum()
            r = a*np.array([-np.sin(u),np.cos(u)])
            t = b*np.array([-np.sin(w),np.cos(w)])
            J = np.column_stack([r/2,np.zeros(2)])
            K = np.column_stack([r+t/2,t/2])
            M = (m*J.T@J+n*K.T@K+np.diag([m*a*a/12,0])+n*b*b/12*np.ones((2,2)))
            return M, 9.81*(m*J[1]+n*K[1])
        M,G = mass_gravity(q)
        h = 1.e-5
        Mdot = (mass_gravity(q+h*v)[0]-mass_gravity(q-h*v)[0])/(2*h)
        grad = jacobian(lambda x: np.array([v@mass_gravity(x)[0]@v/2]), q, h)[0]
        np.testing.assert_allclose(d.mass(q), M, atol=1e-12)
        np.testing.assert_allclose(d.inverse(q,v,acc), M@acc+Mdot@v-grad+G, atol=1e-7)
