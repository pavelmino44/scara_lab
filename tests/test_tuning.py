import numpy as np
import pytest
from scipy.linalg import expm
from scara.simulation import Settings, Simulation
from scara.model import Dynamics
from scara.tuning import design_gains, sampled_radius


@pytest.mark.parametrize('plane', ['horizontal', 'vertical'])
def test_tuning_characteristic_polynomial(plane):
    s = Settings()
    s.robot.plane = plane
    s.robot.l1 = .61
    s.motors.n = [15, 23]
    q = np.array([-.31, 1.24])
    kp, ki, kd = design_gains(s, q, 15, .95, 3)
    a, _, c = Dynamics(s.robot).linearize(q, np.zeros(2), np.zeros(2))
    for j in (0, 1):
        m = s.motors
        g = m.n[j]*m.kt[j]/m.R[j]
        inertia = a[j,j] + m.n[j]**2*m.J[j]
        damping = m.n[j]**2*m.b[j] + g*m.n[j]*m.ke[j]
        actual = np.array([inertia, damping+g*kd[j], c[j,j]+g*kp[j], g*ki[j]])
        np.testing.assert_allclose(actual/inertia, np.polymul([1, 3], [1, 2*.95*15, 225]))


def test_discrete_poles_vs_exact_plant_with_actual_controller():
    from scara.control import PID
    s = Settings()
    q = s.trajectory.sample(0)[0]
    gains = design_gains(s, q)
    s.pid.kp, s.pid.ki, s.pid.kd = gains.tolist()
    a, b = Dynamics(s.robot).state_matrices(q, np.zeros(2), np.zeros(2), s.motors)
    zoh = expm(np.vstack((np.hstack((a, b)), np.zeros((2, 8))))*s.control_dt)
    columns = []
    for x in np.eye(10):
        pid = PID()
        pid.integral, pid.derivative = x[6:8], x[8:]
        u, _ = pid.update(-x[:2], -x[2:4], 0, s.pid, np.full(2, np.inf), s.control_dt)
        columns.append(np.r_[zoh[:6] @ np.r_[x[:6], u], pid.integral, pid.derivative])
    rho = max(abs(np.linalg.eigvals(np.array(columns).T)))
    assert sampled_radius(s, q, gains) == pytest.approx(rho, abs=1e-10)
    assert rho < 1
    assert sampled_radius(s, q, gains*100) > 1
    with pytest.raises(ValueError):
        design_gains(s, q, omega=0)


def test_tuned_default_motion():
    s = Settings()
    gains = design_gains(s, s.trajectory.sample(0)[0]).round(4)
    s.pid.kp, s.pid.ki, s.pid.kd = gains.tolist()
    sim = Simulation(s)
    result = sim.run(8)
    assert result['linear_valid']
    assert max(result['max_abs_error_deg']) < 1
    assert result['saturation_fraction'] == 0
