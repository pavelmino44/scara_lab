"""Local voltage PID design and sampled closed-loop check (SI units)."""
import numpy as np
from .model import Dynamics


def design_gains(settings, q, omega=14., zeta=.85, pole=2.):
    """Match (s+p)(s²+2ζωs+ω²) in the two diagonal low-frequency models."""
    if not np.all(np.isfinite([omega, zeta, pole])) or min(omega, zeta, pole) <= 0:
        raise ValueError('Частота, затухание и дополнительный полюс должны быть положительными.')
    m = settings.motors.arrays()
    mass, _, stiffness = Dynamics(settings.robot).linearize(q, np.zeros(2), np.zeros(2))
    gain = m['n']*m['kt']/m['R']
    inertia = np.diag(mass) + m['J']*m['n']**2
    drag = m['b']*m['n']**2 + gain*m['ke']*m['n']
    return np.array([(inertia*(omega**2 + 2*zeta*omega*pole) - np.diag(stiffness))/gain,
                     inertia*pole*omega**2/gain,
                     (inertia*(2*zeta*omega + pole) - drag)/gain])


def sampled_radius(settings, q, gains):
    """Spectral radius at rest, with inductance, coupling, digital I/D and held U.

    The controller updates I and D before applying the voltage. No saturation.
    Propagate the augmented [x, U] system by small RK4 steps and squaring.
    """
    dt = settings.control_dt
    a, b = Dynamics(settings.robot).state_matrices(q, np.zeros(2), np.zeros(2), settings.motors)
    z = np.zeros((8, 8))
    z[:6] = np.hstack((a, b))*dt
    levels = int(np.ceil(np.log2(max(1., np.linalg.norm(z, np.inf)/.01))))
    z /= 2**levels
    eye = np.eye(8)
    transition = eye + z @ (eye + z/2 @ (eye + z/3 @ (eye + z/4)))
    for _ in range(levels):
        transition = transition @ transition
    # Rows of the closed-loop map for [q, v, i, I (volts), filtered velocity error].
    kp, ki, kd = map(np.diag, gains)
    x = np.eye(10)
    alpha = dt/(settings.pid.derivative_filter + dt)
    integral = x[6:8] - dt*ki @ x[:2]
    derivative = (1-alpha)*x[8:] - alpha*x[2:4]
    voltage = -kp @ x[:2] + integral + kd @ derivative
    plant = transition[:6] @ np.vstack((x[:6], voltage))
    closed = np.vstack((plant, integral, derivative))
    return float(np.max(np.abs(np.linalg.eigvals(closed))))
