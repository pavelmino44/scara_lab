"""Equations (1), (5), sections 3–8 of the supplied scara.pdf.

The unequal-length case is an explicit uniform-rod extension. At l1=l2 it
reduces exactly to the PDF. q1 is absolute, q2 relative, positive CCW.
"""
from math import cos, sin, radians
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Robot:
    m1: float = 1.0
    m2: float = 0.7
    l1: float = 0.5
    l2: float = 0.5
    g: float = 9.81
    plane: str = 'vertical'
    q2_limit_deg: float = 165.

    @property
    def q2_limit(self):
        return radians(self.q2_limit_deg)

    @property
    def inner_radius(self):
        return (self.l1**2+self.l2**2+2*self.l1*self.l2*cos(self.q2_limit))**.5

    def check_q2(self, q2, label):
        if abs(q2) > self.q2_limit+1e-10:
            raise ValueError(f'{label}: q₂ = {np.rad2deg(q2):.5g}°, предел ±{self.q2_limit_deg:g}°.')

    @property
    def in_plane_g(self):
        """Magnitude of gravity projected onto the two-link working plane."""
        return self.g if self.plane == 'vertical' else 0.0

    def validate(self):
        if self.plane not in ('vertical', 'horizontal'):
            raise ValueError('Неизвестная плоскость движения.')
        if (isinstance(self.q2_limit_deg, bool) or not isinstance(self.q2_limit_deg, (float, int))
                or not 1 <= self.q2_limit_deg <= 179):
            raise ValueError('Предел |q₂| должен быть от 1° до 179°.')
        vals = np.array([self.m1, self.m2, self.l1, self.l2, self.g])
        if not np.all(np.isfinite(vals)) or np.any(vals[:4] <= 0) or self.g < 0:
            raise ValueError("Массы и длины должны быть положительными; g ≥ 0.")


@dataclass
class Motors:
    # One value per joint; n = motor speed / joint speed, ideal gearbox.
    R: list = field(default_factory=lambda: [2.0, 2.0])
    L: list = field(default_factory=lambda: [0.02, 0.02])
    kt: list = field(default_factory=lambda: [0.12, 0.12])
    ke: list = field(default_factory=lambda: [0.12, 0.12])
    n: list = field(default_factory=lambda: [20.0, 20.0])
    J: list = field(default_factory=lambda: [0.0002, 0.0002])
    b: list = field(default_factory=lambda: [0.0001, 0.0001])
    umax: list = field(default_factory=lambda: [24.0, 24.0])

    def arrays(self):
        return {k: np.asarray(v, dtype=float) for k, v in vars(self).items()}

    def validate(self):
        for key, a in self.arrays().items():
            if a.shape != (2,) or not np.all(np.isfinite(a)):
                raise ValueError(f"ДПТ: {key} должен содержать два конечных числа.")
            if np.any(a < 0) or (key not in ("J", "b") and np.any(a <= 0)):
                raise ValueError(f"ДПТ: недопустимое значение {key}.")


class Dynamics:
    def __init__(self, robot=None):
        self.p = robot or Robot()
        self.p.validate()

    def coefficients(self):
        p = self.p
        a1 = p.m1 * p.l1**2 / 3 + p.m2 * (p.l1**2 + p.l2**2 / 3)
        a2 = p.m2 * p.l1 * p.l2
        a3 = p.m2 * p.l2**2 / 3
        return a1, a2, a3, a2 / 2, a3

    def mass_entries(self, q2):
        """Upper triangle of the symmetric 2×2 inertia matrix."""
        a1, a2, a3, a4, a5 = self.coefficients()
        c = cos(q2)
        return a1+a2*c, a3+a4*c, a5

    def mass(self, q):
        m11, m12, m22 = self.mass_entries(q[1])
        return np.array([[m11, m12], [m12, m22]])

    def _velocity_factor(self, q2):
        return self.p.m2*self.p.l1*self.p.l2*sin(q2)

    def B(self, q, v):
        k = self._velocity_factor(q[1])
        return np.array([[-k*v[1], -k*v[1]/2], [k*v[0]/2, 0.]])

    def coriolis_pair(self, q2, v1, v2):
        k = self._velocity_factor(q2)
        return -k*(v1+.5*v2)*v2, .5*k*v1*v1

    def coriolis(self, q, v):
        return np.array(self.coriolis_pair(q[1], *v))

    def gravity_coefficients(self):
        p = self.p
        return (p.m1/2+p.m2)*p.in_plane_g*p.l1, p.m2*p.in_plane_g*p.l2/2

    def gravity_pair(self, q1, q2):
        c1, c2 = self.gravity_coefficients()
        g2 = c2*cos(q1+q2)
        return c1*cos(q1)+g2, g2

    def gravity(self, q):
        return np.array(self.gravity_pair(*q))

    def inverse(self, q, v, a):
        return self.mass(q) @ a + self.coriolis(q, v) + self.gravity(q)

    def jacobian_entries(self, q, v, a):
        """Row-major entries of A2 and A3. The lower right entry of A2 is zero."""
        _, k, _, k2, _ = self.coefficients()
        s, c = sin(q[1]), cos(q[1])
        c1, c2 = self.gravity_coefficients()
        h = -c2*sin(q[0]+q[1])
        d11, d12, d21 = -s*k*v[1], -s*k*(v[0]+v[1]), s*k*v[0]
        k11 = -c1*sin(q[0])+h
        k12 = h-s*(k*a[0]+k2*a[1])-c*(k*v[0]+k2*v[1])*v[1]
        k22 = h-k2*s*a[0]+k2*c*v[0]**2
        return (d11, d12, d21), (k11, k12, h, k22)

    def linearize(self, q, v, a):
        """Return A1, A2, A3 = Jacobians of F(q,v,a), not of acceleration."""
        (d11, d12, d21), (k11, k12, k21, k22) = self.jacobian_entries(q, v, a)
        return (self.mass(q), np.array([[d11, d12], [d21, 0.]]),
                np.array([[k11, k12], [k21, k22]]))

    def state_matrices(self, q, v, a, motors=None):
        """4-state torque model or 6-state voltage model; PID excluded."""
        M, D, K = self.linearize(q, v, a)
        if motors is None:
            A = np.block([[np.zeros((2, 2)), np.eye(2)],
                          [-np.linalg.solve(M, K), -np.linalg.solve(M, D)]])
            U = np.vstack([np.zeros((2, 2)), np.linalg.inv(M)])
        else:
            m = motors.arrays()
            M = M + np.diag(m['J']*m['n']**2)
            D = D + np.diag(m['b']*m['n']**2)
            A = np.zeros((6, 6))
            A[:2, 2:4] = np.eye(2)
            A[2:4, :2] = -np.linalg.solve(M, K)
            A[2:4, 2:4] = -np.linalg.solve(M, D)
            A[2:4, 4:] = np.linalg.solve(M, np.diag(m['n']*m['kt']))
            A[4:, 2:4] = -np.diag(m['ke']*m['n']/m['L'])
            A[4:, 4:] = -np.diag(m['R']/m['L'])
            U = np.vstack([np.zeros((4, 2)), np.diag(1/m['L'])])
        return A, U

    def forward(self, q):
        p = self.p
        elbow = p.l1*np.array([np.cos(q[0]), np.sin(q[0])])
        tip = elbow + p.l2*np.array([np.cos(q[0]+q[1]), np.sin(q[0]+q[1])])
        return np.vstack([np.zeros(2), elbow, tip])

    def inverse_kinematics(self, xy, elbow='positive', reference=None):
        """Tip coordinates -> relative joint angles (rad), with explicit branch.

        Only q1 may accumulate full turns. The elbow has symmetric stops.
        """
        xy = np.asarray(xy, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError('Координаты x, y должны быть двумя конечными числами.')
        if elbow not in ('positive', 'negative'):
            raise ValueError('Неизвестная конфигурация локтя.')
        if reference is not None:
            reference = np.asarray(reference, dtype=float)
            if reference.shape != (2,) or not np.all(np.isfinite(reference)):
                raise ValueError('Опорные углы обратной кинематики должны быть конечными.')
        p = self.p
        radius = float(np.hypot(*xy))
        inner, outer = p.inner_radius, p.l1+p.l2
        tolerance = 1e-10*max(outer, 1.)
        if radius < inner-tolerance or radius > outer+tolerance:
            raise ValueError(f'Точка ({xy[0]:.6g}, {xy[1]:.6g}) м недостижима: '
                             f'r = {radius:.6g} м, допустимо {inner:.6g} ≤ r ≤ {outer:.6g} м '
                             f'при |q₂| ≤ {p.q2_limit_deg:g}°.')
        cosine = np.clip((xy@xy-p.l1**2-p.l2**2)/(2*p.l1*p.l2), -1., 1.)
        q2 = (1 if elbow == 'positive' else -1)*min(np.arccos(cosine), p.q2_limit)
        q1 = np.arctan2(xy[1], xy[0])-np.arctan2(p.l2*np.sin(q2), p.l1+p.l2*np.cos(q2))
        if reference is not None:
            q1 += 2*np.pi*np.round((reference[0]-q1)/(2*np.pi))
        return np.array([q1, q2])

    def energy(self, q, v, currents=None, motors=None):
        p = self.p
        kinetic = float(v @ self.mass(q) @ v / 2)
        potential = (p.m1/2+p.m2)*p.in_plane_g*p.l1*np.sin(q[0]) + p.m2*p.in_plane_g*p.l2/2*np.sin(q.sum())
        if motors is not None:
            m = motors.arrays()
            kinetic += np.sum(m['J']*(m['n']*v)**2)/2
            kinetic += np.sum(m['L']*np.asarray(currents)**2)/2
        return float(kinetic + potential)
