"""Deterministic sampled controller + RK4 plant; GUI-independent."""
from collections import deque
from dataclasses import asdict, dataclass, field
import copy
import csv
import json
import math
from pathlib import Path
import numpy as np
from .model import Robot, Motors, Dynamics
from .trajectory import Trajectory
from .control import PID, PIDSettings


@dataclass
class Settings:
    robot: Robot = field(default_factory=Robot)
    motors: Motors = field(default_factory=Motors)
    pid: PIDSettings = field(default_factory=PIDSettings)
    trajectory: Trajectory = field(default_factory=Trajectory)
    mode: str = "pid"  # pid | voltage | torque
    manual: list = field(default_factory=lambda: [0., 0.])
    integration_dt: float = 0.001
    control_dt: float = 0.01
    initial_offset_deg: list = field(default_factory=lambda: [0., 0.])
    independent_pid: bool = True
    linear_enabled: bool = True
    linear_reference: str = "trajectory"  # trajectory | fixed
    linear_q_deg: list = field(default_factory=lambda: [20., 60.])

    def validate(self):
        self.robot.validate()
        self.motors.validate()
        self.pid.validate()
        self.trajectory.rebuild(self.robot)
        if self.mode not in ('pid', 'voltage', 'torque'):
            raise ValueError("Неизвестный режим управления.")
        if self.linear_reference not in ('trajectory', 'fixed'):
            raise ValueError("Неизвестная точка линеаризации.")
        for key in ('manual', 'initial_offset_deg', 'linear_q_deg'):
            a = np.asarray(getattr(self, key))
            if a.shape != (2,) or not np.all(np.isfinite(a)):
                raise ValueError(f"{key}: нужны два конечных числа.")
        initial_q2 = self.trajectory.components(0.)[0][1]+math.radians(self.initial_offset_deg[1])
        self.robot.check_q2(initial_q2, 'Начальная поза с учётом Δq₂')
        if self.linear_reference == 'fixed':
            self.robot.check_q2(math.radians(self.linear_q_deg[1]), 'Фиксированная опора')
        if not (1e-5 <= self.integration_dt <= .01 and .001 <= self.control_dt <= .1):
            raise ValueError("Шаг RK4: 0.00001–0.01 с; шаг ПИД: 0.001–0.1 с.")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        d = copy.deepcopy(data)
        for key, typ in [('robot', Robot), ('motors', Motors), ('pid', PIDSettings),
                         ('trajectory', Trajectory)]:
            if key in d:
                d[key] = typ(**d[key])
        obj = cls(**d)
        obj.validate()
        return obj


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def solve_mass(m11, m12, m22, b1, b2):
    """Solve a symmetric positive-definite two-joint system by elimination."""
    factor = m12/m11
    pivot = m22-factor*m12
    if pivot <= 0:
        raise np.linalg.LinAlgError("Некорректная матрица инерции.")
    x2 = (b2-factor*b1)/pivot
    return (b1-m12*x2)/m11, x2


@dataclass(frozen=True)
class _ManualPause:
    # Keep unwrapped elapsed time (a closed path can accumulate full turns).
    elapsed: float
    pose: tuple[float, float]
    pid_linear_enabled: bool


class Simulation:
    def __init__(self, settings=None):
        self.settings = copy.deepcopy(settings or Settings())
        self.settings.validate()
        self._pause = None
        self.reset()

    def reset(self):
        self.model = Dynamics(self.settings.robot)
        self.t = 0.
        self.trajectory_origin = 0.
        self.reset_controllers()
        self.linear_command = np.zeros(2)
        q, _, _ = self.settings.trajectory.sample(0.)
        q = q + np.deg2rad(self.settings.initial_offset_deg)
        limit = self.settings.robot.q2_limit
        q[1] = np.clip(q[1], -limit, limit)
        self.state = np.r_[q, np.zeros(4), q, np.zeros(4)]
        enabled = self.pid_linear_enabled
        self._pause = None
        if self.settings.mode != 'pid':
            self._pause = _ManualPause(0., tuple(q.tolist()), enabled)
        self.linear_valid = True
        self.command = np.zeros(2)
        self.raw_command = np.zeros(2)
        self.history = deque(maxlen=120_001)  # 20 minutes at default 100 Hz.
        self.events = []
        self.initial_settings = self.settings.to_dict()
        self.events.append({'t_s': 0., 'kind': 'reset', 'settings': self.initial_settings})
        self.record()

    def reset_controllers(self):
        self.pid = PID()
        self.linear_pid = PID()

    def sync_linear(self):
        self.state[6:] = self.state[:6]
        self.linear_pid = copy.deepcopy(self.pid)
        self.linear_command = self.command.copy()
        self.linear_valid = True
        self.events.append({'t_s': self.t, 'kind': 'linear_state_sync'})

    def apply_settings(self, settings, restart_trajectory=False):
        settings = copy.deepcopy(settings)
        settings.validate()
        old = self.settings
        if settings.robot.q2_limit_deg < old.robot.q2_limit_deg:
            settings.robot.check_q2(self.state[1], 'Текущая поза')
            if old.linear_enabled and settings.linear_enabled and self.linear_valid and old.mode == settings.mode:
                settings.robot.check_q2(self.state[7], 'Поза линейной модели')
            if self._pause is not None and settings.mode != 'pid':
                settings.robot.check_q2(self._pause.pose[1], 'Зафиксированная опора')
        if settings.mode != 'pid':
            if self._pause is None or restart_trajectory:
                elapsed = 0. if restart_trajectory else self.trajectory_time(self.t)
                self._pause = _ManualPause(elapsed, tuple(self.state[:2].tolist()), self.pid_linear_enabled)
        elif self._pause is not None:
            self.trajectory_origin = self.t-self._pause.elapsed
            settings.linear_enabled = self.pid_linear_enabled
            self._pause = None
        if old.mode != settings.mode:
            if 'torque' in (old.mode, settings.mode):
                self.state[4:6] = 0.
            self.reset_controllers()
        if (old.mode != settings.mode or (not old.linear_enabled and settings.linear_enabled)
                or old.independent_pid != settings.independent_pid):
            self.sync_linear()
        self.settings = settings
        self.model = Dynamics(settings.robot)
        if restart_trajectory:
            self.trajectory_origin = self.t
            self.reset_controllers()
        self.events.append({'t_s': self.t, 'kind': 'parameter_change',
                            'restart_trajectory': restart_trajectory,
                            'trajectory_time_s': self.trajectory_time(self.t),
                            'settings': settings.to_dict(), 'state': self.state.tolist()})

    @property
    def pid_linear_enabled(self):
        return self._pause.pid_linear_enabled if self._pause is not None else self.settings.linear_enabled

    def trajectory_time(self, t):
        """Cycle clock, independent of advancing plant time during manual control."""
        return self._pause.elapsed if self._pause is not None else t-self.trajectory_origin

    def reference(self, t):
        q, v, a = self.settings.trajectory.sample(self.trajectory_time(t))
        if self._pause is not None:
            return q, np.zeros(2), np.zeros(2)
        return q, v, a

    @property
    def fixed_pose(self):
        """Effective expansion point in radians, or None for a moving PID reference."""
        if self._pause is not None:
            return self._pause.pose
        if self.settings.linear_reference == 'fixed':
            return tuple(map(math.radians, self.settings.linear_q_deg))
        return None

    def linear_reference(self, t):
        pose = self.fixed_pose
        if pose is not None:
            return np.array(pose), np.zeros(2), np.zeros(2)
        return self.reference(t)

    def _actuator(self):
        m = self.settings.motors.arrays()
        return m, m['n']*m['kt'], m['n']**2*m['J'], m['n']**2*m['b']

    def control(self, dt):
        s = self.settings
        q, v, a = self.reference(self.t)
        m, gain, inertia, damping = self._actuator()
        if s.mode == 'torque':
            self.command = np.asarray(s.manual, dtype=float)
            self.raw_command = self.command.copy()
        elif s.mode == 'voltage':
            self.raw_command = np.asarray(s.manual, dtype=float)
            self.command = np.clip(self.raw_command, -m['umax'], m['umax'])
        else:
            ff = np.zeros(2)
            if s.pid.feedforward:
                torque_ref = self.model.inverse(q, v, a)+inertia*a+damping*v
                # Steady electrical feedforward. L*d(i_ref)/dt is omitted.
                ff = m['R']*torque_ref/gain+m['ke']*m['n']*v
            self.command, self.raw_command = self.pid.update(
                q-self.state[:2], v-self.state[2:4], ff, s.pid, m['umax'], dt)

        if s.mode == 'pid' and s.independent_pid and s.linear_enabled and self.linear_valid:
            self.linear_command, _ = self.linear_pid.update(
                q-self.state[6:8], v-self.state[8:10], ff, s.pid, m['umax'], dt)
        else:
            self.linear_command = self.command.copy()

    def _held_dynamics(self):
        """Prepare constants once for all RK stages of a controller sample."""
        s, model = self.settings, self.model
        motor_mode = s.mode != 'torque'
        m = s.motors
        u1, u2 = tuple(map(float, self.command))
        ul1, ul2 = tuple(map(float, self.linear_command)) if s.mode == 'pid' and s.independent_pid else (u1, u2)
        n1, n2 = m.n
        r1, r2 = m.R
        l1, l2 = m.L
        g1, g2 = n1*m.kt[0], n2*m.kt[1]
        e1, e2 = n1*m.ke[0], n2*m.ke[1]
        j1, j2 = (n1*n1*m.J[0], n2*n2*m.J[1]) if motor_mode else (0., 0.)
        b1, b2 = (n1*n1*m.b[0], n2*n2*m.b[1]) if motor_mode else (0., 0.)
        limit = s.robot.q2_limit
        pose = self.fixed_pose
        fixed = (pose, (0., 0.), (0., 0.)) if pose is not None else None

        def derivative(t, y):
            q1, q2, v1, v2, i1, i2, x1, x2, w1, w2, il1, il2 = y.tolist()
            if motor_mode:
                tau1, tau2 = g1*i1, g2*i2
                di1, di2 = (u1-r1*i1-e1*v1)/l1, (u2-r2*i2-e2*v2)/l2
            else:
                tau1, tau2 = u1, u2
                di1 = di2 = 0.
            m11, m12, m22 = model.mass_entries(q2)
            c1, c2 = model.coriolis_pair(q2, v1, v2)
            h1, h2 = model.gravity_pair(q1, q2)
            a1, a2 = solve_mass(m11+j1, m12, m22+j2,
                                tau1-c1-h1-b1*v1, tau2-c2-h2-b2*v2)
            # A stop can push but cannot pull. During sustained contact
            # eliminate a2 from the first row of the coupled mass equation.
            if abs(q2) >= limit and v2 == 0. and q2*a2 > 0.:
                a1, a2 = a1+m12*a2/(m11+j1), 0.
            out = np.zeros(12)
            out[:6] = v1, v2, a1, a2, di1, di2
            if not (s.linear_enabled and self.linear_valid):
                return out

            # Linear model at the same time and reference as the original matrix form.
            qr, vr, ar = fixed or s.trajectory.components(self.trajectory_time(t))
            m11, m12, m22 = model.mass_entries(qr[1])
            m11 += j1
            m22 += j2
            c1, c2 = model.coriolis_pair(qr[1], *vr)
            h1, h2 = model.gravity_pair(*qr)
            mr1 = m11*ar[0]+m12*ar[1]+c1+h1+b1*vr[0]
            mr2 = m12*ar[0]+m22*ar[1]+c2+h2+b2*vr[1]
            (d11, d12, d21), (k11, k12, k21, k22) = model.jacobian_entries(qr, vr, ar)
            dq1, dq2 = x1-qr[0], x2-qr[1]
            dv1, dv2 = w1-vr[0], w2-vr[1]
            if motor_mode:
                tau1, tau2 = g1*il1, g2*il2
                di1, di2 = (ul1-r1*il1-e1*w1)/l1, (ul2-r2*il2-e2*w2)/l2
            da1, da2 = solve_mass(m11, m12, m22,
                tau1-mr1-(d11+b1)*dv1-d12*dv2-k11*dq1-k12*dq2,
                tau2-mr2-d21*dv1-b2*dv2-k21*dq1-k22*dq2)
            a1, a2 = ar[0]+da1, ar[1]+da2
            if abs(x2) >= limit and w2 == 0. and x2*a2 > 0.:
                a1, a2 = a1+m12*a2/m11, 0.
            out[6:] = w1, w2, a1, a2, di1, di2
            return out

        return derivative

    def rhs(self, t, y):
        return self._held_dynamics()(t, np.asarray(y, dtype=float))

    def _impact(self, y, offset, t, limit):
        """Project one RK substep onto a perfectly inelastic elbow stop."""
        q2, v2 = y[offset+1], y[offset+3]
        bound = math.copysign(limit, q2)
        angle = bound
        if offset:
            ref = self.fixed_pose or self.settings.trajectory.components(self.trajectory_time(t))[0]
            angle = ref[1]
        m11, m12, _ = self.model.mass_entries(angle)
        if self.settings.mode != 'torque':
            m = self.settings.motors
            m11 += m.n[0]**2*m.J[0]
        # Correct the overshoot in the mass metric and preserve momentum
        # along the free joint. Never cancel velocity away from the stop.
        y[offset] += (m12/m11)*(q2-bound)
        y[offset+1] = bound
        if bound*v2 > 0.:
            y[offset+2] += (m12/m11)*v2
            y[offset+3] = 0.
            self.events.append({'t_s': t, 'kind': 'q2_stop', 'linear': bool(offset),
                                'q2_rad': float(bound), 'v2_before_rad_s': float(v2)})

    def step(self, dt=None):
        """One controller sample; internal RK4 steps end at reference knots."""
        dt = self.settings.control_dt if dt is None else float(dt)
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("Шаг моделирования должен быть положительным.")
        self.control(dt)
        hmax = self.settings.integration_dt
        if self.settings.mode != 'torque':
            m = self.settings.motors.arrays()
            # Electrical RK4 stability margin including back-EMF coupling.
            M = self.model.mass(self.state[:2])+np.diag(m['n']**2*m['J'])
            coupling = np.linalg.norm(np.linalg.solve(M, np.diag(m['n']*m['kt'])), ord=np.inf)
            frequency = np.sqrt(coupling*np.max(m['ke']*m['n']/m['L']))
            damping_rate = np.linalg.norm(np.linalg.solve(M, np.diag(m['n']**2*m['b'])), ord=np.inf)
            hmax = min(hmax, .5/float(np.max(m['R']/m['L'])+frequency+damping_rate))
        nsteps = int(np.ceil(dt/hmax))
        if nsteps > 20000:
            raise ValueError("Слишком жёсткая система: проверьте L, R, редукцию, трение и инерцию роторов.")
        end = self.t+dt
        # Split at cyclogram knots (especially important for step interpolation).
        tr = self.settings.trajectory
        knots = []
        if self.fixed_pose is None and self.settings.linear_enabled:
            phase = self.trajectory_time(self.t)
            cycle = np.floor(phase/tr.duration) if tr.loop else 0
            for offset in (cycle, cycle+1) if tr.loop else (0,):
                knots.extend(self.trajectory_origin+offset*tr.duration+tr._t)
        cuts = sorted({float(k) for k in knots if self.t+1e-10 < k < end-1e-10})+[end]
        rhs = self._held_dynamics()
        limit = self.settings.robot.q2_limit
        for stop in cuts:
            # Avoid an occasional eleventh substep from cancellation in (t + dt) - t.
            count = nsteps if len(cuts) == 1 else max(1, math.ceil((stop-self.t)/hmax))
            h = (stop-self.t)/count
            for _ in range(count):
                t, y = self.t, self.state
                # Left limit at a discontinuity; the next step sees its right limit.
                k1 = rhs(t, y)
                k2 = rhs(t+h/2, y+h*k1/2)
                k3 = rhs(t+h/2, y+h*k2/2)
                k4 = rhs(np.nextafter(t+h, t), y+h*k3)
                candidate = y+h*(k1+2*k2+2*k3+k4)/6
                if not np.all(np.isfinite(candidate[:6])) or np.max(np.abs(candidate[2:6])) > 1e5:
                    raise FloatingPointError("Система разошлась. Уменьшите усиления/шаг или нагрузку.")
                if abs(candidate[1]) >= limit and (candidate[1] != y[1] or candidate[3] != 0.):
                    self._impact(candidate, 0, t+h, limit)
                if (self.linear_valid and self.settings.linear_enabled and abs(candidate[7]) >= limit
                        and (candidate[7] != y[7] or candidate[9] != 0.)):
                    self._impact(candidate, 6, t+h, limit)
                if self.linear_valid and self.settings.linear_enabled and (
                        not np.all(np.isfinite(candidate[6:]))
                        or np.max(np.abs(candidate[6:8]-candidate[:2])) > np.pi/6
                        or np.max(np.abs(candidate[8:10])) > 1e4
                        or np.max(np.abs(candidate[10:12])) > 1e4):
                    self.events.append({'t_s': t+h, 'kind': 'linear_stop'})
                    self.linear_valid = False
                    candidate[6:] = y[6:]
                self.state = candidate
                self.t += h
            self.t = stop
        self.record()

    def record(self):
        q, v, a = self.reference(self.t)
        y = self.state
        m, gain, _, _ = self._actuator()
        tau = gain*y[4:6] if self.settings.mode != 'torque' else self.command
        tip = self.model.forward(y[:2])[-1]
        lin = y[6:8] if self.linear_valid and self.settings.linear_enabled else [np.nan, np.nan]
        active = self.linear_valid and self.settings.linear_enabled
        linear_tip = self.model.forward(y[6:8])[-1] if active else [np.nan, np.nan]
        linear_tau = gain*y[10:12] if self.settings.mode != 'torque' else self.command
        missing = [np.nan, np.nan]
        data = {'t_s': self.t, 'x_linear_m': float(linear_tip[0]), 'y_linear_m': float(linear_tip[1])}
        signals = [('q_ref_rad', q), ('v_ref_rad_s', v), ('a_ref_rad_s2', a),
                   ('q_rad', y[:2]), ('v_rad_s', y[2:4]), ('i_A', y[4:6] if self.settings.mode != 'torque' else [0, 0]),
                   ('u_V', self.command if self.settings.mode != 'torque' else [0, 0]),
                   ('u_linear_V', self.linear_command if self.settings.mode != 'torque'
                    and self.settings.linear_enabled and self.linear_valid else [np.nan, np.nan]),
                   ('tau_Nm', tau), ('error_rad', q-y[:2]), ('q_linear_rad', lin),
                   ('v_linear_rad_s', y[8:10] if active else missing),
                   ('i_linear_A', y[10:12] if active and self.settings.mode != 'torque' else missing),
                   ('tau_linear_Nm', linear_tau if active else missing),
                   ('error_linear_rad', q-lin)]
        for name, pair in signals:
            for j, value in enumerate(pair, 1):
                data[f'{name}_{j}'] = float(value)
        data.update(q2_at_limit=int(abs(y[1]) >= self.settings.robot.q2_limit),
                    horizontal=int(self.settings.robot.plane == "horizontal"),
                    g_in_plane_m_s2=self.settings.robot.in_plane_g, x_m=float(tip[0]), y_m=float(tip[1]),
                    energy_J=self.model.energy(y[:2], y[2:4], y[4:6],
                                              self.settings.motors if self.settings.mode != 'torque' else None),
                    saturated=int(np.any(np.abs(self.raw_command-self.command) > 1e-9)))
        self.history.append(data)

    def run(self, duration):
        if duration < 0 or not np.isfinite(duration):
            raise ValueError("Продолжительность должна быть конечной и неотрицательной.")
        end = self.t+duration
        while self.t < end-1e-10:
            self.step(min(self.settings.control_dt, end-self.t))
        return self.metrics()

    def metrics(self):
        rows = list(self.history)
        e = np.array([[r[f'error_rad_{j}'] for j in (1, 2)] for r in rows])
        sat = [r['saturated'] for r in rows[1:]]
        return {'time_span_s': [rows[0]['t_s'], rows[-1]['t_s']], 'samples': len(rows),
                'rmse_deg': np.rad2deg(np.sqrt(np.mean(e**2, axis=0))).tolist(),
                'max_abs_error_deg': np.rad2deg(np.max(np.abs(e), axis=0)).tolist(),
                'saturation_fraction': float(np.mean(sat)) if sat else 0.,
                'linear_valid': self.linear_valid}

    def export(self, directory):
        dest = Path(directory)
        dest.mkdir(parents=True, exist_ok=True)
        rows = list(self.history)
        with (dest/'signals.csv').open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        write_json(dest/'settings.json', self.settings.to_dict())
        write_json(dest/'cyclogram.json', asdict(self.settings.trajectory))
        tr = self.settings.trajectory
        for name, headers, points in [
            ('cyclogram_input.csv', ['t_s', 'x_m', 'y_m'] if tr.coordinate_space == 'cartesian'
             else ['t_s', 'q1_deg', 'q2_deg'], tr.points),
            ('cyclogram_joints.csv', ['t_s', 'q1_deg', 'q2_deg'], tr.joint_points())]:
            with (dest/name).open('w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(headers)
                writer.writerows(points)
        write_json(dest/'events.json', {'initial_settings': self.initial_settings,
                   'trajectory_origin_s': self.trajectory_origin,
                   'trajectory_time_s': self.trajectory_time(self.t),
                   'trajectory_paused': self._pause is not None, 'events': self.events})
        write_json(dest/'metrics.json', self.metrics())
        qr, vr, ar = self.linear_reference(self.t)
        A1, A2, A3 = self.model.linearize(qr, vr, ar)
        A, B = self.model.state_matrices(qr, vr, ar,
                      self.settings.motors if self.settings.mode != 'torque' else None)
        write_json(dest/'linearization.json', {'t_s': self.t, 'q_ref_rad': qr.tolist(),
                   'v_ref_rad_s': vr.tolist(), 'a_ref_rad_s2': ar.tolist(),
                   'A1_robot': A1.tolist(), 'A2_robot': A2.tolist(), 'A3_robot': A3.tolist(),
                   'A_state': A.tolist(), 'B_state': B.tolist(),
                   'state_order': ['dq1', 'dq2', 'dv1', 'dv2'] +
                        (['di1', 'di2'] if self.settings.mode != 'torque' else []),
                   'input': 'delta_voltage_V' if self.settings.mode != 'torque' else 'delta_torque_Nm'})
        return dest
