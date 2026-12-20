"""Deterministic sampled controller + RK4 plant; GUI-independent."""
from collections import deque
from dataclasses import asdict, dataclass, field
import copy
import csv
import json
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


class Simulation:
    def __init__(self, settings=None):
        self.settings = copy.deepcopy(settings or Settings())
        self.settings.validate()
        self.reset()

    def reset(self):
        self.model = Dynamics(self.settings.robot)
        self.t = 0.
        self.trajectory_origin = 0.
        self.reset_controllers()
        self.linear_command = np.zeros(2)
        q, _, _ = self.reference(0)
        q = q + np.deg2rad(self.settings.initial_offset_deg)
        self.state = np.r_[q, np.zeros(4), q, np.zeros(4)]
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
                            'settings': settings.to_dict(), 'state': self.state.tolist()})

    def reference(self, t):
        return self.settings.trajectory.sample(t-self.trajectory_origin)

    def linear_reference(self, t):
        if self.settings.linear_reference == 'fixed':
            return np.deg2rad(self.settings.linear_q_deg), np.zeros(2), np.zeros(2)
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

    def rhs(self, t, y):
        s, model = self.settings, self.model
        q, v, i = y[:2], y[2:4], y[4:6]
        m, gain, inertia, damping = self._actuator()
        motor_mode = s.mode != 'torque'
        if motor_mode:
            M = model.mass(q)+np.diag(inertia)
            a = np.linalg.solve(M, gain*i-model.coriolis(q, v)-model.gravity(q)-damping*v)
            di = (self.command-m['R']*i-m['ke']*m['n']*v)/m['L']
        else:
            a = np.linalg.solve(model.mass(q), self.command-model.coriolis(q, v)-model.gravity(q))
            di = np.zeros(2)
        out = np.zeros(12)
        out[:6] = np.r_[v, a, di]
        if s.linear_enabled and self.linear_valid:
            qr, vr, ar = self.linear_reference(t)
            M, D, K = model.linearize(qr, vr, ar)
            ql, vl, il = y[6:8], y[8:10], y[10:12]
            mr = model.inverse(qr, vr, ar)
            if motor_mode:
                M = M+np.diag(inertia)
                D = D+np.diag(damping)
                mr = mr+inertia*ar+damping*vr
                tau = gain*il
                u = self.linear_command if s.mode == 'pid' and s.independent_pid else self.command
                dil = (u-m['R']*il-m['ke']*m['n']*vl)/m['L']
            else:
                tau = self.command
                dil = np.zeros(2)
            al = ar+np.linalg.solve(M, tau-mr-D@(vl-vr)-K@(ql-qr))
            out[6:] = np.r_[vl, al, dil]
        return out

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
        if self.settings.linear_reference == 'trajectory' and self.settings.linear_enabled:
            phase = self.t-self.trajectory_origin
            cycle = np.floor(phase/tr.duration) if tr.loop else 0
            for offset in (cycle, cycle+1) if tr.loop else (0,):
                knots.extend(self.trajectory_origin+offset*tr.duration+tr._t)
        cuts = sorted({float(k) for k in knots if self.t+1e-10 < k < end-1e-10})+[end]
        for stop in cuts:
            count = max(1, int(np.ceil((stop-self.t)/hmax)))
            h = (stop-self.t)/count
            for _ in range(count):
                t, y = self.t, self.state
                # Left limit at a discontinuity; the next step sees its right limit.
                k1 = self.rhs(t, y)
                k2 = self.rhs(t+h/2, y+h*k1/2)
                k3 = self.rhs(t+h/2, y+h*k2/2)
                k4 = self.rhs(np.nextafter(t+h, t), y+h*k3)
                candidate = y+h*(k1+2*k2+2*k3+k4)/6
                if not np.all(np.isfinite(candidate[:6])) or np.max(np.abs(candidate[2:6])) > 1e5:
                    raise FloatingPointError("Система разошлась. Уменьшите усиления/шаг или нагрузку.")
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
        data.update(horizontal=int(self.settings.robot.plane == "horizontal"),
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
                   'trajectory_origin_s': self.trajectory_origin, 'events': self.events})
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
