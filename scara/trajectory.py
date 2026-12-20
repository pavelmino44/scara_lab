"""Joint/Cartesian waypoint input, converted to a joint-space cyclogram."""
from bisect import bisect_right
from dataclasses import dataclass, field
import numpy as np
from .model import Dynamics


@dataclass
class Trajectory:
    points: list = field(default_factory=lambda: [[0., 20., 60.], [2., 65., 10.],
                                                  [4., 40., -35.], [6., 20., 60.],
                                                  [8., 20., 60.]])
    interpolation: str = "quintic"
    loop: bool = True
    coordinate_space: str = "joint"  # native points: [t, degrees, degrees] | [t, x_m, y_m]
    elbow: str = "positive"  # branch of Cartesian inverse kinematics

    def __post_init__(self):
        self.rebuild()

    def rebuild(self, robot=None):
        p = np.asarray(self.points, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.all(np.isfinite(p)):
            raise ValueError("Циклограмма: нужны минимум две строки t и две координаты.")
        if p[0, 0] != 0 or np.any(np.diff(p[:, 0]) < 0.02 - 1e-12):
            raise ValueError("Первое время — 0; времена возрастают с шагом не менее 0.02 с.")
        if self.interpolation not in ('quintic', 'linear', 'step'):
            raise ValueError("Неизвестный вид интерполяции.")
        if self.coordinate_space not in ('joint', 'cartesian'):
            raise ValueError('Неизвестный способ задания циклограммы.')
        if self.elbow not in ('positive', 'negative'):
            raise ValueError('Неизвестная конфигурация локтя.')
        if self.loop:
            delta = p[-1, 1:]-p[0, 1:]
            closed = np.allclose(delta/360, np.round(delta/360), atol=1e-10, rtol=0) \
                if self.coordinate_space == 'joint' else np.allclose(delta, 0, atol=1e-10, rtol=0)
            if not closed:
                raise ValueError("Для повтора начальная и конечная позы должны совпадать.")
        self._t = p[:, 0]
        self._cycle_delta = np.zeros(2)
        if self.coordinate_space == 'joint':
            self._q = np.deg2rad(p[:, 1:])
            if robot is not None:
                for index, q2 in enumerate(self._q[:, 1], 1):
                    robot.check_q2(q2, f'Циклограмма, строка {index}')
                # Roundoff only. The three interpolation laws never overshoot a knot.
                limit = robot.q2_limit
                self._q[:, 1] = np.clip(self._q[:, 1], -limit, limit)
            if self.loop:
                self._cycle_delta = 2*np.pi*np.round((self._q[-1]-self._q[0])/(2*np.pi))
                self._q[-1] = self._q[0]+self._cycle_delta
        elif robot is None:
            # Geometry belongs to Settings, not to the serialized trajectory.
            self._q = None
        else:
            model = Dynamics(robot)
            angles = []
            for index, row in enumerate(p, 1):
                try:
                    q = model.inverse_kinematics(row[1:], self.elbow, angles[-1] if angles else None)
                except ValueError as exc:
                    raise ValueError(f'Циклограмма, строка {index}: {exc}') from exc
                angles.append(q)
            self._q = np.asarray(angles)
            if self.loop:
                # Closed Cartesian loops may wind around the base. Keep whole
                # turns across cycles rather than jumping back by 2*pi.
                self._cycle_delta = 2*np.pi*np.round((self._q[-1]-self._q[0])/(2*np.pi))
                self._q[-1] = self._q[0]+self._cycle_delta

        # Cached Python numbers avoid allocating small NumPy arrays at each RK stage.
        self._times = self._t.tolist()
        self._turns = self._cycle_delta.tolist()
        self._angles = None if self._q is None else self._q.tolist()

    def joint_points(self):
        if self._q is None:
            raise ValueError('Для координатной циклограммы сначала задайте геометрию: rebuild(robot).')
        return np.column_stack([self._t, np.rad2deg(self._q)]).tolist()

    @property
    def duration(self):
        return float(self._t[-1])

    def sample(self, t):
        q, v, a = self.components(t)
        return np.array(q), np.array(v), np.array(a)

    def components(self, t):
        """The same interpolation as sample(), with scalar pairs for the integrator."""
        if self._angles is None:
            raise ValueError('Координатная циклограмма не связана с длинами звеньев.')
        t = float(t)
        duration = self._times[-1]
        cycles = 0
        if self.loop and t >= 0:
            cycles, t = divmod(t, duration)
        if t < 0 or t >= duration:
            return tuple(self._angles[0 if t < 0 else -1]), (0., 0.), (0., 0.)
        j = bisect_right(self._times, t)-1
        T = self._times[j+1]-self._times[j]
        s = (t-self._times[j])/T
        x, y = self._angles[j]
        nx, ny = self._angles[j+1]
        dx, dy = nx-x, ny-y
        if self.interpolation == 'step':
            r = dr = ddr = 0.
        elif self.interpolation == 'linear':
            r, dr, ddr = s, 1/T, 0.
        else:
            r = 10*s**3 - 15*s**4 + 6*s**5
            dr = (30*s**2 - 60*s**3 + 30*s**4)/T
            ddr = (60*s - 180*s**2 + 120*s**3)/T**2
        return ((x+r*dx+cycles*self._turns[0], y+r*dy+cycles*self._turns[1]),
                (dr*dx, dr*dy), (ddr*dx, ddr*dy))


def load_trajectory(path, robot):
    """Read only the native waypoint definition, also from a full settings file."""
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if isinstance(data, dict):
        data = data.get('trajectory', data)
    if not isinstance(data, dict) or 'points' not in data:
        raise ValueError('Нет списка точек циклограммы (points).')
    if not isinstance(data.get('loop', True), bool):
        raise ValueError('Поле loop должно быть true или false.')
    tr = Trajectory(**data)
    tr.rebuild(robot)
    tr.points = np.asarray(tr.points, dtype=float).tolist()
    return tr
