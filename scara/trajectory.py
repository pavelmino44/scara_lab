"""Joint/Cartesian waypoint input, converted to a joint-space cyclogram."""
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

    def joint_points(self):
        if self._q is None:
            raise ValueError('Для координатной циклограммы сначала задайте геометрию: rebuild(robot).')
        return np.column_stack([self._t, np.rad2deg(self._q)]).tolist()

    @property
    def duration(self):
        return float(self._t[-1])

    def sample(self, t):
        if self._q is None:
            raise ValueError('Координатная циклограмма не связана с длинами звеньев.')
        shift = np.zeros(2)
        if self.loop and t >= 0:
            shift = np.floor(t/self.duration)*self._cycle_delta
            t = t % self.duration
        if t < 0 or t >= self.duration:
            return self._q[0 if t < 0 else -1].copy(), np.zeros(2), np.zeros(2)
        j = min(np.searchsorted(self._t, t, side='right')-1, len(self._t)-2)
        T = self._t[j+1]-self._t[j]
        s = (t-self._t[j])/T
        d = self._q[j+1]-self._q[j]
        if self.interpolation == 'step':
            return self._q[j].copy()+shift, np.zeros(2), np.zeros(2)
        if self.interpolation == 'linear':
            return self._q[j]+s*d+shift, d/T, np.zeros(2)
        r = 10*s**3 - 15*s**4 + 6*s**5
        dr = (30*s**2 - 60*s**3 + 30*s**4)/T
        ddr = (60*s - 180*s**2 + 120*s**3)/T**2
        return self._q[j]+r*d+shift, dr*d, ddr*d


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
