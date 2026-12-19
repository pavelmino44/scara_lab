from dataclasses import dataclass, field
import numpy as np


@dataclass
class PIDSettings:
    kp: list = field(default_factory=lambda: [65., 45.])
    ki: list = field(default_factory=lambda: [20., 15.])
    kd: list = field(default_factory=lambda: [16., 9.])
    derivative_filter: float = 0.02
    antiwindup: bool = True
    feedforward: bool = True

    def validate(self):
        for key in ('kp', 'ki', 'kd'):
            a = np.asarray(getattr(self, key))
            if a.shape != (2,) or not np.all(np.isfinite(a)) or np.any(a < 0):
                raise ValueError(f"ПИД: {key} должен содержать два неотрицательных числа.")
        if not np.isfinite(self.derivative_filter) or self.derivative_filter < 0:
            raise ValueError("Постоянная фильтра должна быть неотрицательной.")


class PID:
    def __init__(self):
        self.integral = np.zeros(2)  # Integral contribution in volts.
        self.derivative = np.zeros(2)

    def update(self, e, velocity_error, ff, p, umax, dt):
        alpha = dt/(p.derivative_filter+dt)
        self.derivative += alpha*(velocity_error-self.derivative)
        candidate = self.integral+np.asarray(p.ki)*e*dt
        base = np.asarray(p.kp)*e+np.asarray(p.kd)*self.derivative+ff
        raw = base+candidate
        if p.antiwindup:
            # Block integration only when it drives an active limit further out.
            block = ((raw > umax) & (e > 0)) | ((raw < -umax) & (e < 0))
            candidate = np.where(block, self.integral, candidate)
        self.integral = candidate
        raw = base+self.integral
        return np.clip(raw, -umax, umax), raw
