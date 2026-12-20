"""Interactive pole selection with a preview before modifying either joint."""
import numpy as np
from PySide6 import QtWidgets as W
from .tuning import design_gains, sampled_radius
from .model import Dynamics


class TuningDialog(W.QDialog):
    def __init__(self, settings, q, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.q = q.copy()
        self.setWindowTitle('Расчёт ПИД по полюсам')
        self.setMinimumWidth(495)
        layout = W.QVBoxLayout(self)
        self.pose = W.QLabel('Рабочая поза, °   q₁ = %.2f     q₂ = %.2f' % tuple(np.rad2deg(q)))
        self.pose.setObjectName('metric')
        layout.addWidget(self.pose)
        intro = W.QLabel('Приближение для каждого сустава в покое с учётом редуктора, '
                         'трения, противо-ЭДС и гравитации. Желаемый полином')
        intro.setWordWrap(True)
        layout.addWidget(intro)
        layout.addWidget(W.QLabel('<b>(s + p) (s² + 2ζωₙ s + ωₙ²)</b>'))
        form = W.QFormLayout()
        layout.addLayout(form)
        self.inputs = []
        for label, value, step, maximum in [('Собственная частота ωₙ, рад/с', 14., 1., 500.),
                                            ('Коэффициент затухания ζ', .85, .05, 5.),
                                            ('Дополнительный полюс −p, p в 1/с', 2., .5, 500.)]:
            box = W.QDoubleSpinBox()
            box.setRange(.01, maximum)
            box.setValue(value)
            box.setSingleStep(step)
            form.addRow(label, box)
            self.inputs.append(box)
            box.valueChanged.connect(self.calculate)
        self.preview = W.QLabel()
        self.preview.setObjectName('metric')
        layout.addWidget(self.preview)
        self.note = W.QLabel()
        self.note.setWordWrap(True)
        self.note.setMinimumHeight(78)
        layout.addWidget(self.note)
        buttons = W.QDialogButtonBox()
        self.apply = buttons.addButton('Применить к обоим суставам', W.QDialogButtonBox.ButtonRole.AcceptRole)
        self.apply.setObjectName('primary')
        buttons.addButton('Отмена', W.QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.calculate()

    def calculate(self):
        self.apply.setEnabled(False)
        s = self.settings
        self.gains = design_gains(s, self.q, *(box.value() for box in self.inputs)).round(4)
        self.preview.setText('              Kp         Ki         Kd\n' + '\n'.join(
            f'Сустав {j}  ' + ' '.join(f'{v:10.4f}' for v in values)
            for j, values in enumerate(self.gains.T, 1)))
        if np.any(self.gains < 0):
            self.note.setText('Получено отрицательное усиление. При Kd < 0 увеличьте ζ или ωₙ. '
                              'Проверьте параметры двигателя и позу.')
            return
        if np.any(self.gains > 1000) or np.any(self.gains[1] == 0):
            self.note.setText('Усиление вне диапазона 0…1000 или Ki округлилось до нуля. Измените полюса.')
            return
        m = s.motors.arrays()
        hold = Dynamics(s.robot).gravity(self.q)*m['R']/(m['n']*m['kt'])
        if np.any(np.abs(hold) >= m['umax']):
            self.note.setText('Недостаточно запаса напряжения ДПТ для удержания этой позы.')
            return
        try:
            rho = sampled_radius(s, self.q, self.gains)
        except (FloatingPointError, np.linalg.LinAlgError, OverflowError):
            self.note.setText('Не удалось проверить полюса. Проверьте параметры приводов.')
            return
        if not rho < 1:
            self.note.setText(f'Спектральный радиус ρ = {rho:.6g} ≥ 1. Уменьшите частоту ωₙ '
                              'или период ПИД и повторите расчёт.')
            return
        self.note.setText(f'ρ = {rho:.6g} < 1 для связанной модели с ДПТ и дискретным ПИД. '
                          'Проверка локальная, без насыщения. Проверьте движение по всей циклограмме.')
        self.apply.setEnabled(True)
