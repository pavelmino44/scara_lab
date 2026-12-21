"""Desktop laboratory: Qt controls, live plots, editable cyclogram."""
from dataclasses import asdict
import json
from itertools import islice, takewhile
from operator import itemgetter
from pathlib import Path
import time
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg
from .paths import folder, experiment_path
from .simulation import Settings, Simulation, write_json
from .trajectory import Trajectory, load_trajectory
from .tuning_dialog import TuningDialog
from . import themes

SOURCES = {'ref': 'Задание', 'robot': 'Нелинейная', 'linear': 'Линейная'}
SOLID = QtCore.Qt.PenStyle.SolidLine
DASH = QtCore.Qt.PenStyle.DashLine


def display_samples(ts, values, limit=800):
    """Bound live paint costs. Keep real extrema in time order and both endpoints."""
    n = len(ts)
    if n <= limit:
        return ts, values
    width = (2*n+limit-1)//limit
    count = n//width
    blocks = values[:count*width].reshape(count, width)
    starts = np.arange(count)*width
    lo = starts + blocks.argmin(axis=1)
    hi = starts + blocks.argmax(axis=1)
    # Do not draw a line across a gap in the linear model.
    indices = np.column_stack((np.minimum(lo, hi), np.maximum(lo, hi))).ravel()
    indices = np.concatenate(([0], indices, np.arange(count*width, n), [n-1]))
    return ts[indices], values[indices]


class Window(W.QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.sim = Simulation(settings)
        self.loading = True
        self.running = False
        self.snapshot = None
        self.params = {}
        self.setWindowTitle('SCARA Lab · Динамика и управление')
        screen = self.screen().availableGeometry()
        self.resize(min(1580, screen.width()-30), min(1000, screen.height()-60))
        self.setMinimumSize(1150, 760)
        self.theme_colors = themes.IRIS
        self.colors = {k: self.theme_colors[k] for k in SOURCES}
        pg.setConfigOptions(antialias=True)
        root = W.QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        layout = W.QVBoxLayout(root)
        layout.setContentsMargins(12, 9, 12, 2)
        layout.setSpacing(8)
        header = W.QHBoxLayout()
        header.setSpacing(10)
        self.logo = W.QLabel()
        self.logo.setFixedSize(40, 40)
        header.addWidget(self.logo)
        self.brand = W.QLabel()
        self.brand.setObjectName('brand')
        header.addWidget(self.brand)
        divider = W.QLabel()
        divider.setObjectName('divider')
        divider.setFixedSize(1, 32)
        header.addWidget(divider)
        description = W.QVBoxLayout()
        description.setSpacing(1)
        title = W.QLabel('Двухзвенный манипулятор')
        title.setObjectName('description')
        description.addWidget(title)
        self.subtitle = W.QLabel()
        self.subtitle.setObjectName('subtitle')
        description.addWidget(self.subtitle)
        header.addLayout(description)
        header.addStretch()
        header.addWidget(W.QLabel('Управление'))
        self.mode = W.QComboBox()
        self.mode.setAccessibleName('Режим управления')
        self.mode.addItem('Циклограмма · ПИД → ДПТ', 'pid')
        self.mode.addItem('Вручную · напряжение ДПТ, В', 'voltage')
        self.mode.addItem('Вручную · момент без ДПТ, Н·м', 'torque')
        self.mode.currentIndexChanged.connect(self.change_mode)
        header.addWidget(self.mode)
        header.addSpacing(15)
        self.theme = W.QComboBox()
        self.theme.setAccessibleName('Тема оформления')
        self.theme.addItems(['Тёмная · Ирис', 'Светлая · Лён'])
        self.theme.currentIndexChanged.connect(self.apply_theme)
        header.addWidget(self.theme)
        layout.addLayout(header)
        toolbar = W.QFrame()
        toolbar.setObjectName('bar')
        bar = W.QHBoxLayout(toolbar)
        bar.setContentsMargins(7, 6, 7, 6)
        bar.setSpacing(5)
        self.tool_buttons = {}
        self.start = self.button('Пуск', self.toggle)
        self.start.setObjectName('primary')
        self.start.setMinimumWidth(86)
        bar.addWidget(self.start)
        for name, label, action in [('step', 'Один шаг', self.single_step), ('reset', 'Сброс', self.reset)]:
            self.tool_buttons[name] = self.button(label, action)
            bar.addWidget(self.tool_buttons[name])
        bar.addSpacing(15)
        bar.addWidget(W.QLabel('Скорость'))
        self.speed = W.QComboBox()
        for value in (.1, .25, .5, 1., 2., 4.):
            self.speed.addItem(f'{value:g}×', value)
        self.speed.setCurrentIndex(3)
        bar.addWidget(self.speed)
        self.rate_label = W.QLabel()
        self.rate_label.setMinimumWidth(86)
        self.rate_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.rate_label.setObjectName('rate')
        self.rate_label.setToolTip('Фактическая скорость = прошедшее модельное время / время по секундомеру. '
                                   'При 1× цикл из 8 с должен занимать 8 с, при 2× — 4 с.')
        bar.addWidget(self.rate_label)
        self.speed.currentIndexChanged.connect(self.reset_clock)
        self.reset_clock()
        bar.addStretch()
        for name, label, action in [('save', 'Сохранить настройки', self.save_settings),
                                    ('open', 'Открыть', self.load_settings),
                                    ('snapshot', 'Снимок кривых', self.take_snapshot),
                                    ('export', 'Экспорт опыта', self.export)]:
            self.tool_buttons[name] = self.button(label, action)
            bar.addWidget(self.tool_buttons[name])
        self.tool_buttons['export'].setObjectName('export')
        layout.addWidget(toolbar)
        body = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        body.setHandleWidth(9)
        self.controls = W.QTabWidget()
        self.controls.setObjectName('controls')
        self.controls.setMinimumWidth(300)
        body.addWidget(self.controls)
        self.build_robot_controls()
        self.build_motor_controls()
        self.build_pid_controls()
        self.build_manual_controls()
        center = W.QSplitter(QtCore.Qt.Orientation.Vertical)
        center.setHandleWidth(6)
        center.setMinimumWidth(465)
        robot_panel = W.QFrame()
        robot_panel.setObjectName('instrument')
        rl = W.QVBoxLayout(robot_panel)
        rl.setContentsMargins(9, 5, 9, 5)
        rl.setSpacing(3)
        self.readout = W.QLabel()
        self.readout.setObjectName('metric')
        self.arm_checks = self.source_checks(rl, 'Анимация')
        indicators = W.QHBoxLayout()
        indicators.addWidget(self.readout)
        indicators.addStretch()
        self.zone_check = W.QCheckBox('Рабочая зона')
        self.zone_check.setChecked(True)
        self.zone_check.toggled.connect(self.draw_workspace)
        indicators.addWidget(self.zone_check)
        rl.addLayout(indicators)
        self.view = pg.PlotWidget()
        self.view.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.view.setAspectLocked(True)
        self.view.setLabel('bottom', 'x', units='m')
        self.view.setLabel('left', 'y', units='m')
        self.view.showGrid(x=True, y=True, alpha=.14)
        self.zone = W.QGraphicsPathItem()
        self.zone.setZValue(-10)
        self.zone.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.view.addItem(self.zone, ignoreBounds=True)
        self.ticks = W.QGraphicsPathItem(self.zone)
        self.ticks.setAcceptedMouseButtons(QtCore.Qt.MouseButton.NoButton)
        self.guides = [pg.InfiniteLine(pos=0, angle=a) for a in (0, 90)]
        for guide in self.guides:
            guide.setZValue(-5)
            self.view.addItem(guide, ignoreBounds=True)
        self.draft_points = self.view.plot(pen=None, symbol='o', symbolSize=10)
        self.draft_points.setZValue(5)
        self.view.scene().sigMouseClicked.connect(self.plane_clicked)
        self.linear_path = self.view.plot(pen=pg.mkPen(width=1.5))
        self.path_curve = self.view.plot(pen=pg.mkPen(width=1.7))
        self.target_path = self.view.plot(pen=pg.mkPen(width=1.8, style=DASH))
        self.linear_arm = self.view.plot(pen=pg.mkPen(width=3, style=DASH), name='Линейная',
                                         symbol='o', symbolSize=10)
        self.target_arm = self.view.plot(pen=pg.mkPen(width=2.5, style=QtCore.Qt.PenStyle.DotLine),
                                         name='Задание', symbol='o', symbolSize=6)
        self.arm = self.view.plot(pen=pg.mkPen(width=12), name='Робот', symbol='o', symbolSize=20)
        self.linear_arm.setZValue(1)
        self.target_arm.setZValue(2)
        self.base = self.view.plot([0], [0], pen=None, symbol='o', symbolSize=23)
        self.base.setZValue(3)
        self.hub = self.view.plot([0], [0], pen=None, symbol='o', symbolSize=8)
        self.hub.setZValue(4)
        rl.addWidget(self.view, 1)
        self.live_note = W.QLabel('')
        self.live_note.setWordWrap(True)
        self.live_note.setObjectName('subtitle')
        rl.addWidget(self.live_note)
        center.addWidget(robot_panel)
        self.bottom = W.QTabWidget()
        center.addWidget(self.bottom)
        self.build_cycle_editor()
        self.matrices = W.QTextEdit()
        self.matrices.setReadOnly(True)
        self.matrices.setLineWrapMode(W.QTextEdit.LineWrapMode.NoWrap)
        self._matrix_text = None
        self.matrices.setStyleSheet('font-family: monospace; font-size: 13px;')
        self.bottom.addTab(self.matrices, 'Матрицы')
        self.bottom.currentChanged.connect(lambda index: self.update_matrices() if index == 1 else None)
        helpview = W.QTextBrowser()
        helpview.setHtml(self.help_html())
        self.bottom.addTab(helpview, 'Как работать')
        center.setSizes([505, 395])
        body.addWidget(center)
        self.plots = W.QTabWidget()
        self.plots.setMinimumWidth(310)
        right = W.QFrame()
        right.setObjectName('instrument')
        column = W.QVBoxLayout(right)
        column.setContentsMargins(7, 5, 7, 7)
        column.setSpacing(5)
        self.plot_checks = self.source_checks(column, 'Графики')
        key = W.QLabel('Сустав 1 — сплошная    ·    Сустав 2 — штриховая')
        key.setObjectName('subtitle')
        key.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        column.addWidget(key)
        column.addWidget(self.plots, 1)
        body.addWidget(right)
        self.build_plots()
        self.plots.currentChanged.connect(self.render_history)
        body.setSizes([320, 680, 540])
        layout.addWidget(body, 1)
        self.statusBar().showMessage('Пауза. Параметры применяются сразу; циклограмма — по кнопке.')
        self.fill_controls()
        self.loading = False
        self.apply_theme()
        self.refresh_geometry()
        self.render()
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(8)
        QtGui.QShortcut(QtGui.QKeySequence('Space'), self, activated=self.toggle)

    @staticmethod
    def button(text, fn):
        b = W.QPushButton(text)
        b.clicked.connect(fn)
        return b

    def scroll_tab(self, label):
        page = W.QWidget()
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(6, 8, 6, 8)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        self.controls.addTab(scroll, label)
        return layout

    def group(self, parent, title):
        g = W.QGroupBox(title)
        f = W.QFormLayout(g)
        f.setContentsMargins(7, 18, 7, 10)
        f.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        f.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        parent.addWidget(g)
        return f

    def spin(self, form, label, key, low, high, step=.1, decimals=3, tooltip=''):
        box = W.QDoubleSpinBox()
        box.setDecimals(decimals)
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        box.setToolTip(tooltip or label)
        box.valueChanged.connect(self.live_apply)
        form.addRow(label, box)
        self.params[key] = box
        return box

    def build_robot_controls(self):
        col = self.scroll_tab('Робот')
        self.plane = W.QComboBox()
        self.plane.setAccessibleName('Плоскость движения')
        self.plane.addItem('Вертикальная · вид сбоку', 'vertical')
        self.plane.addItem('Горизонтальная · вид сверху', 'horizontal')
        self.plane.setToolTip('Смена плоскости сохраняет позу и скорость. Для нового опыта нажмите «Сброс».')
        self.plane.currentIndexChanged.connect(self.live_apply)
        col.addWidget(self.plane)
        form = self.group(col, 'Длины звеньев')
        self.length_sliders = {}
        self.linked_lengths = False
        for key, label in [('l1', 'Первое, м'), ('l2', 'Второе, м')]:
            box = self.spin(form, label, 'robot.'+key, .1, 2, .01)
            slider = W.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(100, 2000)
            slider.setPageStep(50)
            slider.setAccessibleName(label)
            slider.valueChanged.connect(lambda mm, target=box: target.setValue(mm/1000))
            self.length_sliders[key] = slider
            form.addRow(slider)
        self.equal = W.QCheckBox('Равные длины по PDF (l₂ = l₁)')
        self.equal.toggled.connect(self.live_apply)
        form.addRow(self.equal)
        self.spin(form, 'Предел |q₂|, °', 'robot.q2_limit_deg', 1, 179, 1, 2,
                  'Симметричные упоры второго сустава. При q₂ = 0 звенья вытянуты.')
        self.reach_label = W.QLabel()
        form.addRow(self.reach_label)
        form.addRow(self.button('Подогнать масштаб', self.fit_arm))
        form = self.group(col, 'Масса и гравитация')
        self.spin(form, 'Масса m₁, кг', 'robot.m1', .1, 30, .1)
        self.spin(form, 'Масса m₂, кг', 'robot.m2', .1, 30, .1)
        self.spin(form, 'Ускорение g, м/с²', 'robot.g', 0, 20, .1)
        form = self.group(col, 'Начальное отклонение')
        form.addRow(W.QLabel('Действует после сброса.'))
        for j in (0, 1):
            self.spin(form, f'Δq{j+1}, °', f'initial_offset_deg.{j}', -180, 180, 1, 1)
        form = self.group(col, 'Линеаризация')
        self.linear_check = W.QCheckBox('Рассчитывать линейную модель')
        self.linear_check.toggled.connect(self.live_apply)
        form.addRow(self.linear_check)
        self.independent_pid = W.QCheckBox('Отдельный ПИД для каждой модели')
        self.independent_pid.setToolTip('Снимите флажок для общего напряжения. Переключение совмещает состояния.')
        self.independent_pid.toggled.connect(self.live_apply)
        form.addRow(self.independent_pid)
        self.lin_ref = W.QComboBox()
        self.lin_ref.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.lin_ref.setMinimumContentsLength(10)
        self.lin_ref.addItem('Вдоль циклограммы · LTV', 'trajectory')
        self.lin_ref.addItem('Около неподвижной точки', 'fixed')
        self.lin_ref.currentIndexChanged.connect(self.live_apply)
        form.addRow('Опорное движение', self.lin_ref)
        for j in (0, 1):
            self.spin(form, f'q*{j+1}, °', f'linear_q_deg.{j}', -360, 360, 1, 1)
        form.addRow(self.button('Совместить модели', self.sync_linear))
        form = self.group(col, 'Численное решение')
        self.spin(form, 'Макс. шаг RK4, с', 'integration_dt', .00001, .01, .0001, 5)
        self.spin(form, 'Период ПИД, с', 'control_dt', .001, .1, .001, 4)
        col.addStretch()

    def build_motor_controls(self):
        col = self.scroll_tab('ДПТ')
        info = W.QLabel('По одному ДПТ на сустав. Идеальный редуктор: ωдв = n·q̇, M = n·Kt·i.\nПараметры учебные, их можно менять.')
        info.setWordWrap(True)
        col.addWidget(info)
        specs = [('R', 'R, Ом', .05, 20, .1, 3), ('L', 'L, Гн', .001, 1, .001, 4),
                 ('kt', 'Kt, Н·м/А', .005, 2, .01, 4), ('ke', 'Ke, В·с/рад', .005, 2, .01, 4),
                 ('n', 'Редукция n', 1, 100, 1, 1), ('J', 'Jрот, кг·м²', 0, .05, .0001, 5),
                 ('b', 'bрот, Н·м·с/рад', 0, .05, .0001, 5), ('umax', '|U|max, В', 1, 200, 1, 1)]
        for j in (0, 1):
            form = self.group(col, f'Двигатель {j+1}')
            for key, label, low, high, step, dec in specs:
                self.spin(form, label, f'motors.{key}.{j}', low, high, step, dec)
        note = W.QLabel('Для энергетически согласованного ДПТ Kt = Ke в СИ. Независимые поля оставлены для исследования. Ограничение тока не моделируется.')
        note.setWordWrap(True)
        col.addWidget(note)
        col.addStretch()

    def build_pid_controls(self):
        col = self.scroll_tab('ПИД')
        col.addWidget(self.button('Рассчитать ПИД по формулам…', self.tune_pid))
        for j in (0, 1):
            form = self.group(col, f'Регулятор сустава {j+1}')
            for key, label in [('kp', 'Kp, В/рад'), ('ki', 'Ki, В/(рад·с)'), ('kd', 'Kd, В·с/рад')]:
                self.spin(form, label, f'pid.{key}.{j}', 0, 1000, 1, 4)
        form = self.group(col, 'Компенсация и ограничения')
        self.spin(form, 'Фильтр D, с', 'pid.derivative_filter', 0, 1, .005, 3)
        self.ff = W.QCheckBox('Упреждение по обратной динамике')
        self.ff.toggled.connect(self.live_apply)
        self.aw = W.QCheckBox('Защита интегратора от насыщения')
        self.aw.toggled.connect(self.live_apply)
        form.addRow(self.ff)
        form.addRow(self.aw)
        col.addWidget(self.button('Обнулить интеграторы', self.clear_pid))
        label = W.QLabel('ПИД работает в радианах. D-часть использует ошибку скорости и фильтр первого порядка. Упреждение можно отключить для изучения чистого ПИД.')
        label.setWordWrap(True)
        col.addWidget(label)
        col.addStretch()

    def build_manual_controls(self):
        col = self.scroll_tab('Ручное')
        self.manual_note = W.QLabel()
        self.manual_note.setWordWrap(True)
        col.addWidget(self.manual_note)
        self.manual_sliders = []
        for j in (0, 1):
            f = self.group(col, f'Сустав {j+1}')
            b = self.spin(f, 'Значение', f'manual.{j}', -100, 100, .1, 2)
            slider = W.QSlider(QtCore.Qt.Orientation.Horizontal)
            slider.setRange(-1000, 1000)
            slider.setTickInterval(100)
            slider.valueChanged.connect(lambda value, box=b: box.setValue(value/10))
            b.valueChanged.connect(lambda value, sl=slider: self.update_slider(sl, value))
            f.addRow(slider)
            self.manual_sliders.append(slider)
        self.zero_button = self.button('Обнулить оба воздействия', self.zero_manual)
        col.addWidget(self.zero_button)
        self.resume_pid = self.button('Возобновить ПИД', lambda: self.mode.setCurrentIndex(self.mode.findData('pid')))
        self.resume_pid.setToolTip('Продолжить действующую циклограмму с места остановки. Черновик останется в редакторе.')
        col.addWidget(self.resume_pid)
        col.addStretch()

    def sync_linear_controls(self):
        """Show the effective manual pose without copying it into the saved PID settings."""
        s = self.sim.settings
        manual = s.mode != 'pid'
        with QtCore.QSignalBlocker(self.linear_check):
            self.linear_check.setChecked(s.linear_enabled)
        self.independent_pid.setEnabled(not manual and s.linear_enabled)
        with QtCore.QSignalBlocker(self.lin_ref):
            self.lin_ref.setCurrentIndex(self.lin_ref.findData('fixed' if manual else s.linear_reference))
        self.lin_ref.setEnabled(not manual)
        self.lin_ref.setToolTip('Опора зафиксирована при входе в ручной режим.' if manual else '')
        angles = np.rad2deg(self.sim.fixed_pose) if manual else s.linear_q_deg
        for j, angle in enumerate(angles):
            box = self.params[f'linear_q_deg.{j}']
            with QtCore.QSignalBlocker(box):
                # Only the base may accumulate whole turns.
                extent = max(360., abs(float(angle))) if j == 0 else s.robot.q2_limit_deg
                box.setRange(-extent, extent)
                box.setValue(float(angle))
            box.setEnabled(not manual and s.linear_reference == 'fixed')

    def sync_mode(self):
        s = self.sim.settings
        with QtCore.QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(self.mode.findData(s.mode))
        automatic = s.mode == 'pid'
        self.controls.setTabEnabled(2, automatic)
        self.sync_linear_controls()
        self.resume_pid.setEnabled(not automatic)
        self.zero_button.setEnabled(not automatic)
        self.manual_note.setText({
            'pid': 'Работает ПИД. Для ручного ввода выберите напряжение или момент вверху окна.',
            'voltage': 'Циклограмма на паузе. ПИД отключён. Напряжения ограничены пределами ДПТ.',
            'torque': 'Циклограмма на паузе. ПИД и ДПТ отключены. Моменты приложены прямо к суставам.'
        }[s.mode])
        for j, slider in enumerate(self.manual_sliders):
            box = self.params[f'manual.{j}']
            box.setSuffix({'pid': '', 'voltage': ' В', 'torque': ' Н·м'}[s.mode])
            slider.setEnabled(not automatic)
            box.setEnabled(not automatic)

    def change_mode(self):
        if self.loading:
            return
        # A voltage must never be reused as a torque, or vice versa.
        self.zero_manual()
        self.sync_mode()
        if self.sim.settings.mode != 'pid':
            self.controls.setCurrentIndex(3)
            self.statusBar().showMessage('Циклограмма приостановлена. Ручные команды обнулены.')
        else:
            self.controls.setCurrentIndex(2)
            self.statusBar().showMessage('ПИД включён. Циклограмма продолжена с места остановки.')

    def tune_pid(self):
        if self.running:
            self.toggle()
        dialog = TuningDialog(self.sim.settings, self.sim.state[:2], self)
        if dialog.exec() != W.QDialog.DialogCode.Accepted:
            return
        for key, values in zip(('kp', 'ki', 'kd'), dialog.gains):
            for j, value in enumerate(values):
                box = self.params[f'pid.{key}.{j}']
                with QtCore.QSignalBlocker(box):
                    box.setValue(value)
        self.live_apply()
        self.clear_pid()
        self.statusBar().showMessage('Оба ПИД настроены. Интеграторы и D-фильтры сброшены. Пауза.')

    @staticmethod
    def update_slider(slider, value):
        old = slider.blockSignals(True)
        slider.setValue(round(value*10))
        slider.blockSignals(old)

    def build_cycle_editor(self):
        panel = W.QWidget()
        l = W.QVBoxLayout(panel)
        l.setContentsMargins(3, 5, 3, 5)
        l.setSpacing(5)
        self._editor_space = 'joint'
        tools = W.QHBoxLayout()
        tools.setSpacing(2)
        tools.addWidget(self.button('Загрузить', self.load_cycle))
        tools.addWidget(self.button('Сохранить', self.save_cycle))
        tools.addStretch()
        new = self.button('Новая x,y', self.new_xy)
        new.setToolTip('Очистить только черновик и включить добавление точек мышью')
        tools.addWidget(new)
        self.pick = W.QCheckBox('Точки мышью')
        self.pick.toggled.connect(self.pick_changed)
        tools.addWidget(self.pick)
        self.pick_action = W.QComboBox()
        self.pick_action.addItems(['Добавить', 'Заменить'])
        self.pick_action.setEnabled(False)
        tools.addWidget(self.pick_action)
        l.addLayout(tools)
        modebar = W.QHBoxLayout()
        modebar.setSpacing(4)
        self.input_space = W.QComboBox()
        self.input_space.addItem('Углы q₁, q₂ (°)', 'joint')
        self.input_space.addItem('Координаты x, y (м)', 'cartesian')
        self.input_space.currentIndexChanged.connect(self.change_cycle_space)
        modebar.addWidget(self.input_space)
        modebar.addWidget(W.QLabel('Локоть:'))
        self.elbow = W.QComboBox()
        self.elbow.addItem('q₂ ≥ 0', 'positive')
        self.elbow.addItem('q₂ ≤ 0', 'negative')
        self.elbow.currentIndexChanged.connect(self.invalidate_cycle_preview)
        self.elbow.setEnabled(False)
        modebar.addWidget(self.elbow)
        modebar.addStretch()
        modebar.addWidget(self.button('Рассчитать q', self.preview_cycle))
        l.addLayout(modebar)
        head = W.QHBoxLayout()
        head.setSpacing(4)
        self.interpolation = W.QComboBox()
        for label, key in [('Плавная · 5-я ст.', 'quintic'), ('Линейная', 'linear'), ('Ступенчатая', 'step')]:
            self.interpolation.addItem(label, key)
        self.loop = W.QCheckBox('Повтор')
        head.addWidget(self.interpolation)
        head.addWidget(self.loop)
        head.addStretch()
        self.presets = W.QComboBox()
        self.presets.addItems(['Плавный цикл', 'Ступень', 'Удержание'])
        head.addWidget(self.presets)
        head.addWidget(self.button('Вставить', self.cycle_preset))
        l.addLayout(head)
        self.cycle_plot = pg.PlotWidget()
        self.cycle_plot.setLabel('bottom', 'Время цикла', units='s')
        self.cycle_plot.setLabel('left', 'q*', units='°')
        self.cycle_plot.addLegend(offset=(-5, -5))
        self.cycle_curves = [self.cycle_plot.plot(pen=pg.mkPen(width=2, style=style), name=f'q{j+1}*')
                             for j, style in enumerate((SOLID, DASH))]
        self.cycle_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen(width=1))
        self.cycle_plot.addItem(self.cycle_marker)
        self.cycle_plot.setMinimumHeight(85)

        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['t, с', 'q₁*, °', 'q₂*, °'])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.verticalHeader().setMinimumWidth(28)
        self.table.itemChanged.connect(self.invalidate_cycle_preview)
        self.cycle_tables = W.QTabWidget()
        self.cycle_tables.setObjectName('editor')
        self.cycle_tables.addTab(self.table, 'Исходные точки')
        self.joint_table = W.QTableWidget(0, 3)
        self.joint_table.setHorizontalHeaderLabels(['t, с', 'q₁*, °', 'q₂*, °'])
        self.joint_table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.joint_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.joint_table.setAlternatingRowColors(True)
        self.joint_table.verticalHeader().setMinimumWidth(28)
        self.joint_table.verticalHeader().setDefaultSectionSize(24)
        self.cycle_tables.addTab(self.joint_table, 'Обобщённые q')
        self.cycle_tables.addTab(self.cycle_plot, 'График q*')
        self.cycle_tables.setTabToolTip(2, 'Показывает действующую циклограмму')
        self.cycle_tables.setMinimumHeight(112)
        self.cycle_tables.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Ignored)
        l.addWidget(self.cycle_tables, 1)
        self.cycle_message = W.QLabel('График показывает применённые углы q*.')
        self.cycle_message.setWordWrap(True)
        self.cycle_message.setObjectName('subtitle')
        l.addWidget(self.cycle_message)
        buttons = W.QHBoxLayout()
        buttons.addWidget(self.button('+ Строка', self.add_row))
        buttons.addWidget(self.button('− Строка', self.remove_row))
        buttons.addWidget(self.button('Замкнуть', self.close_cycle))
        buttons.addStretch()
        first = self.button('В начало', self.place_first)
        first.setToolTip('Применить черновик, включить ПИД, обнулить Δq и журнал, поставить обе модели в первую точку на паузе')
        buttons.addWidget(first)
        apply = self.button('Применить · ПИД', self.apply_cycle)
        apply.setObjectName('primary')
        apply.setToolTip('Включить ПИД и начать отсчёт цикла с текущей позы, сохранив время и журнал')
        buttons.addWidget(apply)
        page = W.QWidget()
        page.setStyleSheet('QPushButton { padding: 4px; font-size: 12px; }'
                           'QComboBox { padding: 2px 3px; font-size: 12px; }'
                           'QCheckBox { spacing: 4px; font-size: 12px; }')
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.setSpacing(3)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        layout.addWidget(scroll)
        layout.addLayout(buttons)
        self.bottom.addTab(page, 'Циклограмма')
        self.bottom.currentChanged.connect(self.pick_changed)
        self.interpolation.currentIndexChanged.connect(self.invalidate_cycle_preview)
        self.loop.toggled.connect(self.invalidate_cycle_preview)

    def source_checks(self, layout, panel):
        row = W.QHBoxLayout()
        row.setSpacing(8)
        checks = {}
        for source, label in SOURCES.items():
            box = W.QCheckBox(label)
            box.setAccessibleName(f'{panel} · {label}')
            box.setToolTip(f'{panel} · {label}. Скрытие не влияет на расчёт.')
            box.setChecked(True)
            box.toggled.connect(self.visibility_changed)
            checks[source] = box
            row.addWidget(box)
        row.addStretch()
        layout.addLayout(row)
        return checks

    def visibility_changed(self):
        if not self.loading:
            self.render()

    def selected(self, checks):
        return {key for key, box in checks.items() if box.isChecked()
                and (key != 'linear' or self.sim.settings.linear_enabled)}

    def update_visibility(self, *_):
        for checks in (self.arm_checks, self.plot_checks):
            checks['linear'].setEnabled(self.sim.settings.linear_enabled)
        arms = self.selected(self.arm_checks)
        for key, arm, path in [('ref', self.target_arm, self.target_path),
                               ('robot', self.arm, self.path_curve),
                               ('linear', self.linear_arm, self.linear_path)]:
            arm.setVisible(key in arms and (key != 'linear' or self.sim.linear_valid))
            path.setVisible(key in arms)
        shown = self.selected(self.plot_checks)
        for plot, hint, needs, has_ref in self.panel_hints:
            available = needs <= shown if needs else bool(shown if has_ref else shown - {'ref'})
            message = None if available else hint
            if getattr(plot, '_hint', None) != message:
                plot.setTitle(message, color=self.theme_colors['axis'])
                plot._hint = message
        for curve, required in self.visibility_items:
            curve.setVisible(required <= shown)

    def build_plots(self):
        self.curves = {}
        self.plot_pages = {}
        self.colored_curves = [(self.arm, 'robot'), (self.path_curve, 'robot'),
                               (self.target_arm, 'ref'), (self.target_path, 'ref'),
                               (self.linear_arm, 'linear'), (self.linear_path, 'linear')]
        self.colored_curves.extend((curve, 'ref') for curve in self.cycle_curves)
        self.snapshot_curves = []
        self.plot_widgets = []
        self.visibility_items = []
        self.panel_hints = []
        specs = [
            ('Движение', [('Углы', '°', 'q_rad', 'q_linear_rad', 'q_ref_rad'),
                          ('Скорости', '°/с', 'v_rad_s', 'v_linear_rad_s', 'v_ref_rad_s')]),
            ('ДПТ', [('Напряжение', 'В', 'u_V', 'u_linear_V', None),
                     ('Ток якоря', 'А', 'i_A', 'i_linear_A', None),
                     ('Момент', 'Н·м', 'tau_Nm', 'tau_linear_Nm', None)]),
            ('Ошибки', [('Задание − модель', '°', 'error_rad', 'error_linear_rad', None),
                        ('Нелинейная − линейная', '°', 'linear_difference', None, None)])]
        for tab_title, panels in specs:
            page = W.QWidget()
            box = W.QVBoxLayout(page)
            box.setContentsMargins(3, 3, 3, 3)
            for title, unit, robot, linear, ref in panels:
                plot = pg.PlotWidget()
                plot.setLabel('bottom', 't', units='s')
                plot.setLabel('left', title, units=unit)
                plot.showGrid(x=True, y=True, alpha=.18)
                self.plot_widgets.append(plot)
                self.plot_pages[plot] = page
                angle = unit.startswith('°')
                if robot == 'q_rad':
                    self.angle_plot = plot
                for source, field in [('robot', robot), ('linear', linear), ('ref', ref)]:
                    if not field:
                        continue
                    diff = field == 'linear_difference'
                    required = {'robot', 'linear'} if diff else {source}
                    for j, style in enumerate((SOLID, DASH), 1):
                        curve = plot.plot(pen=pg.mkPen(width={'robot':3,'linear':2,'ref':1}[source], style=style))
                        self.curves[field, j] = (curve, angle)
                        self.plot_pages[curve] = page
                        self.visibility_items.append((curve, required))
                        snap = plot.plot(pen=pg.mkPen(width=1, style=style))
                        for line in (curve, snap):
                            self.colored_curves.append((line, 'diff' if diff else source))
                        snap.setOpacity(.38)
                        self.snapshot_curves.append((snap, field, j, angle))
                        self.visibility_items.append((snap, required))
                hint = ('Включите обе модели' if robot == 'linear_difference'
                        else 'Выберите источник' if ref else 'Выберите модель')
                needs = {'robot', 'linear'} if robot == 'linear_difference' else None
                self.panel_hints.append((plot, hint, needs, ref is not None))
                box.addWidget(plot, 1)
            self.plots.addTab(page, tab_title)

    def apply_theme(self):
        c = self.theme_colors = themes.THEMES[self.theme.currentIndex()]
        self.colors = {key: c[key] for key in SOURCES}
        self.setPalette(themes.palette(c))
        self.setStyleSheet(themes.stylesheet(c))
        logo = themes.icon('logo', c, 40)
        self.logo.setPixmap(logo.pixmap(self.logo.size(), self.devicePixelRatioF()))
        self.setWindowIcon(logo)
        self.brand.setText(f'SCARA <font color="{c["accent"]}">LAB</font>')
        for name, button in self.tool_buttons.items():
            button.setIcon(themes.icon(name, c))
        self.start.setIcon(themes.icon('pause' if self.running else 'play', c))
        for index, name in enumerate(('moon', 'sun')):
            self.theme.setItemIcon(index, themes.icon(name, c))
        for plot in [self.view, self.cycle_plot, *self.plot_widgets]:
            plot.setBackground(c['plot'])
            for name in ('bottom', 'left'):
                axis = plot.getAxis(name)
                axis.setPen(c['grid'])
                axis.setTextPen(c['axis'])
                axis.setLabel(axis.labelText, units=axis.labelUnits, color=c['axis'])
            item = plot.getPlotItem()
            item.titleLabel.setText(item.titleLabel.text, color=c['axis'])
            if item.legend:
                item.legend.setLabelTextColor(c['axis'])
        for group in (self.arm_checks, self.plot_checks):
            for source, check in group.items():
                check.setStyleSheet(themes.legend_style(c, source))
        for curve, source in self.colored_curves:
            pen = pg.mkPen(curve.opts['pen'])
            color = c[source]
            pen.setColor(QtGui.QColor(color))
            if curve is self.arm:
                pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
            curve.setPen(pen)
            if curve.opts.get('symbol'):
                curve.setSymbolPen(pg.mkPen(color, width=3 if curve is self.arm else 1))
                curve.setSymbolBrush(c['plot'] if curve is self.arm else color)
        self.base.setSymbolBrush(c['plot'])
        self.base.setSymbolPen(pg.mkPen(c['axis'], width=3))
        self.hub.setSymbolPen(c['accent'])
        self.hub.setSymbolBrush(c['accent'])
        for guide in self.guides:
            guide.setPen(pg.mkPen(c['grid'], width=1))
            guide.setOpacity(.55)
        self.cycle_marker.setPen(c['accent'])
        self.draft_points.setSymbolPen(pg.mkPen(c['plot'], width=1.5))
        self.draft_points.setSymbolBrush(c['mark'])
        self.draw_workspace()
        self.render()

    def draw_workspace(self):
        robot = self.sim.settings.robot
        path = QtGui.QPainterPath()
        path.setFillRule(QtCore.Qt.FillRule.OddEvenFill)
        for radius in (robot.l1 + robot.l2, robot.inner_radius):
            if radius:
                path.addEllipse(QtCore.QPointF(), radius, radius)
        self.zone.setPath(path)
        c = self.theme_colors
        rim = QtGui.QColor(c['zone'])
        rim.setAlpha(160)
        self.zone.setPen(pg.mkPen(rim, width=1.2))
        fill = QtGui.QColor(c['zone'])
        fill.setAlpha(20)
        self.zone.setBrush(fill)
        # Rebuild the scale only on geometry, visibility or palette changes.
        ticks = QtGui.QPainterPath()
        radius = robot.l1 + robot.l2
        for deg in range(0, 360, 5):
            angle = np.deg2rad(deg)
            point = QtCore.QPointF(radius*np.cos(angle), radius*np.sin(angle))
            ticks.moveTo(point * (1. if deg % 30 else .97))
            ticks.lineTo(point * (1.021 if deg % 30 else 1.047))
        self.ticks.setPath(ticks)
        self.ticks.setPen(pg.mkPen(rim, width=1.2))
        self.zone.setVisible(self.zone_check.isChecked())

    def sync_plane(self):
        robot = self.sim.settings.robot
        with QtCore.QSignalBlocker(self.plane):
            self.plane.setCurrentIndex(self.plane.findData(robot.plane))
        vertical = robot.plane == 'vertical'
        self.params['robot.g'].setEnabled(vertical)
        self.params['robot.g'].setToolTip('Ускорение свободного падения' if vertical else
                                          'Сохранено для вертикальной плоскости')
        view = (f'Вид сбоку  ·  g = {robot.g:g} м/с² вниз' if vertical else
                'Вид сверху  ·  гравитационные моменты равны нулю')
        self.subtitle.setText(view + ('  ·  Линеаризация' if self.sim.settings.linear_enabled else ''))

    def fill_controls(self):
        self.loading = True
        data = self.sim.settings.to_dict()
        for key, box in self.params.items():
            val = data
            for part in key.split('.'):
                val = val[int(part)] if part.isdigit() else val[part]
            box.setValue(float(val))
        s = self.sim.settings
        self.linked_lengths = False
        self.sync_plane()
        self.sync_lengths()
        self.fit_arm()
        self.sync_mode()
        self.independent_pid.setChecked(s.independent_pid)
        self.ff.setChecked(s.pid.feedforward)
        self.aw.setChecked(s.pid.antiwindup)
        self.pick.setChecked(False)
        self.fill_cycle(s.trajectory)
        self.loading = False

    def collect_settings(self):
        data = self.sim.settings.to_dict()
        for key, box in self.params.items():
            # Locked boxes display the manual pose. Keep the PID values at full precision.
            if key.startswith('linear_q_deg.') and (data['mode'] != 'pid' or box is not self.sender()):
                continue
            parts = key.split('.')
            obj = data
            for part in parts[:-1]:
                obj = obj[int(part)] if part.isdigit() else obj[part]
            last = int(parts[-1]) if parts[-1].isdigit() else parts[-1]
            obj[last] = box.value()
        if self.equal.isChecked():
            data['robot']['l2'] = data['robot']['l1']
        data['robot']['plane'] = self.plane.currentData()
        data['mode'] = self.mode.currentData()
        data['independent_pid'] = self.independent_pid.isChecked()
        data['linear_enabled'] = self.linear_check.isChecked()
        if self.sim.settings.mode == 'pid':
            data['linear_reference'] = self.lin_ref.currentData()
            if data['linear_reference'] == 'fixed' and self.sim.settings.linear_reference != 'fixed':
                if abs(data['linear_q_deg'][1]) > data['robot']['q2_limit_deg']:
                    data['linear_q_deg'][1] = float(np.rad2deg(self.sim.state[1]))
        data['pid']['feedforward'] = self.ff.isChecked()
        data['pid']['antiwindup'] = self.aw.isChecked()
        return Settings.from_dict(data)

    def live_apply(self, *_):
        if self.loading:
            return
        try:
            previous = self.sim.settings.robot
            settings = self.collect_settings()
            self.sim.apply_settings(settings)
            self.sync_plane()
            self.linked_lengths = self.equal.isChecked()
            self.sync_lengths()
            robot = settings.robot
            limit_changed = previous.q2_limit_deg != robot.q2_limit_deg
            if limit_changed or (previous.l1, previous.l2) != (robot.l1, robot.l2):
                if limit_changed or self._editor_space == 'cartesian':
                    try:
                        self.show_joint_points(self.editor_trajectory())
                    except ValueError as exc:
                        self.joint_table.setRowCount(0)
                        self.cycle_message.setText(str(exc))
                if robot.l1+robot.l2 > self.visible_reach:
                    self.fit_arm()
            self.sync_linear_controls()
            self.refresh_geometry()
            self.statusBar().showMessage(f'Параметры применены при t = {self.sim.t:.2f} с.')
            self.render()
        except (ValueError, FloatingPointError) as exc:
            # Restore rejected geometry/pose edits without touching the draft.
            self.sync_plane()
            self.sync_lengths()
            self.sync_linear_controls()
            for key, value in [('robot.q2_limit_deg', previous.q2_limit_deg),
                               ('initial_offset_deg.1', self.sim.settings.initial_offset_deg[1])]:
                box = self.params[key]
                with QtCore.QSignalBlocker(box):
                    box.setValue(value)
            self.statusBar().showMessage(str(exc))

    def sync_lengths(self):
        robot = self.sim.settings.robot
        with QtCore.QSignalBlocker(self.equal):
            self.equal.setChecked(self.linked_lengths)
        for key, slider in self.length_sliders.items():
            box = self.params['robot.'+key]
            with QtCore.QSignalBlocker(box), QtCore.QSignalBlocker(slider):
                box.setValue(getattr(robot, key))
                slider.setValue(round(1000*box.value()))
            for widget in (box, slider):
                widget.setEnabled(key == 'l1' or not self.linked_lengths)
        lo, hi = robot.inner_radius, robot.l1+robot.l2
        self.reach_label.setText(f'Радиус захвата  {lo:.3f} – {hi:.3f} м')

    def fit_arm(self):
        robot = self.sim.settings.robot
        self.visible_reach = robot.l1+robot.l2
        radius = self.visible_reach*1.12
        self.view.setRange(xRange=(-radius, radius), yRange=(-radius, radius), padding=.01)

    def refresh_geometry(self):
        self.draw_workspace()
        tr = self.sim.settings.trajectory
        ts = np.linspace(0, tr.duration, 501)
        qs = np.array([tr.sample(t)[0] for t in ts])
        tips = np.array([self.sim.model.forward(q)[-1] for q in qs])
        self.target_path.setData(tips[:, 0], tips[:, 1])
        for j, curve in enumerate(self.cycle_curves):
            curve.setData(ts, np.rad2deg(qs[:, j]))
        self.cycle_plot.setXRange(0, tr.duration)

    def fill_cycle(self, tr):
        old = self.input_space.blockSignals(True)
        self.input_space.setCurrentIndex(self.input_space.findData(tr.coordinate_space))
        self.input_space.blockSignals(old)
        self._editor_space = tr.coordinate_space
        old = self.elbow.blockSignals(True)
        self.elbow.setCurrentIndex(self.elbow.findData(tr.elbow))
        self.elbow.blockSignals(old)
        self.update_cycle_headers()
        self.write_cycle_points(tr.points)
        self.interpolation.setCurrentIndex(self.interpolation.findData(tr.interpolation))
        self.loop.setChecked(tr.loop)
        tr.rebuild(self.sim.settings.robot)
        self.show_joint_points(tr)
        self.cycle_tables.setCurrentIndex(0)

    def dialog_path(self, name, filename=''):
        try:
            return str(folder(name)/filename)
        except OSError as exc:
            self.statusBar().showMessage(f'Папка {name} недоступна. Выберите другую папку. {exc}')
            return str(Path.home()/filename)

    def save_cycle(self):
        try:
            tr = self.editor_trajectory()
            path, _ = W.QFileDialog.getSaveFileName(self, 'Сохранить циклограмму',
                                                        self.dialog_path('cyclograms', 'cyclogram.json'), 'JSON (*.json)')
            if path:
                write_json(path, asdict(tr))
                self.statusBar().showMessage(f'Сохранена циклограмма из редактора · {path}')
        except (ValueError, OSError, TypeError) as exc:
            W.QMessageBox.warning(self, 'Ошибка сохранения циклограммы', str(exc))

    def load_cycle(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Загрузить циклограмму', self.dialog_path('cyclograms'), 'JSON (*.json)')
        if not path:
            return
        try:
            tr = load_trajectory(path, self.sim.settings.robot)
        except (ValueError, OSError, TypeError, OverflowError) as exc:
            W.QMessageBox.warning(self, 'Ошибка загрузки циклограммы', str(exc))
            return
        self.pick.setChecked(False)
        self.fill_cycle(tr)
        self.cycle_message.setText('Загружен черновик. Проверьте точки и нажмите «Применить · ПИД».')
        self.statusBar().showMessage(f'Открыта циклограмма · {path}')

    def new_xy(self):
        self.joint_table.setRowCount(0)
        self._editor_space = 'cartesian'
        with QtCore.QSignalBlocker(self.input_space):
            self.input_space.setCurrentIndex(self.input_space.findData('cartesian'))
        self.update_cycle_headers()
        self.table.setRowCount(0)
        self.loop.setChecked(False)
        self.pick_action.setCurrentIndex(0)
        self.pick.setChecked(True)
        self.pick_changed()

    def pick_changed(self):
        if self.pick.isChecked() and self._editor_space != 'cartesian':
            self.input_space.setCurrentIndex(self.input_space.findData('cartesian'))
            if self._editor_space != 'cartesian':
                self.pick.setChecked(False)
                return
        active = self.pick.isChecked() and self.bottom.currentIndex() == 0
        self.pick_action.setEnabled(active)
        if not self.pick.isChecked() and self.cycle_message.text().startswith('Щёлкните'):
            self.cycle_message.setText('Проверьте углы или примените циклограмму.')
        self.view.viewport().setCursor(QtCore.Qt.CursorShape.CrossCursor if active else QtCore.Qt.CursorShape.ArrowCursor)
        if active:
            self.cycle_tables.setCurrentIndex(0)
            self.cycle_message.setText('Щёлкните на плоскости. Розовые точки — черновик.')
        self.update_markers()

    def update_markers(self):
        if not self.pick.isChecked() or self._editor_space != 'cartesian' or self.bottom.currentIndex() != 0:
            self.draft_points.clear()
            return
        xy = []
        for r in range(self.table.rowCount()):
            try:
                pair = [float(self.table.item(r, c).text().replace(',', '.')) for c in (1, 2)]
                if np.all(np.isfinite(pair)):
                    xy.append(pair)
            except (ValueError, AttributeError):
                continue
        if xy:
            self.draft_points.setData(*np.asarray(xy).T)
        else:
            self.draft_points.clear()

    def plane_clicked(self, event):
        if (not self.pick.isChecked() or self.bottom.currentIndex() != 0 or
                event.button() != QtCore.Qt.MouseButton.LeftButton or event.double()):
            return
        vb = self.view.getViewBox()
        if vb.sceneBoundingRect().contains(event.scenePos()):
            p = vb.mapSceneToView(event.scenePos())
            self.put_xy(p.x(), p.y())

    def put_xy(self, x, y):
        if self._editor_space != 'cartesian':
            return
        n = self.table.rowCount()
        replace = self.pick_action.currentIndex() == 1
        try:
            self.sim.model.inverse_kinematics([x, y], self.elbow.currentData())
            if replace:
                r = self.table.currentRow()
                if r < 0:
                    raise ValueError('Выберите строку в таблице для замены точки.')
            else:
                r = n-1 if self.loop.isChecked() and n >= 2 else n
                t = float(self.table.item(r-1, 0).text().replace(',', '.')) + 2 if r else 0.
                if r < n:
                    closing_time = float(self.table.item(r, 0).text().replace(',', '.')) + 2.
                if not np.isfinite(t) or (r < n and not np.isfinite(closing_time)):
                    raise ValueError('Проверьте время в таблице.')
        except (ValueError, AttributeError) as exc:
            self.cycle_message.setText(str(exc))
            return
        with QtCore.QSignalBlocker(self.table):
            if not replace:
                self.table.insertRow(r)
                self.table.setItem(r, 0, W.QTableWidgetItem(f'{t:.12g}'))
                if r < n:
                    self.table.setItem(n, 0, W.QTableWidgetItem(f'{closing_time:.12g}'))
            rows = [r]
            if replace and self.loop.isChecked() and r in (0, n-1):
                rows = [0, n-1]
            for i in rows:
                for c, value in enumerate((x, y), 1):
                    self.table.setItem(i, c, W.QTableWidgetItem(f'{value:.12g}'))
        self.cycle_tables.setCurrentIndex(0)
        self.table.setCurrentCell(r, 1)
        self.invalidate_cycle_preview()
        self.cycle_message.setText(f'Точка {r+1} · x = {x:.4f} м, y = {y:.4f} м. Черновик.')

    def close_cycle(self):
        try:
            points = self.read_cycle_points()
            if len(points) < 2:
                raise ValueError('Для замыкания добавьте минимум две точки.')
            if points[-1][1:] != points[0][1:]:
                points.append([points[-1][0]+2, *points[0][1:]])
                self.write_cycle_points(points)
            self.loop.setChecked(True)
            self.invalidate_cycle_preview()
        except ValueError as exc:
            self.cycle_message.setText(str(exc))

    def update_cycle_headers(self):
        cartesian = self._editor_space == 'cartesian'
        self.table.setHorizontalHeaderLabels(['t, с', 'x*, м', 'y*, м'] if cartesian
                                            else ['t, с', 'q₁*, °', 'q₂*, °'])
        self.elbow.setEnabled(cartesian)
        if not cartesian:
            self.pick.setChecked(False)

    def write_cycle_points(self, points):
        old = self.table.blockSignals(True)
        self.table.setRowCount(len(points))
        for r, row in enumerate(points):
            for c, value in enumerate(row):
                self.table.setItem(r, c, W.QTableWidgetItem(f'{value:.12g}'))
        self.table.blockSignals(old)
        self.update_markers()

    def read_cycle_points(self):
        try:
            return [[float(self.table.item(r, c).text().replace(',', '.')) for c in range(3)]
                    for r in range(self.table.rowCount())]
        except (ValueError, AttributeError) as exc:
            raise ValueError('Заполните все ячейки циклограммы числами.') from exc

    def editor_trajectory(self):
        tr = Trajectory(self.read_cycle_points(), self.interpolation.currentData(),
                        self.loop.isChecked(), self._editor_space, self.elbow.currentData())
        tr.rebuild(self.sim.settings.robot)
        return tr

    def show_joint_points(self, tr):
        points = tr.joint_points()
        self.joint_table.setRowCount(len(points))
        for r, row in enumerate(points):
            for c, value in enumerate(row):
                self.joint_table.setItem(r, c, W.QTableWidgetItem(f'{value:.8g}'))
        self.cycle_message.setText('x, y → q рассчитаны. Между точками интерполируются углы.' if tr.coordinate_space == 'cartesian'
                                   else 'График показывает применённые углы q*.')

    def invalidate_cycle_preview(self, *_):
        self.joint_table.setRowCount(0)
        self.update_markers()
        self.cycle_message.setText('Черновик изменён. Проверьте углы или примените циклограмму.')

    def change_cycle_space(self, *_):
        target = self.input_space.currentData()
        if target == self._editor_space:
            return
        if not self.table.rowCount():
            self._editor_space = target
            self.update_cycle_headers()
            self.invalidate_cycle_preview()
            return
        try:
            tr = self.editor_trajectory()
            if target == 'cartesian':
                model = self.sim.model
                points = [[row[0], *model.forward(np.deg2rad(row[1:]))[-1]] for row in tr.points]
                sign = 'positive' if np.sin(np.deg2rad(tr.points[0][2])) >= 0 else 'negative'
                self.elbow.setCurrentIndex(self.elbow.findData(sign))
            else:
                points = tr.joint_points()
            self._editor_space = target
            self.update_cycle_headers()
            self.write_cycle_points(points)
            self.invalidate_cycle_preview()
            self.cycle_tables.setCurrentIndex(0)
        except ValueError as exc:
            old = self.input_space.blockSignals(True)
            self.input_space.setCurrentIndex(self.input_space.findData(self._editor_space))
            self.input_space.blockSignals(old)
            W.QMessageBox.warning(self, 'Проверьте циклограмму', str(exc))

    def preview_cycle(self):
        try:
            self.show_joint_points(self.editor_trajectory())
            self.cycle_tables.setCurrentIndex(1)
        except ValueError as exc:
            W.QMessageBox.warning(self, 'Обратная кинематика', str(exc))

    def add_row(self):
        n = self.table.rowCount()
        self.table.insertRow(n)
        try:
            row = [float(self.table.item(n-1, c).text().replace(',', '.')) for c in range(3)]
            row[0] += 2
        except (ValueError, AttributeError):
            pair = self.sim.model.forward(self.sim.state[:2])[-1] if self._editor_space == 'cartesian' else [20., 60.]
            row = [float(n*2), *pair]
        for c, value in enumerate(row):
            self.table.setItem(n, c, W.QTableWidgetItem(f'{value:g}'))

    def remove_row(self):
        if self.table.rowCount() > (0 if self.pick.isChecked() else 2):
            row = self.table.currentRow()
            self.table.removeRow(row if row >= 0 else self.table.rowCount()-1)
            self.invalidate_cycle_preview()

    def cycle_preset(self):
        space, elbow = self._editor_space, self.elbow.currentData()
        key = self.presets.currentIndex()
        if key == 0:
            tr = Trajectory()
        elif key == 1:
            tr = Trajectory([[0, 20, 60], [1, 50, 20], [5, 50, 20]], 'step', False)
        else:
            q = np.rad2deg(self.sim.state[:2])
            tr = Trajectory([[0, *q], [10, *q]], 'quintic', False)
        if space == 'cartesian':
            points = [[row[0], *self.sim.model.forward(np.deg2rad(row[1:]))[-1]] for row in tr.points]
            tr = Trajectory(points, tr.interpolation, tr.loop, 'cartesian', elbow)
        try:
            tr.rebuild(self.sim.settings.robot)
        except ValueError as exc:
            self.cycle_message.setText(str(exc))
            return
        self.fill_cycle(tr)
        self.invalidate_cycle_preview()
        self.statusBar().showMessage('Шаблон вставлен. Нажмите «Применить · ПИД».')

    def apply_cycle(self):
        self.commit_cycle(False)

    def place_first(self):
        self.commit_cycle(True)

    def commit_cycle(self, at_start):
        try:
            tr = self.editor_trajectory()
            s = self.collect_settings()
            s.trajectory = tr
            s.mode = 'pid'
            s.manual = [0., 0.]
            if at_start:
                s.initial_offset_deg = [0., 0.]
                s.linear_enabled = self.sim.pid_linear_enabled
                fresh = Simulation(s)
                if self.running:
                    self.toggle()
                self.sim = fresh
                self.reset_clock()
            else:
                self.sim.apply_settings(s, restart_trajectory=True)
            for j in (0, 1):
                for key in (('manual', 'initial_offset_deg') if at_start else ('manual',)):
                    box = self.params[f'{key}.{j}']
                    with QtCore.QSignalBlocker(box):
                        box.setValue(0)
                self.update_slider(self.manual_sliders[j], 0)
            self.sync_mode()
            self.pick.setChecked(False)
            self.show_joint_points(self.sim.settings.trajectory)
            self.refresh_geometry()
            self.render()
            self.statusBar().showMessage('Первая точка · ПИД включён, Δq = 0, t = 0. Нажмите «Пуск».'
                                         if at_start else 'ПИД включён. Новый цикл с текущей позы.')
        except (ValueError, AttributeError) as exc:
            W.QMessageBox.warning(self, 'Проверьте циклограмму', str(exc))

    def toggle(self):
        self.running = not self.running
        self.start.setText('Пауза' if self.running else 'Пуск')
        self.start.setIcon(themes.icon('pause' if self.running else 'play', self.theme_colors))
        self.reset_clock()
        if not self.running:
            self.render()

    def reset(self):
        self.sim.reset()
        self.sync_linear_controls()
        self.reset_clock()
        self.render()
        self.statusBar().showMessage('Новый опыт: время и журнал обнулены; параметры сохранены.')

    def single_step(self):
        if self.running:
            self.toggle()
        self.safe_step()
        self.render()

    def safe_step(self):
        try:
            self.sim.step()
            return True
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if self.running:
                self.toggle()
            W.QMessageBox.warning(self, 'Моделирование остановлено', str(exc))
            return False

    def reset_clock(self, *_):
        # A speed change starts a new timing interval; never replay debt at the old rate.
        self.last_wall = self.measure_wall = time.perf_counter()
        self.last_render = self.last_plot = 0.
        self.measure_sim = self.sim.t
        self.budget = 0.
        self.actual_rate = None
        self.rate_label.setText('Факт —' if self.running else 'Пауза')

    def tick(self):
        if not self.running:
            return
        now = time.perf_counter()
        rate = self.speed.currentData()
        dt = self.sim.settings.control_dt
        elapsed = max(0., now-self.last_wall)
        self.last_wall = now
        # Wall time sets the number of complete samples. Cap catch-up after a stall,
        # without skipping any plant integration or controller updates.
        self.budget = min(self.budget + elapsed*rate, max(.25*rate, 2*dt))
        deadline = now + .014
        while self.budget + 1e-12 >= dt:
            if not self.safe_step():
                return
            self.budget = max(0., self.budget-dt)
            if time.perf_counter() >= deadline:
                break

        elapsed = now-self.measure_wall
        if elapsed >= max(1., 2*dt/rate):
            self.actual_rate = (self.sim.t-self.measure_sim)/elapsed
            self.measure_sim, self.measure_wall = self.sim.t, now
            self.rate_label.setText(f'Факт {self.actual_rate:.2f}×')
        # When behind, give computation priority over repainting the same signals.
        behind = self.budget >= max(dt, rate*.025)
        if now-self.last_render >= (.08 if behind else .04):
            graphs_due = now-self.last_plot >= (.20 if behind else .10)
            self.render(history=graphs_due)
            self.last_render = now
            if graphs_due:
                self.last_plot = now

    @staticmethod
    def values(rows, key, j):
        if key == 'linear_difference':
            return (Window.values(rows, 'q_rad', j)-Window.values(rows, 'q_linear_rad', j))
        return np.fromiter(map(itemgetter(f'{key}_{j}'), rows), dtype=float, count=len(rows))

    def render_history(self, *_):
        sim = self.sim
        # Restrict work to the visible time window, even across control period changes.
        left = max(0., sim.t-20.)
        rows = list(takewhile(lambda row: row['t_s'] >= left, reversed(sim.history)))
        rows.reverse()
        if not rows:
            return
        active = self.plots.currentWidget()
        ts = np.fromiter(map(itemgetter('t_s'), rows), dtype=float, count=len(rows))
        for (key, j), (curve, angular) in self.curves.items():
            if self.plot_pages[curve] is not active or not curve.isVisible():
                continue
            vals = self.values(rows, key, j)
            x, y = display_samples(ts, vals) if self.running else (ts, vals)
            curve.setData(x, np.rad2deg(y) if angular else y, connect='finite')
        for plot in self.plot_widgets:
            if self.plot_pages[plot] is active:
                plot.setXRange(left, max(5., sim.t), padding=.01)

    def render(self, history=True):
        sim = self.sim
        self.update_visibility()
        q = sim.state[:2]
        qr, _, _ = sim.reference(sim.t)
        for curve, angles in [(self.arm, q), (self.target_arm, qr)]:
            xy = sim.model.forward(angles)
            curve.setData(xy[:, 0], xy[:, 1])
        if sim.settings.linear_enabled and sim.linear_valid:
            xy = sim.model.forward(sim.state[6:8])
            self.linear_arm.setData(xy[:, 0], xy[:, 1])
        else:
            self.linear_arm.clear()
        # Refresh the tip traces with the arm, even between graph repaints.
        stride = max(1, round(.02/sim.settings.control_dt))
        recent = islice(reversed(sim.history), 0, stride*1001, stride)
        trace = list(takewhile(lambda row: row['t_s'] >= sim.t-20., recent))
        trace.reverse()
        for path, xkey, ykey in ((self.path_curve, 'x_m', 'y_m'),
                                (self.linear_path, 'x_linear_m', 'y_linear_m')):
            if path.isVisible():
                path.setData([r[xkey] for r in trace], [r[ykey] for r in trace], connect='finite')
        if history:
            self.render_history()
        arms = self.selected(self.arm_checks)
        readings = [('robot', q), ('linear', sim.state[6:8]), ('ref', qr)]
        readout = f't = {sim.t:.2f} с'
        for key, angles in readings:
            if key in arms and (key != 'linear' or sim.linear_valid):
                deg = np.rad2deg(angles)
                readout += (f' &nbsp; <font color="{self.colors[key]}">q₁ {deg[0]:.1f}°'
                            f' &nbsp; q₂ {deg[1]:.1f}°</font>')
                break
        self.readout.setText(readout)
        elapsed = sim.trajectory_time(sim.t)
        tr = sim.settings.trajectory
        phase = elapsed % tr.duration if tr.loop else min(elapsed, tr.duration)
        self.cycle_marker.setValue(phase)
        mode = {'pid': 'ПИД → ДПТ', 'voltage': 'Ручное напряжение', 'torque': 'Прямой момент'}[sim.settings.mode]
        note = mode
        if abs(q[1]) >= sim.settings.robot.q2_limit:
            note += f'  ·  Упор q₂ = {np.rad2deg(q[1]):+.2f}°'
        if sim.settings.mode != 'pid':
            note += f'  ·  Циклограмма на паузе ({phase:.2f} с)'
            if sim.settings.linear_enabled:
                note += '  ·  Опора фиксирована'
        if self.snapshot:
            note += '\nБледные линии — снимок предыдущего опыта.'
        if sim.settings.linear_enabled and not sim.linear_valid:
            note += '\nСравнение остановлено (разница > 30° или численный сбой). Нажмите «Совместить модели».'
        elif sim.settings.linear_enabled and np.max(np.abs(sim.state.reshape(2, 6)[:, :2]-sim.linear_reference(sim.t)[0])) > .3:
            note += '\nОтклонение от опоры > 0.3 рад: точность линеаризации может быть низкой.'
        if sim.history[-1]['saturated']:
            note += '\nДостигнут предел напряжения ДПТ.'
        if self.actual_rate is not None and self.actual_rate < .93*self.speed.currentData() and self.budget >= sim.settings.control_dt:
            note += '\nРасчёт медленнее заданной скорости; физический шаг сохранён.'
        self.live_note.setText(note)
        if history and self.bottom.currentIndex() == 1:
            self.update_matrices()

    def update_matrices(self):
        s, model = self.sim.settings, self.sim.model
        q, v, a = self.sim.linear_reference(self.sim.t)
        A1, A2, A3 = model.linearize(q, v, a)
        A, B = model.state_matrices(q, v, a, s.motors if s.mode != 'torque' else None)
        nptext = lambda x: np.array2string(x, precision=4, suppress_small=True, max_line_width=100)
        text = f'Опора q*: {np.rad2deg(q).round(3)} °\n'
        for name, val in [('A1 · робот', A1), ('A2 · робот', A2), ('A3 · робот', A3),
                          ('A · пространство состояний', A), ('B · вход', B)]:
            text += f'\n{name}\n{nptext(val)}\n'
        text += '\nСостояние: [Δq1, Δq2, Δv1, Δv2'+(', Δi1, Δi2]' if s.mode != 'torque' else ']')
        text += '\nВход: '+('ΔU, В' if s.mode != 'torque' else 'ΔM, Н·м')
        text += '\nСобственные значения замороженной A:\n'+nptext(np.linalg.eigvals(A))
        text += '\nПИД в эти матрицы не включён. Для LTV собственные значения не являются общим критерием устойчивости.'
        if text == self._matrix_text:
            return
        self._matrix_text = text
        vertical = self.matrices.verticalScrollBar()
        horizontal = self.matrices.horizontalScrollBar()
        y, x = vertical.value(), horizontal.value()
        cursor = self.matrices.textCursor()
        start, end = cursor.anchor(), cursor.position()
        self.matrices.setPlainText(text)
        if start != end:
            cursor = self.matrices.textCursor()
            cursor.setPosition(min(start, len(text)))
            cursor.setPosition(min(end, len(text)), QtGui.QTextCursor.MoveMode.KeepAnchor)
            self.matrices.setTextCursor(cursor)
        vertical.setValue(y)
        horizontal.setValue(x)

    def sync_linear(self):
        self.sim.sync_linear()
        self.render()

    def clear_pid(self):
        self.sim.reset_controllers()
        self.sim.events.append({'t_s': self.sim.t, 'kind': 'pid_reset'})
        self.statusBar().showMessage('Интеграторы и D-фильтры обнулены.')

    def zero_manual(self):
        self.loading = True
        for j in (0, 1):
            self.params[f'manual.{j}'].setValue(0)
        self.loading = False
        self.live_apply()

    def take_snapshot(self):
        if self.snapshot is not None:
            self.snapshot = None
            for curve, *_ in self.snapshot_curves:
                curve.clear()
            self.render()
            self.statusBar().showMessage('Снимок удалён.')
            return
        self.snapshot = {'rows': list(self.sim.history), 'settings': self.sim.settings.to_dict()}
        rows = self.snapshot['rows']
        stride = max(1, len(rows)//2000)
        rows = rows[::stride]
        ts = [r['t_s'] for r in rows]
        for curve, key, j, angular in self.snapshot_curves:
            vals = self.values(rows, key, j)
            curve.setData(ts, np.rad2deg(vals) if angular else vals, connect='finite')
        self.render()
        self.statusBar().showMessage('Снимок сохранён. Измените параметры, сбросьте время и сравните новый прогон.')

    def save_settings(self):
        path, _ = W.QFileDialog.getSaveFileName(self, 'Сохранить параметры',
                                                   self.dialog_path('settings', 'scara_settings.json'), 'JSON (*.json)')
        if path:
            try:
                write_json(path, self.sim.settings.to_dict())
                self.statusBar().showMessage(f'Сохранено: {path}')
            except OSError as exc:
                W.QMessageBox.warning(self, 'Ошибка сохранения', str(exc))

    def load_settings(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Открыть параметры', self.dialog_path('settings'), 'JSON (*.json)')
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            if isinstance(data, dict) and 'points' in data:
                raise ValueError('Это отдельная циклограмма. Откройте её кнопкой «Загрузить» в редакторе.')
            s = Settings.from_dict(data)
            if self.running:
                self.toggle()
            self.sim = Simulation(s)
            self.reset_clock()
            self.fill_controls()
            self.refresh_geometry()
            self.render()
            self.statusBar().showMessage('Настройки загружены. Начат новый опыт с t = 0.')
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            self.loading = False
            W.QMessageBox.warning(self, 'Ошибка загрузки', str(exc))

    def export(self):
        parent = W.QFileDialog.getExistingDirectory(self, 'Папка для результатов опыта', self.dialog_path('experiments'))
        if not parent:
            return
        if self.running:
            self.toggle()
        dest = experiment_path(parent)
        try:
            self.sim.export(dest)
            from .plots import save_plots
            save_plots(list(self.sim.history), dest/'plots.png',
                       self.snapshot['rows'] if self.snapshot else None, visible=self.selected(self.plot_checks))
            if self.snapshot:
                import csv
                rows = self.snapshot['rows']
                with (dest/'snapshot.csv').open('w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
                write_json(dest/'snapshot_settings.json', self.snapshot['settings'])
            self.grab().save(str(dest/'interface.png'))
            self.statusBar().showMessage(f'Экспорт завершён: {dest}')
        except (OSError, ValueError, RuntimeError) as exc:
            W.QMessageBox.warning(self, 'Ошибка экспорта', str(exc))

    @staticmethod
    def help_html():
        return '''<h2>Первый эксперимент</h2>
        <p>Нажмите <b>Пуск</b>. Цвета подписаны над анимацией и графиками.
        Толстые звенья показывают нелинейного робота, штрихи — линейную модель, точки — задание. По умолчанию у каждой модели свой ПИД. Снимите флажок отдельного ПИД для общего напряжения.</p>
        <p>Вкладка «Робот» переключает вид сбоку и вид сверху. В горизонтальной плоскости тяжесть не создаёт моментов на суставах. Для сравнения с одинаковой начальной позой нажмите «Сброс».</p>
        <p>Цветные переключатели над анимацией и графиками работают независимо. Цвет обозначает источник, сплошная линия — сустав 1, штриховая — сустав 2. Задание есть только на графиках движения. Для разницы моделей включите обе модели.</p>
        <p>Во вкладках слева меняйте массы, длины, параметры ДПТ и ПИД. Поля применяются
        после Enter/потери фокуса, стрелки — сразу. Сброс сохраняет настройки и начинает опыт заново.</p>
        <p><b>Циклограмма:</b> выберите ввод углами или координатами рабочего органа x,y в метрах.
        Для x,y выберите ветвь локтя. «Рассчитать q» проверяет точки и показывает обобщённые углы.
        Между узлами интерполируются углы, поэтому путь рабочего органа может быть криволинейным.
        Правьте таблицу, затем нажмите
        «Применить · ПИД». Для периодического движения конечная поза должна совпадать
        с начальной. Плавный профиль имеет нулевые скорости и ускорения в узлах.</p>
        <h3>Управление и запуск</h3>
        <p>Вверху окна выберите <b>Управление</b>. В ручных режимах ПИД отключён.
        Вводите напряжения или моменты на вкладке «Ручное». Прямой момент исключает ДПТ,
        инерцию роторов и трение. При смене режима ручные поля обнуляются.</p>
        <p>При переходе на ручное управление время циклограммы останавливается.
        Опора линеаризации фиксируется в фактической позе робота. Время опыта продолжает идти.
        «Возобновить ПИД» или выбор ПИД вверху возвращает прежние настройки линеаризации
        и продолжает цикл с места остановки. Черновик остаётся в редакторе.</p>
        <p><b>Применить · ПИД</b> начинает цикл заново с текущей позы. <b>В начало</b>
        применяет таблицу, обнуляет начальные отклонения и журнал, ставит обе модели в первую точку
        на паузе. Затем нажмите «Пуск».</p>
        <p><b>Рабочая зона</b> показывает достижимые положения. <b>Новая x,y</b> очищает
        черновик. Щёлкайте в зоне, исправьте время в таблице. Для правки существующих узлов
        включите «Точки мышью», выберите «Заменить» и строку. «Замкнуть» возвращает к первой точке.</p>
        <p><b>Рассчитать ПИД по формулам</b> на вкладке ПИД ставит опыт на паузу.
        Задайте частоту, затухание и дополнительный полюс. Проверка относится к текущей позе в покое.
        После применения проверьте ошибки и насыщение на всём движении.</p>
        <h3>Файлы и сравнение</h3>
        <p>Рядом с main.py находятся <b>settings</b> (настройки), <b>cyclograms</b> (траектории)
        и <b>experiments</b> (результаты). Папку можно сменить в диалоге.
        Попробуйте «Открыть» → demo_stop.json → «Пуск». Следите за q₂ и током второго двигателя.</p>
        <p><b>Сохранить настройки</b> записывает в JSON параметры, режим и применённую циклограмму.
        Положение, время, история и правки черновика туда не входят.</p>
        <p><b>Открыть</b> загружает настройки и начинает новый опыт при t = 0 на паузе.
        Для обмена только траекторией используйте «Сохранить» и «Загрузить» внутри «Циклограммы».
        Они работают с черновиком и сохраняют параметры робота.</p>
        <p><b>Снимок кривых</b> оставляет текущий прогон в памяти бледными линиями.
        Измените параметр, нажмите «Сброс» и «Пуск». Повторное нажатие удаляет снимок.</p>
        <p><b>Экспорт опыта</b> ставит расчёт на паузу после выбора папки. В отдельную подпапку
        записываются CSV сигналов и точек, PNG графиков и окна, JSON настроек, циклограммы,
        журнала событий, метрик и матриц. Если есть снимок, сохраняются его данные и параметры.</p>
        <p><b>Углы:</b> q₁ от оси +x против часовой стрелки; q₂ — относительно первого звена.
        Ось y вверх. В разделе «Робот» задайте предел |q₂| (по умолчанию 165°).
        Упоры ограничивают обе модели. Внутренний круг рабочей зоны недостижим.
        Чтобы отойти от упора, направьте воздействие обратно.</p>
        <p><b>Линеаризация:</b> по движению — нестационарная модель из PDF; фиксированная
        точка — линеаризация при q̇*=q̈*=0. При больших отклонениях её результат может сильно отличаться.</p>
        <p>Настройки ДПТ и механизма учебные. Изменение массы или длины во время движения —
        мгновенная смена параметров модели с сохранением q, q̇, i; энергия при этом не обязана сохраняться.</p>
        <p><b>Скорость</b> задаёт отношение модельного времени к реальному. Цикл в 8 с
        при 1× занимает около 8 с, при 2× — 4 с, при 4× — 2 с.
        «Факт» показывает измеренное отношение за последнюю секунду или дольше при редких шагах.
        Если компьютер не успевает, фактическое значение будет ниже. Период ПИД и шаг RK4 сохраняются.</p>
        <p>Space — пуск/пауза.
        Журнал хранит последние 120001 отсчёт (около 20 минут при периоде ПИД 0.01 с).</p>'''


def launch(settings=None, screenshot=None):
    app = W.QApplication.instance() or W.QApplication([])
    app.setApplicationName('SCARA Lab')
    app.setFont(QtGui.QFont('DejaVu Sans', 10))
    window = Window(settings)
    window.show()
    if screenshot:
        def capture():
            window.sim.run(1.2)
            window.render()
            app.processEvents()
            window.grab().save(str(screenshot))
            app.quit()
        QtCore.QTimer.singleShot(100, capture)
    return app.exec()
