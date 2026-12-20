"""Desktop laboratory: Qt controls, live plots, editable cyclogram."""
import copy
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets as W
import pyqtgraph as pg
from .simulation import Settings, Simulation, write_json
from .trajectory import Trajectory
from .model import Dynamics

BLUE = '#57b7ff'
ORANGE = '#ffbd69'
GREEN = '#62dfb0'
MUTED = '#9bacc3'
SOURCES = {'ref': ('Задание', GREEN), 'robot': ('Нелинейная', BLUE), 'linear': ('Линейная', ORANGE)}
SOLID = QtCore.Qt.PenStyle.SolidLine
DASH = QtCore.Qt.PenStyle.DashLine

STYLE = '''
QMainWindow, QWidget { background: #101725; color: #e3ebf7; font-size: 13px; }
QTabWidget::pane { border: 1px solid #29374e; border-radius: 6px; }
QTabBar::tab { background: #192438; padding: 9px 12px; color: #a3b4cb; }
QTabBar::tab:selected { background: #273b55; color: #ffffff; }
QPushButton { background: #273b55; border: 1px solid #3c5371; padding: 7px 12px; border-radius: 5px; }
QPushButton:hover { background: #365475; }
QPushButton:checked { background: #176b69; }
QPushButton#primary { background: #227ab2; border-color: #3ca3e1; font-weight: bold; }
QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit { background: #19263a; padding: 5px;
 border: 1px solid #354760; border-radius: 4px; min-height: 20px; }
QComboBox QAbstractItemView { background: #19263a; selection-background-color: #365475; }
QGroupBox { font-weight: bold; border: 1px solid #30415b; border-radius: 6px;
 margin-top: 15px; padding-top: 12px; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #99cfff; }
QTableWidget { background: #142033; gridline-color: #30415b; alternate-background-color: #1b2b42; }
QHeaderView::section { background: #273b55; padding: 6px; border: 0px; }
QTextEdit, QTextBrowser { background: #121e30; border: 0px; }
QScrollArea { border: 0px; }
QSplitter::handle { background: #26344b; }
QStatusBar { color: #a4b9d1; }
QLabel#subtitle { color: #9eb4cd; }
QLabel#metric { color: #a9d8fa; font-family: monospace; font-size: 14px; padding: 6px; }
QCheckBox { spacing: 7px; }
QSlider::groove:horizontal { height: 5px; background: #32465f; }
QSlider::handle:horizontal { width: 14px; margin: -5px 0; border-radius: 6px; background: #57b7ff; }
'''


class Window(W.QMainWindow):
    def __init__(self, settings=None):
        super().__init__()
        self.sim = Simulation(settings)
        self.loading = True
        self.running = False
        self.budget = 0.
        self.last_wall = time.perf_counter()
        self.last_render = 0.
        self.snapshot = None
        self.params = {}
        self.setWindowTitle('SCARA Lab · Динамика и управление')
        self.resize(1580, 1000)
        self.setMinimumSize(1150, 760)
        self.setStyleSheet(STYLE)
        pg.setConfigOptions(antialias=True, background='#111d2e', foreground='#afc2dc')
        root = W.QWidget()
        self.setCentralWidget(root)
        layout = W.QVBoxLayout(root)
        layout.setContentsMargins(14, 12, 14, 6)
        layout.setSpacing(10)
        title = W.QLabel('SCARA LAB  /  Двухзвенный манипулятор')
        title.setStyleSheet('font-size: 22px; font-weight: bold; color: #e8f4ff;')
        self.subtitle = W.QLabel()
        self.subtitle.setObjectName('subtitle')
        layout.addWidget(title)
        layout.addWidget(self.subtitle)
        bar = W.QHBoxLayout()
        self.start = self.button('▶  Пуск', self.toggle)
        self.start.setObjectName('primary')
        bar.addWidget(self.start)
        bar.addWidget(self.button('Один шаг', self.single_step))
        bar.addWidget(self.button('Сброс', self.reset))
        bar.addSpacing(15)
        bar.addWidget(W.QLabel('Скорость'))
        self.speed = W.QComboBox()
        for value in (.1, .25, .5, 1., 2., 4.):
            self.speed.addItem(f'{value:g}×', value)
        self.speed.setCurrentIndex(3)
        bar.addWidget(self.speed)
        bar.addStretch()
        bar.addWidget(self.button('Сохранить настройки', self.save_settings))
        bar.addWidget(self.button('Открыть', self.load_settings))
        bar.addWidget(self.button('Снимок кривых', self.take_snapshot))
        bar.addWidget(self.button('Экспорт опыта', self.export))
        layout.addLayout(bar)
        body = W.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.controls = W.QTabWidget()
        self.controls.setMinimumWidth(300)
        body.addWidget(self.controls)
        self.build_robot_controls()
        self.build_motor_controls()
        self.build_pid_controls()
        self.build_manual_controls()
        center = W.QSplitter(QtCore.Qt.Orientation.Vertical)
        robot_panel = W.QWidget()
        rl = W.QVBoxLayout(robot_panel)
        rl.setContentsMargins(0, 0, 0, 0)
        self.readout = W.QLabel()
        self.readout.setObjectName('metric')
        self.arm_checks = self.source_checks(rl, 'Анимация')
        rl.addWidget(self.readout)
        self.view = pg.PlotWidget()
        self.view.setAspectLocked(True)
        self.view.setLabel('bottom', 'x', units='m')
        self.view.setLabel('left', 'y', units='m')
        self.view.showGrid(x=True, y=True, alpha=.18)
        self.linear_path = self.view.plot(pen=pg.mkPen(ORANGE, width=1))
        self.path_curve = self.view.plot(pen=pg.mkPen(BLUE, width=1))
        self.target_path = self.view.plot(pen=pg.mkPen(GREEN, width=1, style=QtCore.Qt.PenStyle.DotLine))
        self.linear_arm = self.view.plot(pen=pg.mkPen(ORANGE, width=3, style=QtCore.Qt.PenStyle.DashLine),
                                         name='Линейная', symbol='o', symbolSize=11, symbolPen=ORANGE, symbolBrush=ORANGE)
        self.target_arm = self.view.plot(pen=pg.mkPen(GREEN, width=3, style=QtCore.Qt.PenStyle.DotLine),
                                         name='Задание', symbol='o', symbolSize=6, symbolPen=GREEN, symbolBrush=GREEN)
        self.arm = self.view.plot(pen=pg.mkPen(BLUE, width=9), name='Робот', symbol='o',
                                  symbolSize=14, symbolBrush='#e9f4ff', symbolPen=BLUE)
        self.linear_arm.setZValue(1)
        self.target_arm.setZValue(2)
        self.base = self.view.plot([0], [0], pen=None, symbol='s', symbolSize=19, symbolBrush=MUTED)
        self.base.setZValue(3)
        self.view.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen('#4b607b', width=1)))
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
        self.matrices.setFont(QtGui.QFont('Monospace', 10))
        self.bottom.addTab(self.matrices, 'Матрицы')
        helpview = W.QTextBrowser()
        helpview.setHtml(self.help_html())
        self.bottom.addTab(helpview, 'Как работать')
        center.setSizes([520, 360])
        body.addWidget(center)
        self.plots = W.QTabWidget()
        self.plots.setMinimumWidth(330)
        right = W.QWidget()
        column = W.QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        self.plot_checks = self.source_checks(column, 'Графики')
        key = W.QLabel('Сустав 1 — сплошная    ·    Сустав 2 — штриховая')
        key.setObjectName('subtitle')
        key.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        column.addWidget(key)
        column.addWidget(self.plots, 1)
        body.addWidget(right)
        self.build_plots()
        body.setSizes([330, 650, 540])
        layout.addWidget(body, 1)
        self.statusBar().showMessage('Пауза. Параметры применяются сразу; циклограмма — по кнопке.')
        self.fill_controls()
        self.loading = False
        self.refresh_geometry()
        self.render()
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)
        QtGui.QShortcut(QtGui.QKeySequence('Space'), self, activated=self.toggle)

    @staticmethod
    def button(text, fn):
        b = W.QPushButton(text)
        b.clicked.connect(fn)
        return b

    def scroll_tab(self, label):
        page = W.QWidget()
        layout = W.QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        self.controls.addTab(scroll, label)
        return layout

    def group(self, parent, title):
        g = W.QGroupBox(title)
        f = W.QFormLayout(g)
        f.setContentsMargins(10, 18, 10, 10)
        f.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapLongRows)
        f.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        parent.addWidget(g)
        return f

    def spin(self, form, label, key, low, high, step=.1, decimals=3, tooltip=''):
        box = W.QDoubleSpinBox()
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setDecimals(decimals)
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
        self.mode = W.QComboBox()
        self.mode.addItem('ПИД → напряжение ДПТ', 'pid')
        self.mode.addItem('Ручное напряжение ДПТ', 'voltage')
        self.mode.addItem('Прямой момент · без ДПТ', 'torque')
        self.mode.currentIndexChanged.connect(self.live_apply)
        col.addWidget(self.mode)
        for j in (0, 1):
            form = self.group(col, f'Регулятор сустава {j+1}')
            for key, label in [('kp', 'Kp, В/рад'), ('ki', 'Ki, В/(рад·с)'), ('kd', 'Kd, В·с/рад')]:
                self.spin(form, label, f'pid.{key}.{j}', 0, 1000, 1, 2)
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
        label = W.QLabel('Выберите режим управления во вкладке «ПИД».\nЗдесь задаются напряжения (В) или моменты (Н·м). В режиме ПИД эти значения не действуют.')
        label.setWordWrap(True)
        col.addWidget(label)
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
        col.addWidget(self.button('Обнулить оба воздействия', self.zero_manual))
        col.addWidget(self.button('Прямые моменты', lambda: self.mode.setCurrentIndex(2)))
        col.addWidget(self.button('Ручное напряжение', lambda: self.mode.setCurrentIndex(1)))
        col.addStretch()

    @staticmethod
    def update_slider(slider, value):
        old = slider.blockSignals(True)
        slider.setValue(round(value*10))
        slider.blockSignals(old)

    def build_cycle_editor(self):
        panel = W.QWidget()
        l = W.QVBoxLayout(panel)
        self._editor_space = 'joint'
        modebar = W.QHBoxLayout()
        modebar.addWidget(W.QLabel('Ввод:'))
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
        self.interpolation = W.QComboBox()
        for label, key in [('Плавная 5-й степени', 'quintic'), ('Линейная', 'linear'), ('Ступенчатая', 'step')]:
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
        self.cycle_plot.addLegend(offset=(5, 5))
        self.cycle_curves = [self.cycle_plot.plot(pen=pg.mkPen(GREEN, width=2, style=style), name=f'q{j+1}*')
                             for j, style in enumerate((SOLID, DASH))]
        self.cycle_marker = pg.InfiniteLine(angle=90, pen=pg.mkPen(GREEN, width=1))
        self.cycle_plot.addItem(self.cycle_marker)
        self.cycle_plot.setMinimumHeight(85)
        l.addWidget(self.cycle_plot, 1)
        self.table = W.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['t, с', 'q₁*, °', 'q₂*, °'])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.itemChanged.connect(self.invalidate_cycle_preview)
        self.cycle_tables = W.QTabWidget()
        self.cycle_tables.addTab(self.table, 'Исходные точки')
        self.joint_table = W.QTableWidget(0, 3)
        self.joint_table.setHorizontalHeaderLabels(['t, с', 'q₁*, °', 'q₂*, °'])
        self.joint_table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.joint_table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.joint_table.setAlternatingRowColors(True)
        self.cycle_tables.addTab(self.joint_table, 'Обобщённые q')
        self.cycle_tables.setMaximumHeight(190)
        l.addWidget(self.cycle_tables)
        self.cycle_message = W.QLabel('График показывает применённые углы q*.')
        self.cycle_message.setWordWrap(True)
        self.cycle_message.setObjectName('subtitle')
        l.addWidget(self.cycle_message)
        buttons = W.QHBoxLayout()
        buttons.addWidget(self.button('+ Строка', self.add_row))
        buttons.addWidget(self.button('− Строка', self.remove_row))
        buttons.addStretch()
        buttons.addWidget(self.button('Применить и начать цикл', self.apply_cycle))
        l.addLayout(buttons)
        self.bottom.addTab(panel, 'Циклограмма')
        self.interpolation.currentIndexChanged.connect(self.invalidate_cycle_preview)
        self.loop.toggled.connect(self.invalidate_cycle_preview)

    def source_checks(self, layout, panel):
        row = W.QHBoxLayout()
        row.setSpacing(10)
        checks = {}
        for source, (label, color) in SOURCES.items():
            box = W.QCheckBox(label)
            box.setAccessibleName(f'{panel} · {label}')
            box.setToolTip(f'{panel} · {label}. Скрытие не влияет на расчёт.')
            box.setStyleSheet(f'QCheckBox {{ color: {color}; spacing: 4px; }} '
                              'QCheckBox:disabled { color: #78889c; }')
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
                plot.setTitle(message)
                plot._hint = message
        for curve, required in self.visibility_items:
            curve.setVisible(required <= shown)

    def build_plots(self):
        self.curves = {}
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
                plot.showGrid(x=True, y=True, alpha=.2)
                self.plot_widgets.append(plot)
                angle = unit.startswith('°')
                if robot == 'q_rad':
                    self.angle_plot = plot
                for source, field in [('robot', robot), ('linear', linear), ('ref', ref)]:
                    if not field:
                        continue
                    diff = field == 'linear_difference'
                    required = {'robot', 'linear'} if diff else {source}
                    color = '#d1b3ff' if diff else SOURCES[source][1]
                    for j, style in enumerate((SOLID, DASH), 1):
                        curve = plot.plot(pen=pg.mkPen(color, width={'robot':3,'linear':2,'ref':1}[source], style=style))
                        self.curves[field, j] = (curve, angle)
                        self.visibility_items.append((curve, required))
                        snap = plot.plot(pen=pg.mkPen(color, width=1, style=style))
                        snap.setOpacity(.38)
                        self.snapshot_curves.append((snap, field, j, angle))
                        self.visibility_items.append((snap, required))
                hint = ('Включите обе модели' if robot == 'linear_difference'
                        else 'Выберите источник' if ref else 'Выберите модель')
                needs = {'robot', 'linear'} if robot == 'linear_difference' else None
                self.panel_hints.append((plot, hint, needs, ref is not None))
                box.addWidget(plot, 1)
            self.plots.addTab(page, tab_title)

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
        self.subtitle.setText(view + '  ·  ДПТ  ·  ПИД  ·  Линеаризация')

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
        self.mode.setCurrentIndex(self.mode.findData(s.mode))
        self.linear_check.setChecked(s.linear_enabled)
        self.independent_pid.setChecked(s.independent_pid)
        self.independent_pid.setEnabled(s.linear_enabled and s.mode == 'pid')
        self.lin_ref.setCurrentIndex(self.lin_ref.findData(s.linear_reference))
        for j in (0, 1):
            self.params[f'linear_q_deg.{j}'].setEnabled(s.linear_reference == 'fixed')
        self.ff.setChecked(s.pid.feedforward)
        self.aw.setChecked(s.pid.antiwindup)
        self.fill_cycle(s.trajectory)
        self.loading = False

    def collect_settings(self):
        data = self.sim.settings.to_dict()
        for key, box in self.params.items():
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
        data['linear_reference'] = self.lin_ref.currentData()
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
            if (previous.l1, previous.l2) != (robot.l1, robot.l2):
                if self._editor_space == 'cartesian':
                    try:
                        self.show_joint_points(self.editor_trajectory())
                    except ValueError as exc:
                        self.joint_table.setRowCount(0)
                        self.cycle_message.setText(str(exc))
                if robot.l1+robot.l2 > self.visible_reach:
                    self.fit_arm()
            self.independent_pid.setEnabled(settings.linear_enabled and settings.mode == 'pid')
            fixed = settings.linear_reference == 'fixed'
            for j in (0, 1):
                self.params[f'linear_q_deg.{j}'].setEnabled(fixed)
            self.refresh_geometry()
            self.statusBar().showMessage(f'Параметры применены при t = {self.sim.t:.2f} с.')
            self.render()
        except (ValueError, FloatingPointError) as exc:
            # A Cartesian target can become unreachable after a length edit.
            # Keep the displayed geometry consistent with the accepted model,
            # without overwriting an uncommitted cyclogram draft.
            self.sync_plane()
            self.sync_lengths()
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
        lo, hi = abs(robot.l1-robot.l2), robot.l1+robot.l2
        self.reach_label.setText(f'Радиус захвата  {lo:.3f} – {hi:.3f} м')

    def fit_arm(self):
        robot = self.sim.settings.robot
        self.visible_reach = robot.l1+robot.l2
        radius = self.visible_reach*1.12
        self.view.setRange(xRange=(-radius, radius), yRange=(-radius, radius), padding=.01)

    def refresh_geometry(self):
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

    def update_cycle_headers(self):
        cartesian = self._editor_space == 'cartesian'
        self.table.setHorizontalHeaderLabels(['t, с', 'x*, м', 'y*, м'] if cartesian
                                            else ['t, с', 'q₁*, °', 'q₂*, °'])
        self.elbow.setEnabled(cartesian)

    def write_cycle_points(self, points):
        old = self.table.blockSignals(True)
        self.table.setRowCount(len(points))
        for r, row in enumerate(points):
            for c, value in enumerate(row):
                self.table.setItem(r, c, W.QTableWidgetItem(f'{value:.12g}'))
        self.table.blockSignals(old)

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
        self.cycle_message.setText('x, y → q рассчитаны. Интерполяция между узлами выполняется по углам; '
                                   'график показывает применённое задание.' if tr.coordinate_space == 'cartesian'
                                   else 'График показывает применённые углы q*.')

    def invalidate_cycle_preview(self, *_):
        self.joint_table.setRowCount(0)
        self.cycle_message.setText('Черновик изменён. Нажмите «Рассчитать q» для проверки '
                                   'или «Применить и начать цикл».')

    def change_cycle_space(self, *_):
        target = self.input_space.currentData()
        if target == self._editor_space:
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
        if self.table.rowCount() > 2:
            row = self.table.currentRow()
            self.table.removeRow(row if row >= 0 else self.table.rowCount()-1)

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
        self.fill_cycle(tr)
        self.invalidate_cycle_preview()
        self.statusBar().showMessage('Шаблон вставлен. Нажмите «Применить и начать цикл».')

    def apply_cycle(self):
        try:
            tr = self.editor_trajectory()
            s = self.collect_settings()
            s.trajectory = tr
            self.sim.apply_settings(s, restart_trajectory=True)
            self.show_joint_points(self.sim.settings.trajectory)
            self.refresh_geometry()
            self.render()
            self.statusBar().showMessage('Новая циклограмма действует с текущего времени; положение робота сохранено.')
        except (ValueError, AttributeError) as exc:
            W.QMessageBox.warning(self, 'Проверьте циклограмму', str(exc))

    def toggle(self):
        self.running = not self.running
        self.start.setText('Ⅱ  Пауза' if self.running else '▶  Пуск')
        self.last_wall = time.perf_counter()
        self.budget = 0.

    def reset(self):
        self.sim.reset()
        self.budget = 0.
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

    def tick(self):
        now = time.perf_counter()
        elapsed = min(now-self.last_wall, .1)
        self.last_wall = now
        if self.running:
            self.budget = min(self.budget+elapsed*self.speed.currentData(), .25)
            deadline = now+.012
            while self.budget >= self.sim.settings.control_dt and time.perf_counter() < deadline:
                step = self.sim.settings.control_dt
                if not self.safe_step():
                    break
                self.budget -= step
        if now-self.last_render >= .08:
            self.render()
            self.last_render = now

    @staticmethod
    def values(rows, key, j):
        if key == 'linear_difference':
            return np.array([r[f'q_rad_{j}']-r[f'q_linear_rad_{j}'] for r in rows])
        return np.array([r[f'{key}_{j}'] for r in rows])

    def render(self):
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
        # Slice the deque from its end; do not scan a 20-minute log each frame.
        from itertools import islice
        window = int(20/sim.settings.control_dt)+2
        rows = list(islice(reversed(sim.history), window))[::-1]
        ts = np.array([r['t_s'] for r in rows])
        self.path_curve.setData([r['x_m'] for r in rows], [r['y_m'] for r in rows])
        self.linear_path.setData([r['x_linear_m'] for r in rows], [r['y_linear_m'] for r in rows], connect='finite')
        stride = max(1, len(rows)//1400)
        rows, ts = rows[::stride], ts[::stride]
        for (key, j), (curve, angular) in self.curves.items():
            vals = self.values(rows, key, j)
            curve.setData(ts, np.rad2deg(vals) if angular else vals, connect='finite')
        for plot in self.plot_widgets:
            plot.setXRange(max(0., sim.t-20), max(5., sim.t), padding=.01)
        arms = self.selected(self.arm_checks)
        readings = [('robot', q), ('linear', sim.state[6:8]), ('ref', qr)]
        readout = f't = {sim.t:.2f} с'
        for key, angles in readings:
            if key in arms and (key != 'linear' or sim.linear_valid):
                deg = np.rad2deg(angles)
                readout += f'   <font color="{SOURCES[key][1]}">q₁ {deg[0]:.1f}°   q₂ {deg[1]:.1f}°</font>'
                break
        self.readout.setText(readout)
        phase = sim.t-sim.trajectory_origin
        tr = sim.settings.trajectory
        self.cycle_marker.setValue(phase % tr.duration if tr.loop else min(phase, tr.duration))
        mode = {'pid': 'ПИД → ДПТ', 'voltage': 'Ручное напряжение', 'torque': 'Прямой момент'}[sim.settings.mode]
        note = mode
        if self.snapshot:
            note += '\nБледные линии — снимок предыдущего опыта.'
        if sim.settings.linear_enabled and not sim.linear_valid:
            note += '\nСравнение остановлено (разница > 30° или численный сбой). Нажмите «Совместить модели».'
        elif sim.settings.linear_enabled and np.max(np.abs(sim.state.reshape(2, 6)[:, :2]-sim.linear_reference(sim.t)[0])) > .3:
            note += '\nОтклонение от опоры > 0.3 рад: точность линеаризации может быть низкой.'
        if sim.history[-1]['saturated']:
            note += '\nДостигнут предел напряжения ДПТ.'
        if self.budget > .1:
            note += '\nРасчёт медленнее заданной скорости; физический шаг сохранён.'
        self.live_note.setText(note)
        if self.bottom.currentIndex() == 1:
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
        self.matrices.setPlainText(text)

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
        self.statusBar().showMessage('Снимок сохранён. Измените параметры, сбросьте время и сравните новый прогон.')

    def save_settings(self):
        path, _ = W.QFileDialog.getSaveFileName(self, 'Сохранить параметры', 'scara_settings.json', 'JSON (*.json)')
        if path:
            try:
                write_json(path, self.sim.settings.to_dict())
                self.statusBar().showMessage(f'Сохранено: {path}')
            except OSError as exc:
                W.QMessageBox.warning(self, 'Ошибка сохранения', str(exc))

    def load_settings(self):
        path, _ = W.QFileDialog.getOpenFileName(self, 'Открыть параметры', '', 'JSON (*.json)')
        if not path:
            return
        try:
            s = Settings.from_dict(json.loads(Path(path).read_text(encoding='utf-8')))
            if self.running:
                self.toggle()
            self.sim = Simulation(s)
            self.budget = 0.
            self.fill_controls()
            self.refresh_geometry()
            self.render()
            self.statusBar().showMessage('Настройки загружены. Начат новый опыт с t = 0.')
        except (OSError, ValueError, TypeError) as exc:
            self.loading = False
            W.QMessageBox.warning(self, 'Ошибка загрузки', str(exc))

    def export(self):
        parent = W.QFileDialog.getExistingDirectory(self, 'Папка для результатов опыта')
        if not parent:
            return
        if self.running:
            self.toggle()
        dest = Path(parent)/datetime.now().strftime('scara_%Y%m%d_%H%M%S_%f')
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
        <p>Нажмите <b>Пуск</b>. Зелёная фигура — заданная поза, синяя — нелинейный робот,
        оранжевая — линейная модель. По умолчанию у каждой модели свой ПИД. Снимите флажок отдельного ПИД для общего напряжения.</p>
        <p>Вкладка «Робот» переключает вид сбоку и вид сверху. В горизонтальной плоскости тяжесть не создаёт моментов на суставах. Для сравнения с одинаковой начальной позой нажмите «Сброс».</p>
        <p>Цветные галочки над анимацией и графиками работают независимо. Цвет обозначает источник, сплошная линия — сустав 1, штриховая — сустав 2. Задание есть только на графиках движения. Для разницы моделей включите обе модели.</p>
        <p>Во вкладках слева меняйте массы, длины, параметры ДПТ и ПИД. Поля применяются
        после Enter/потери фокуса, стрелки — сразу. Сброс сохраняет настройки и начинает опыт заново.</p>
        <p><b>Циклограмма:</b> выберите ввод углами или координатами рабочего органа x,y в метрах.
        Для x,y выберите ветвь локтя. «Рассчитать q» проверяет точки и показывает обобщённые углы.
        Между узлами интерполируются углы, поэтому путь рабочего органа может быть криволинейным.
        Правьте таблицу, затем нажмите
        «Применить и начать цикл». Для периодического движения конечная поза должна совпадать
        с начальной. Плавный профиль имеет нулевые скорости и ускорения в узлах.</p>
        <p><b>Ручной режим:</b> выберите режим во вкладке ПИД или кнопками во вкладке «Ручное».
        Прямой момент исключает двигатели, их инерцию и трение. При ручном напряжении ДПТ остаются.</p>
        <p><b>Сравнение:</b> снимок кривых → изменить параметр → сброс → пуск.
        Экспорт сохраняет CSV, графики PNG, настройки, журнал изменений и матрицы модели.</p>
        <p><b>Углы:</b> q₁ от оси +x против часовой стрелки; q₂ — относительно первого звена.
        Ось y вверх, гравитация вниз. Механические упоры и столкновения не моделируются.</p>
        <p><b>Линеаризация:</b> по движению — нестационарная модель из PDF; фиксированная
        точка — линеаризация при q̇*=q̈*=0. При больших отклонениях её результат может сильно отличаться.</p>
        <p>Настройки ДПТ и механизма учебные. Изменение массы или длины во время движения —
        мгновенная смена параметров модели с сохранением q, q̇, i; энергия при этом не обязана сохраняться.</p>
        <p>Space — пуск/пауза. Если расчёт не успевает, модель идёт медленнее реального времени.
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
