"""Two independent palettes shared by the instruments, plots and controls."""
from pathlib import Path
from string import Template
from PySide6 import QtCore, QtGui, QtSvg


IRIS = dict(
    base='#13121C', panel='#1D1C2A', raised='#282638', hover='#36334C',
    field='#151520', plot='#171723', edge='#363447', rule='#48465F',
    text='#F3F1FC', muted='#BCB8D1', disabled='#86839D', title='#D0BDFF',
    accent='#BEA2FF', on_accent='#211636', active='#D4C0FF', tint='#382E52',
    checked='#8060D6', slider='#B79AFE', grid='#767390', axis='#B9B7D0',
    zone='#A990FF', mark='#FF82CD', diff='#C7A1FF',
    robot='#4FE3D0', ref='#FFD072', linear='#FF879C',
)
LINEN = dict(
    base='#EAE9E1', panel='#FAF9F3', raised='#F2F1E9', hover='#DDEBE3',
    field='#FFFFFF', plot='#FFFEF9', edge='#D9DAD0', rule='#BEC7BF',
    text='#1D322F', muted='#506561', disabled='#76837D', title='#0A6055',
    accent='#006953', on_accent='#FFFFFF', active='#005441', tint='#D5ECE1',
    checked='#00735C', slider='#057B62', grid='#A6B4AE', axis='#455F59',
    zone='#26977A', mark='#C21E79', diff='#743CB1',
    robot='#2448BC', ref='#A34500', linear='#BD2051',
)
THEMES = (IRIS, LINEN)
ASSETS = Path(__file__).with_name('assets').resolve().as_posix()


def palette(c):
    p = QtGui.QPalette()
    for role, key in [('Window', 'panel'), ('WindowText', 'text'), ('Base', 'field'),
                      ('AlternateBase', 'raised'), ('Text', 'text'), ('Button', 'raised'),
                      ('ButtonText', 'text'), ('Highlight', 'accent'), ('HighlightedText', 'on_accent'),
                      ('ToolTipBase', 'raised'), ('ToolTipText', 'text'), ('Link', 'accent')]:
        p.setColor(getattr(QtGui.QPalette.ColorRole, role), QtGui.QColor(c[key]))
    return p


def stylesheet(c):
    return _STYLE.substitute(c, assets=ASSETS)


_STYLE = Template("""
QWidget { color: $text; font-size: 13px; selection-background-color: $accent; selection-color: $on_accent; }
QMainWindow, QWidget#root, QStatusBar, QSplitter { background: $base; }
QDialog, QScrollArea, QScrollArea > QWidget > QWidget, QStackedWidget > QWidget { background: $panel; }
QFrame#bar, QFrame#instrument { background: $panel; border: 1px solid $edge; border-radius: 12px; }
QLabel, QCheckBox, QTabWidget, QTabBar, QSlider { background: transparent; }
QLabel#brand { font-size: 22px; font-weight: 800; letter-spacing: 1px; }
QLabel#description { font-weight: 600; font-size: 14px; }
QLabel#subtitle, QStatusBar { color: $muted; font-size: 12px; }
QLabel#divider { background: $rule; }
QLabel#metric { color: $title; font-family: monospace; font-size: 14px; font-weight: bold; padding: 3px 4px; }
QLabel#rate { color: $title; background: $tint; font-size: 12px; padding: 6px; border-radius: 6px; }
QTabWidget::pane { border: 1px solid $edge; background: $panel; border-radius: 8px; padding: 2px; }
QTabBar::tab { background: transparent; color: $muted; padding: 8px 10px 7px;
                border-bottom: 3px solid transparent; margin-right: 1px; }
QTabBar::tab:selected { background: $tint; color: $title; border-color: $accent;
                         border-top-left-radius: 7px; border-top-right-radius: 7px; font-weight: bold; }
QTabBar::tab:!selected:hover { background: $hover; color: $text; }
QTabBar::tab:disabled, QWidget:disabled { color: $disabled; }
QTabWidget#editor QTabBar::tab { font-size: 12px; padding: 6px 7px; border-bottom-width: 2px; }
QPushButton, QToolButton { border: 1px solid $rule; border-radius: 7px; background: $raised;
                            padding: 6px 9px; min-height: 16px; }
QFrame#bar QPushButton { font-size: 12px; padding: 6px 8px; }
QFrame#bar QPushButton#primary { font-size: 13px; }
QTabWidget#controls QCheckBox { font-size: 12px; spacing: 5px; }
QPushButton:hover, QToolButton:hover { background: $hover; border-color: $accent; }
QPushButton:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus {
    border-color: $accent; }
QPushButton:pressed, QPushButton:checked, QPushButton#export { background: $tint;
    color: $title; border-color: $accent; }
QPushButton#primary { background: $accent; border-color: $accent; color: $on_accent; font-weight: 700; }
QPushButton#primary:hover { background: $active; color: $on_accent; }
QPushButton#export:hover { background: $hover; }
QPushButton#primary:pressed { background: $checked; color: white; }
QPushButton:disabled, QPushButton#primary:disabled { background: $panel; border-color: $edge; color: $disabled; }
QComboBox, QDoubleSpinBox, QSpinBox, QLineEdit { background: $field; border: 1px solid $rule;
    border-radius: 6px; padding: 4px 6px; min-height: 20px; }
QComboBox { padding-right: 5px; }
QComboBox::drop-down { subcontrol-origin: border; width: 21px; border: none; }
QComboBox::down-arrow { image: url("$assets/down.svg"); width: 11px; height: 7px; }
QComboBox:hover, QDoubleSpinBox:hover { border-color: $accent; }
QComboBox QAbstractItemView { background: $panel; color: $text; border: 1px solid $rule;
    selection-background-color: $tint; selection-color: $title; outline: 0; padding: 3px; }
QComboBox QAbstractItemView::item { min-height: 26px; }
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {
    width: 19px; subcontrol-origin: border; background: transparent; border-left: 1px solid $edge; }
QDoubleSpinBox::up-button { subcontrol-position: top right; }
QDoubleSpinBox::down-button { subcontrol-position: bottom right; }
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover { background: $hover; }
QDoubleSpinBox::up-arrow { image: url("$assets/up.svg"); width: 9px; height: 6px; }
QDoubleSpinBox::down-arrow { image: url("$assets/down.svg"); width: 9px; height: 6px; }
QGroupBox { background: $panel; border: 1px solid $edge; border-radius: 10px;
            margin-top: 10px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px;
                   background: $panel; color: $title; }
QTableWidget { background: $field; alternate-background-color: $panel; border: 0; gridline-color: $edge; }
QTableWidget::item { padding-left: 6px; }
QTableWidget::item:selected { background: $tint; color: $title; }
QHeaderView { background: $raised; }
QHeaderView::section, QTableCornerButton::section {
    background: $raised; color: $muted; padding: 4px; border: 0; font-size: 12px; font-weight: bold; }
QTextEdit, QTextBrowser { background: $panel; border: 0; padding: 5px; }
QScrollArea { border: 0; }
QScrollBar { background: transparent; border: none; width: 10px; height: 10px; margin: 0; }
QScrollBar::handle { background: $rule; border-radius: 4px; min-width: 25px; min-height: 25px; margin: 1px; }
QScrollBar::handle:hover { background: $accent; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSplitter::handle { background: $base; }
QSplitter::handle:hover { background: $rule; }
QStatusBar::item { border: none; }
QCheckBox { spacing: 6px; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid $rule;
    background: $field; border-radius: 4px; }
QCheckBox::indicator:checked { background: $checked; border-color: $checked; image: url("$assets/check.svg"); }
QCheckBox::indicator:hover { border-color: $accent; }
QCheckBox::indicator:disabled { border-color: $edge; background: $raised; }
QSlider::groove:horizontal { height: 5px; background: $rule; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $slider; border-radius: 2px; }
QSlider::handle:horizontal { width: 12px; margin: -5px 0; border-radius: 7px;
                             border: 2px solid $panel; background: $slider; }
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled { background: $rule; }
QToolTip { color: $text; background: $raised; padding: 5px; border: 1px solid $rule; }
""")


def legend_style(c, source):
    color = c[source]
    return f"""
        QCheckBox {{ color: {c['muted']}; spacing: 4px; font-size: 12px; padding: 3px 1px; }}
        QCheckBox:checked {{ color: {color}; }}
        QCheckBox::indicator {{ width: 10px; height: 10px; border-radius: 6px; border: 1px solid {color}; }}
        QCheckBox::indicator:checked {{ background: {color}; image: none; }}
        QCheckBox::indicator:hover {{ border-color: {c['text']}; }}
        QCheckBox:disabled {{ color: {c['disabled']}; }}
        QCheckBox::indicator:disabled {{ background: {c['edge']}; border-color: {c['rule']}; }}
    """


# Original line icons on a 24-unit grid. Render once per palette, including HiDPI.
_GLYPHS = {
    'play': '<path d="M6 4v16l13-8Z" fill="currentColor"/>',
    'pause': '<path d="M8 5v14m8-14v14" stroke-width="4"/>',
    'step': '<path d="M4 5v14l11-7Z M19 5v14"/>',
    'reset': '<path d="M4 4v6h6 M4 10a8.3 8.3 0 1 1 1.5 7"/>',
    'save': '<path d="M4 4h13l3 3v13H4Z M8 4v6h7V4 M8 20v-6h8v6"/>',
    'open': '<path d="M3 19V5h7l2 3h8v3 M3 19l3-8h16l-3 8Z"/>',
    'snapshot': '<path d="M3 7h5l2-3h4l2 3h5v13H3Z"/><circle cx="12" cy="13" r="3.5"/>',
    'export': '<path d="M4 14v6h16v-6 M12 3v12 M7 10l5 5 5-5"/>',
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v3m0 14v3M2 12h3m14 0h3M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2"/>',
    'moon': '<path d="M20 15A9 9 0 0 1 9 3a9 9 0 0 0 11 12Z"/>',
}


def icon(key, c, size=16):
    color = c['on_accent'] if key in ('play', 'pause', 'logo') else c['title']
    if key == 'logo':
        body = f"""<rect x="0" y="0" width="24" height="24" rx="6" fill="{c['accent']}" stroke="none"/>
            <path d="M5 19h8M9 19v-3L6 10l10-5 2 6" stroke-width="2.1"/>
            <circle cx="18" cy="12" r="1.6" stroke="none" fill="{color}"/>
            <circle cx="6" cy="10" r="2" fill="{c['accent']}"/>
            <circle cx="9" cy="16" r="1.5" fill="{c['accent']}"/>"""
    else:
        body = _GLYPHS[key].replace('currentColor', color)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"
        viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8"
        stroke-linecap="round" stroke-linejoin="round">{body}</svg>"""
    pix = QtGui.QPixmap(size*2, size*2)
    pix.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pix)
    QtSvg.QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2.)
    return QtGui.QIcon(pix)
