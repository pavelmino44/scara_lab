"""Static results. GUI selection filters the PNG only, never the numerical log."""
from pathlib import Path
import numpy as np


def save_plots(rows, path, snapshot=None, visible=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    visible = {'ref', 'robot', 'linear'} if visible is None else visible
    specs = [('Угол, °', 'q_rad', 'q_linear_rad', 'q_ref_rad'),
             ('Скорость, °/с', 'v_rad_s', 'v_linear_rad_s', 'v_ref_rad_s'),
             ('Ошибка слежения, °', 'error_rad', 'error_linear_rad', None),
             ('Напряжение, В', 'u_V', 'u_linear_V', None),
             ('Ток якоря, А', 'i_A', 'i_linear_A', None),
             ('Момент, Н·м', 'tau_Nm', 'tau_linear_Nm', None)]
    if not visible - {'ref'}:
        specs = specs[:2]
    fig = Figure(figsize=(13, 2.7*len(specs)), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(specs), 2, sharex=True)
    for r, (label, robot, linear, ref) in enumerate(specs):
        for j in (1, 2):
            ax = axes[r, j-1]
            for source, field, color, name, width in [
                    ('robot', robot, '#1975c6', 'Нелинейная', 2.8),
                    ('linear', linear, '#d67b23', 'Линейная', 1.7),
                    ('ref', ref, '#11885f', 'Задание', 1.)]:
                if source not in visible or not field:
                    continue
                for data, old in [(snapshot, True), (rows, False)]:
                    if not data:
                        continue
                    values = np.array([x[f'{field}_{j}'] for x in data])
                    if not np.any(np.isfinite(values)):
                        continue
                    ax.plot([x['t_s'] for x in data], np.rad2deg(values) if '°' in label else values,
                            color=color, lw=width, ls='-' if j == 1 else '--',
                            alpha=.35 if old else 1, label=None if old else name)
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
            if r == 0:
                ax.set_title(f'Сустав {j}')
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=8, loc='best')
            if r == len(specs)-1:
                ax.set_xlabel('Время, с')
    title = 'SCARA Lab · динамика, привод и слежение' if visible else 'Все источники скрыты'
    fig.suptitle(title + (' · бледные линии — снимок' if snapshot else ''), fontsize=15)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155)
