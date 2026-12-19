"""Static, shareable results without a display server."""
from pathlib import Path
import numpy as np


def save_plots(rows, path, snapshot=None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(13, 14), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, 2, sharex=True)
    t = np.array([r['t_s'] for r in rows])
    specs = [('q_rad', 'Угол, °', True), ('error_rad', 'Ошибка слежения, °', True),
             ('u_V', 'Напряжение, В', False), ('i_A', 'Ток якоря, А', False),
             ('tau_Nm', 'Момент, Н·м', False)]
    colors = ['#1975c6', '#d67b23']
    for r, (key, label, angular) in enumerate(specs):
        for c in range(2):
            ax = axes[r, c]
            j = c+1
            factor = 180/np.pi if angular else 1
            val = lambda source, field: np.array([row[f'{field}_{j}'] for row in source])*factor
            ax.plot(t, val(rows, key), color=colors[c], lw=1.5, label='Нелинейная')
            if key == 'q_rad':
                ax.plot(t, val(rows, 'q_ref_rad'), 'k--', lw=1, label='Задание')
                ax.plot(t, val(rows, 'q_linear_rad'), color='#26a078', ls=':', lw=1.2, label='Линейная')
                ax.set_title(f'Сустав {j}')
            if snapshot:
                ax.plot([row['t_s'] for row in snapshot], val(snapshot, key),
                        color='#8b69b4', ls='--', lw=1, label='Предыдущий опыт')
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
            if r == 0:
                ax.legend(fontsize=8, loc='best')
            if r == 4:
                ax.set_xlabel('Время, с')
    fig.suptitle('SCARA Lab · динамика, привод и слежение', fontsize=16)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155)
