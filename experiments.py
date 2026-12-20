#!/usr/bin/env python3
"""One-factor parameter sweep with identical initial conditions and references."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scara.paths import ROOT, experiment_path
from scara.simulation import Settings, Simulation, write_json
from scara.plots import save_plots


def set_parameter(data, key, value):
    if key == 'robot.l':
        raise ValueError('Используйте robot.l1 или robot.l2; длины изменяются независимо.')
    parts = key.split('.')
    obj = data
    for part in parts[:-1]:
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    last = int(parts[-1]) if isinstance(obj, list) else parts[-1]
    if isinstance(obj[last], bool) or not isinstance(obj[last], (int, float)):
        raise ValueError('Для перебора выберите числовой параметр, например pid.kp.0 или robot.m2.')
    obj[last] = value


def main():
    p = argparse.ArgumentParser(description='Серия одинаковых опытов с разными значениями одного параметра')
    p.add_argument('--config', type=Path, default=ROOT/'settings/demo_step.json')
    p.add_argument('--parameter', default='pid.kp.0')
    p.add_argument('--values', nargs='+', type=float, default=[25., 65., 120.])
    p.add_argument('--seconds', type=float, default=5.)
    p.add_argument('--output', type=Path, help='Папка серии (по умолчанию experiments/sweep_<дата и время>)')
    args = p.parse_args()
    if len(args.values) < 2 or not np.all(np.isfinite(args.values)):
        p.error('Укажите минимум два конечных значения параметра.')
    original = json.loads(args.config.read_text(encoding='utf-8'))
    if args.output is None:
        args.output = experiment_path(prefix='sweep')
    args.output.mkdir(parents=True, exist_ok=True)
    summary, runs = [], []
    for index, value in enumerate(args.values, 1):
        data = json.loads(json.dumps(original))
        try:
            set_parameter(data, args.parameter, value)
            sim = Simulation(Settings.from_dict(data))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            p.error(str(exc))
        metrics = sim.run(args.seconds)
        dest = args.output/f'run_{index:02d}'
        sim.export(dest)
        rows = list(sim.history)
        save_plots(rows, dest/'plots.png')
        row = {'parameter': args.parameter, 'value': value,
               'rmse_q1_deg': metrics['rmse_deg'][0], 'rmse_q2_deg': metrics['rmse_deg'][1],
               'peak_error_q1_deg': metrics['max_abs_error_deg'][0],
               'peak_error_q2_deg': metrics['max_abs_error_deg'][1],
               'saturation_fraction': metrics['saturation_fraction']}
        for j in (1, 2):
            row[f'peak_current_{j}_A'] = max(abs(r[f'i_A_{j}']) for r in rows)
        summary.append(row)
        runs.append((value, rows))
        print(json.dumps(row, ensure_ascii=False))
    with (args.output/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    write_json(args.output/'experiment.json', {'parameter': args.parameter, 'values': args.values,
                'seconds': args.seconds, 'base_settings': original})
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(12, 9), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True)
    for value, rows in runs:
        t = [r['t_s'] for r in rows]
        for j in (1, 2):
            axes[0, j-1].plot(t, np.rad2deg([r[f'q_rad_{j}'] for r in rows]), label=f'{args.parameter}={value:g}')
            axes[1, j-1].plot(t, np.rad2deg([r[f'error_rad_{j}'] for r in rows]))
    for j in (1, 2):
        rows = runs[0][1]
        axes[0, j-1].plot([r['t_s'] for r in rows], np.rad2deg([r[f'q_ref_rad_{j}'] for r in rows]),
                          'k--', label='Задание')
        axes[0, j-1].set_title(f'Сустав {j}')
        axes[0, j-1].set_ylabel('Угол, °')
        axes[1, j-1].set_ylabel('Ошибка, °')
        axes[1, j-1].set_xlabel('Время, с')
        axes[0, j-1].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.suptitle('SCARA Lab · влияние параметра '+args.parameter)
    fig.savefig(args.output/'comparison.png', dpi=150)
    print(f'Сводка и сравнение: {args.output.resolve()}')


if __name__ == '__main__':
    main()
