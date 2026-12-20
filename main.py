#!/usr/bin/env python3
"""python main.py; python main.py --headless --seconds 8"""
import argparse
import json
from pathlib import Path
from scara.paths import experiment_path
from scara.simulation import Settings, Simulation
from scara.trajectory import load_trajectory


def main():
    parser = argparse.ArgumentParser(description='SCARA Lab: динамика двухзвенного манипулятора')
    parser.add_argument('--config', type=Path, help='JSON с параметрами опыта')
    parser.add_argument('--cyclogram', type=Path, help='Заменить циклограмму из JSON и включить ПИД')
    parser.add_argument('--plane', choices=('horizontal','vertical'), help='Плоскость движения')
    parser.add_argument('--headless', action='store_true', help='Расчёт без графического интерфейса')
    parser.add_argument('--seconds', type=float, default=8., help='Длительность расчёта без GUI')
    parser.add_argument('--output', type=Path, help='Папка результатов (по умолчанию experiments/scara_<дата и время>)')
    parser.add_argument('--screenshot', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        s = Settings.from_dict(json.loads(args.config.read_text(encoding='utf-8-sig'))) if args.config else Settings()
        if args.plane:
            s.robot.plane = args.plane
        if args.cyclogram:
            s.trajectory = load_trajectory(args.cyclogram, s.robot)
            s.mode, s.manual = 'pid', [0., 0.]
        s.validate()
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    if args.headless:
        sim = Simulation(s)
        print(json.dumps(sim.run(args.seconds), ensure_ascii=False, indent=2))
        if args.output is None:
            args.output = experiment_path()
        sim.export(args.output)
        from scara.plots import save_plots
        save_plots(list(sim.history), args.output/'plots.png')
        print(f'Результаты: {args.output.resolve()}')
        return 0
    from scara.gui import launch
    return launch(s, args.screenshot)


if __name__ == '__main__':
    raise SystemExit(main())
