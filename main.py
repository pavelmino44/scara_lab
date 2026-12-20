#!/usr/bin/env python3
"""python main.py; python main.py --headless --seconds 8 --output results/demo"""
import argparse
import json
from pathlib import Path
from scara.simulation import Settings, Simulation
from scara.trajectory import load_trajectory


def main():
    parser = argparse.ArgumentParser(description='SCARA Lab: динамика двухзвенного манипулятора')
    parser.add_argument('--config', type=Path, help='JSON с параметрами опыта')
    parser.add_argument('--cyclogram', type=Path, help='Заменить циклограмму из JSON и включить ПИД')
    parser.add_argument('--plane', choices=('horizontal','vertical'), help='Плоскость движения')
    parser.add_argument('--headless', action='store_true', help='Расчёт без графического интерфейса')
    parser.add_argument('--seconds', type=float, default=8., help='Длительность расчёта без GUI')
    parser.add_argument('--output', type=Path, default=Path('results/demo'))
    parser.add_argument('--screenshot', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    s = Settings.from_dict(json.loads(args.config.read_text(encoding='utf-8'))) if args.config else Settings()
    if args.plane:
        s.robot.plane = args.plane
    if args.cyclogram:
        try:
            s.trajectory = load_trajectory(args.cyclogram, s.robot)
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            parser.error(str(exc))
        s.mode, s.manual = 'pid', [0., 0.]
    if args.headless:
        sim = Simulation(s)
        print(json.dumps(sim.run(args.seconds), ensure_ascii=False, indent=2))
        sim.export(args.output)
        from scara.plots import save_plots
        save_plots(list(sim.history), args.output/'plots.png')
        print(f'Результаты: {args.output.resolve()}')
        return 0
    from scara.gui import launch
    return launch(s, args.screenshot)


if __name__ == '__main__':
    raise SystemExit(main())
