"""Project-relative locations for the GUI and command-line tools."""
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def folder(name):
    path = ROOT/name
    path.mkdir(parents=True, exist_ok=True)
    return path


def experiment_path(parent=None, prefix='scara'):
    if parent is None:
        parent = folder('experiments')
    return Path(parent)/datetime.now().strftime(prefix+'_%Y%m%d_%H%M%S_%f')
