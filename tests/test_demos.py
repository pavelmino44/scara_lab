import json
from pathlib import Path
import numpy as np
import pytest
from scara.simulation import Simulation, Settings
from scara.trajectory import load_trajectory

ROOT = Path(__file__).resolve().parents[1]


def test_demo_stop_and_step():
    def run(name, seconds):
        data = json.loads((ROOT/'settings'/name).read_text(encoding='utf-8'))
        sim = Simulation(Settings.from_dict(data))
        sim.run(seconds)
        return sim
    stop = run('demo_stop.json', 2)
    assert np.rad2deg(stop.state[1]) == pytest.approx(120.)
    assert stop.state[5] == pytest.approx(2.)
    step = run('demo_step.json', 5)
    assert step.metrics()['rmse_deg'][0] == pytest.approx(6.33633, abs=.001)


@pytest.mark.parametrize('name', ['cyclogram_custom_1', 'elbow', 'step', 'orbit'])
def test_demo_cycle(name):
    s = Settings()
    tr = load_trajectory(ROOT/'cyclograms'/(name+'.json'), s.robot)
    if name == 'cyclogram_custom_1':
        s = Settings.from_dict(json.loads((ROOT/'settings/demo_xy.json').read_text(encoding='utf-8')))
        assert tr == s.trajectory and tr.duration == 16.
    s.trajectory = tr
    sim = Simulation(s)
    sim.run(tr.duration)
    assert np.all(np.isfinite(sim.state))
    assert sim.linear_valid
    assert not any(row['q2_at_limit'] for row in sim.history)
