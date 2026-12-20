import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PySide6.QtWidgets import QApplication
from scara.gui import Window


def test_live_controls_modes_cycle_and_snapshot():
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.show()
    app.processEvents()


    w.params['robot.m2'].setValue(1.2)
    assert w.sim.settings.robot.m2 == 1.2
    w.equal.setChecked(True)
    w.params['robot.l1'].setValue(.6)
    assert w.sim.settings.robot.l2 == .6
    w.equal.setChecked(False)
    w.params['robot.l2'].setValue(.4)
    assert w.sim.settings.robot.l2 == .4
    w.params['pid.kp.0'].setValue(75)
    assert w.sim.settings.pid.kp[0] == 75
    w.mode.setCurrentIndex(2)
    w.params['manual.0'].setValue(2.)
    w.single_step()
    assert np.isclose(w.sim.history[-1]['tau_Nm_1'], 2.)
    w.take_snapshot()
    assert w.snapshot is not None
    w.presets.setCurrentIndex(1)
    w.cycle_preset()
    w.apply_cycle()
    assert w.sim.settings.trajectory.interpolation == 'step'
    assert not w.sim.settings.trajectory.loop
    w.mode.setCurrentIndex(0)
    w.reset()
    w.sim.run(.1)
    w.render()
    w.bottom.setCurrentIndex(1)
    w.render()
    assert 'A1' in w.matrices.toPlainText()
    w.close()
    app.processEvents()

def test_export_snapshot_and_load_settings(tmp_path, monkeypatch):
    import json
    from PySide6 import QtWidgets as W
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.show()
    app.processEvents()

    w.sim.run(.05)
    w.take_snapshot()
    w.params['robot.m2'].setValue(1.3)
    w.sim.run(.05)
    monkeypatch.setattr(W.QFileDialog, 'getExistingDirectory', lambda *args: str(tmp_path))
    w.export()
    dest = next(tmp_path.glob('scara_*'))
    assert (dest/'plots.png').stat().st_size > 10000
    assert (dest/'interface.png').stat().st_size > 10000
    assert (dest/'snapshot.csv').is_file()
    assert json.loads((dest/'events.json').read_text())['events'][-1]['kind'] == 'parameter_change'
    monkeypatch.setattr(W.QFileDialog, 'getOpenFileName', lambda *args: (str(dest/'settings.json'), ''))
    w.load_settings()
    assert w.sim.settings.robot.m2 == 1.3
    assert w.sim.t == 0
    w.close()
    app.processEvents()

def test_cartesian_editor_preview_apply_branch_and_reachability(monkeypatch):
    from PySide6 import QtWidgets as W
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.timer.stop()
    w.show()
    app.processEvents()
    errors = []
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda parent, title, message: errors.append(message))
    w.input_space.setCurrentIndex(1)
    assert w.table.horizontalHeaderItem(1).text() == 'x*, м'
    assert w.sim.settings.trajectory.coordinate_space == 'joint'  # Draft only.
    w.preview_cycle()
    assert w.joint_table.rowCount() == w.table.rowCount()
    w.apply_cycle()
    assert not errors
    assert w.sim.settings.trajectory.coordinate_space == 'cartesian'
    w.elbow.setCurrentIndex(1)
    w.preview_cycle()
    assert float(w.joint_table.item(0, 2).text()) < 0
    w.apply_cycle()
    w.params['robot.l1'].setValue(.1)
    assert w.sim.settings.robot.l1 == .5
    assert w.params['robot.l1'].value() == .5
    assert w.length_sliders['l1'].value() == 500
    assert w.params['robot.l2'].isEnabled()
    assert 'недостижима' in w.statusBar().currentMessage()
    previous = w.sim.settings.to_dict()
    w.table.item(1, 1).setText('50')
    w.preview_cycle()
    assert 'недостижима' in errors[-1]
    assert w.sim.settings.to_dict() == previous
    w.fill_cycle(w.sim.settings.trajectory)
    w.input_space.setCurrentIndex(0)
    assert w.table.horizontalHeaderItem(1).text() == 'q₁*, °'
    w.apply_cycle()
    assert w.sim.settings.trajectory.coordinate_space == 'joint'
    w.close()
    app.processEvents()


def test_feedback_switch():
    app = QApplication.instance() or QApplication([])
    w = Window()
    assert w.independent_pid.isChecked()
    w.independent_pid.setChecked(False)
    assert not w.sim.settings.independent_pid
    w.mode.setCurrentIndex(2)
    assert not w.independent_pid.isEnabled()
    w.mode.setCurrentIndex(0)
    w.independent_pid.setChecked(True)
    w.single_step()
    w.sync_linear()
    w.clear_pid()
    assert w.sim.settings.independent_pid
    w.close()
    app.processEvents()


def test_live_link_geometry_and_reach():
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.timer.stop()
    w.sim.run(.25)
    t, state = w.sim.t, w.sim.state.copy()
    assert w.length_sliders['l2'].isEnabled()
    w.length_sliders['l2'].setValue(350)
    assert w.sim.settings.robot.l1 == .5
    w.params['robot.l1'].setValue(.65)
    assert w.length_sliders['l1'].value() == 650
    assert w.sim.t == t
    np.testing.assert_array_equal(w.sim.state, state)
    inner = np.hypot(.65 + .35*np.cos(np.deg2rad(165)), .35*np.sin(np.deg2rad(165)))
    assert f'{inner:.3f}' in w.reach_label.text()
    for arm in (w.arm, w.linear_arm, w.target_arm):
        xy = np.column_stack(arm.getData())
        np.testing.assert_allclose(np.linalg.norm(np.diff(xy, axis=0), axis=1), [.65, .35])
    w.sim.run(.25)
    assert w.sim.linear_valid
    w.equal.setChecked(True)
    assert not w.length_sliders['l2'].isEnabled()
    w.length_sliders['l1'].setValue(420)
    assert w.sim.settings.robot.l1 == w.sim.settings.robot.l2 == .42
    w.close()
    app.processEvents()


def test_independent_visibility_and_recording():
    app = QApplication.instance() or QApplication([])
    w = Window()
    w.timer.stop()
    w.sim.run(.05)
    w.take_snapshot()
    w.render()
    t = w.sim.t
    for i, (key, arm, path, field) in enumerate([
            ('robot', w.arm, w.path_curve, 'q_rad'),
            ('linear', w.linear_arm, w.linear_path, 'q_linear_rad'),
            ('ref', w.target_arm, w.target_path, 'q_ref_rad')]):
        w.arm_checks[key].setChecked(False)
        assert not arm.isVisible() and not path.isVisible()
        assert w.curves[field, 1][0].isVisible()
        w.arm_checks[key].setChecked(True)
        w.plot_checks[key].setChecked(False)
        assert arm.isVisible() and not w.curves[field, 2][0].isVisible()
        assert all(not c.isVisible() for c,k,*_ in w.snapshot_curves if k == field)
        w.plot_checks[key].setChecked(True)
    assert w.sim.t == t
    w.plot_checks['robot'].setChecked(False)
    assert not w.curves['linear_difference', 1][0].isVisible()
    w.arm_checks['linear'].setChecked(False)
    w.sim.step()
    w.render()
    for field in ('i_linear_A','v_linear_rad_s','tau_linear_Nm','error_linear_rad'):
        assert np.isfinite(w.sim.history[-1][field+'_1'])
        assert w.curves[field,1][0].isVisible()
    w.linear_check.setChecked(False)
    assert not w.plot_checks['linear'].isEnabled()
    w.linear_check.setChecked(True)
    assert w.plot_checks['linear'].isEnabled() and not w.linear_arm.isVisible()
    w.close()
    app.processEvents()
