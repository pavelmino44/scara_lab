import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import json
import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets as W
from PySide6.QtTest import QTest
from scara.gui import Window
from scara.tuning_dialog import TuningDialog


@pytest.fixture
def window():
    app = W.QApplication.instance() or W.QApplication([])
    w = Window()
    w.timer.stop()
    w.show()
    app.processEvents()
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


def test_matrices_remain_scrolled(window):
    w = window
    w.bottom.setCurrentIndex(1)
    w.matrices.setFixedSize(330, 160)
    W.QApplication.processEvents()
    bars = [w.matrices.verticalScrollBar(), w.matrices.horizontalScrollBar()]
    for bar in bars:
        assert bar.maximum() > 30
        bar.setValue(30)
    before = w.matrices.toPlainText()
    for _ in range(5):
        w.single_step()
        W.QApplication.processEvents()
        assert [bar.value() for bar in bars] == [30, 30]
    assert before != w.matrices.toPlainText()


def test_switches_do_not_transfer_manual_units_and_apply_restores_pid(window):
    w = window
    w.mode.setCurrentIndex(1)
    w.params['manual.0'].setValue(12)
    w.single_step()
    assert w.sim.command[0] == 12
    w.mode.setCurrentIndex(2)
    assert w.sim.settings.manual == [0, 0]
    assert 'Н·м' in w.params['manual.0'].suffix()
    w.params['manual.0'].setValue(3)
    w.single_step()
    w.zero_manual()
    t, state = w.sim.t, w.sim.state.copy()
    w.apply_cycle()
    assert w.mode.currentData() == w.sim.settings.mode == 'pid'
    assert not w.manual_sliders[0].isEnabled() and w.controls.isTabEnabled(2)
    assert w.sim.t == w.sim.trajectory_origin == t
    np.testing.assert_array_equal(w.sim.state[:6], state[:6])
    np.testing.assert_array_equal(w.sim.state[6:], state[:6])
    w.single_step()
    assert np.linalg.norm(w.sim.command) > 0


def test_xy_mouse_input_and_first_point(window):
    w = window
    w.params['robot.l2'].setValue(.3)
    w.params['initial_offset_deg.0'].setValue(25)
    w.mode.setCurrentIndex(2)
    w.single_step()
    w.take_snapshot()
    w.new_xy()
    def click(x, y):
        point = w.view.getViewBox().mapViewToScene(QtCore.QPointF(x, y))
        QTest.mouseClick(w.view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=w.view.mapFromScene(point))
        W.QApplication.processEvents()
    click(0, 0)
    assert w.table.rowCount() == 0 and 'недостижима' in w.cycle_message.text()
    click(.45, .2)
    click(.32, .5)
    assert w.table.rowCount() == 2
    w.close_cycle()
    click(.55, -.2)
    assert w.table.rowCount() == 4
    w.pick_action.setCurrentIndex(1)
    w.table.setCurrentCell(0, 1)
    click(.35, .3)
    points = np.array(w.read_cycle_points())
    np.testing.assert_allclose(points[0, 1:], [.35, .3], atol=.01)
    np.testing.assert_allclose(points[-1, 1:], points[0, 1:])
    np.testing.assert_array_equal(points[:, 0], [0, 2, 4, 6])
    w.toggle()
    w.place_first()
    assert not w.running and w.sim.t == 0 and w.snapshot
    assert w.sim.settings.mode == 'pid' and not w.pick.isChecked()
    assert w.sim.settings.initial_offset_deg == [0, 0]
    assert len(w.sim.history) == 1
    np.testing.assert_allclose(w.sim.model.forward(w.sim.state[:2])[-1], points[0, 1:])
    np.testing.assert_array_equal(w.sim.state[:6], w.sim.state[6:])
    assert not np.any(w.sim.state[2:6])
    click(.4, .5)
    np.testing.assert_array_equal(w.read_cycle_points(), points)


def test_trajectory_file_isolated_and_atomic(window, monkeypatch, tmp_path):
    w = window
    errors = []
    path = tmp_path/'test.json'
    for action in ['getSaveFileName', 'getOpenFileName']:
        monkeypatch.setattr(W.QFileDialog, action, lambda *args: (str(path), ''))
    monkeypatch.setattr(W.QMessageBox, 'warning', lambda _, title, message: errors.append(message))
    w.input_space.setCurrentIndex(1)
    w.elbow.setCurrentIndex(1)
    w.interpolation.setCurrentIndex(2)
    w.save_cycle()
    obj = json.loads(path.read_text())
    assert set(obj) == {'points', 'coordinate_space', 'loop', 'elbow', 'interpolation'}
    w.mode.setCurrentIndex(2)
    w.params['robot.m2'].setValue(1.3)
    w.single_step()
    active = w.sim.settings.to_dict()
    w.new_xy()
    w.load_cycle()
    assert not errors and w.sim.settings.to_dict() == active and w.sim.t > 0
    assert w.editor_trajectory().elbow == 'negative' and w.editor_trajectory().interpolation == 'step'
    assert w.read_cycle_points() == obj['points']
    for invalid in ['{}', '{', '{"points":[[0,0,9],[1,0,9]],"coordinate_space":"cartesian"}']:
        path.write_text(invalid)
        w.load_cycle()
        assert w.read_cycle_points() == obj['points']
        assert w.sim.settings.to_dict() == active
    assert len(errors) == 3
    w.apply_cycle()
    w.sim.export(tmp_path)
    assert json.loads((tmp_path/'cyclogram.json').read_text()) == obj
    path.write_text(json.dumps(active))
    w.load_cycle()
    assert w.editor_trajectory().coordinate_space == 'joint'
    assert w.sim.settings.mode == 'pid'


def test_theme_and_zone_do_not_affect_simulation(window):
    w = window
    w.params['robot.l2'].setValue(.3)
    assert not w.zone.path().contains(QtCore.QPointF(.1, 0))
    assert w.zone.path().contains(QtCore.QPointF(.6, 0))
    assert not w.zone.path().contains(QtCore.QPointF(.9, 0))
    w.zone_check.setChecked(False)
    before = w.sim.settings.to_dict()
    w.single_step()
    data = list(w.sim.history)
    original = w.arm.opts['pen'].color()
    w.theme.setCurrentIndex(1)
    assert original != w.arm.opts['pen'].color()
    assert not w.zone.isVisible()
    w.zone_check.setChecked(True)
    w.theme.setCurrentIndex(0)
    assert original == w.arm.opts['pen'].color() and w.zone.isVisible()
    assert data == list(w.sim.history) and before == w.sim.settings.to_dict()


def test_pid_preview_and_apply(window, monkeypatch):
    w = window
    w.toggle()
    before = w.sim.settings.pid.kp.copy()
    def select(dialog):
        dialog.inputs[0].setValue(1)
        assert not dialog.apply.isEnabled()
        dialog.inputs[0].setValue(14)
        assert dialog.apply.isEnabled()
        assert before == w.sim.settings.pid.kp
        return W.QDialog.DialogCode.Accepted
    monkeypatch.setattr(TuningDialog, 'exec', select)
    w.tune_pid()
    assert not w.running
    np.testing.assert_allclose(w.sim.settings.pid.kp, [101.3723, 29.4906])
    np.testing.assert_allclose(w.sim.settings.pid.kd, [7.9762, .5408], atol=1e-4)
    assert w.sim.events[-1]['kind'] == 'pid_reset'


def test_manual_pause_marker_and_resume_without_applying_draft(window):
    w = window
    w.lin_ref.setCurrentIndex(w.lin_ref.findData('fixed'))
    w.params['linear_q_deg.0'].setValue(12.3)
    w.params['linear_q_deg.1'].setValue(48.5)
    assert w.sim.settings.linear_q_deg == [12.3, 48.5]
    w.sim.run(.25)
    w.render()
    position = w.cycle_marker.value()
    pose = w.sim.state[:2].copy()
    w.mode.setCurrentIndex(1)
    w.table.item(1, 1).setText('bad draft')
    w.params['manual.0'].setValue(3.)
    w.sim.run(.06)
    w.render()
    assert w.cycle_marker.value() == position
    assert 'Циклограмма на паузе' in w.live_note.text()
    assert not w.lin_ref.isEnabled() and w.lin_ref.currentData() == 'fixed'
    assert not w.params['linear_q_deg.0'].isEnabled()
    np.testing.assert_array_equal(w.sim.fixed_pose, pose)
    w.linear_check.setChecked(False)
    w.resume_pid.click()
    assert w.sim.settings.mode == 'pid'
    assert w.lin_ref.isEnabled() and w.lin_ref.currentData() == 'fixed'
    assert w.params['linear_q_deg.0'].isEnabled() and w.linear_check.isChecked()
    assert w.sim.settings.linear_q_deg == [12.3, 48.5]
    assert w.table.item(1, 1).text() == 'bad draft'
    w.single_step()
    assert w.cycle_marker.value() == pytest.approx(position+.01)


def test_manual_temporary_reference_and_top_switch(window):
    w = window
    w.linear_check.setChecked(False)
    w.mode.setCurrentIndex(2)
    assert w.lin_ref.currentData() == 'fixed'
    w.linear_check.setChecked(True)
    w.single_step()
    w.mode.setCurrentIndex(0)
    assert w.lin_ref.currentData() == 'trajectory' and w.lin_ref.isEnabled()
    assert not w.sim.settings.linear_enabled and not w.linear_check.isChecked()
    assert w.sim.fixed_pose is None


def test_live_limit_and_workspace(window):
    w = window
    box = w.params['robot.q2_limit_deg']
    box.setValue(120)
    assert '0.500' in w.reach_label.text()
    assert not w.zone.path().contains(QtCore.QPointF(.45, 0))
    assert w.zone.path().contains(QtCore.QPointF(.55, 0))
    box.setValue(50)
    assert box.value() == w.sim.settings.robot.q2_limit_deg == 120
    assert 'строка 1' in w.statusBar().currentMessage()
    w.params['initial_offset_deg.1'].setValue(70)
    assert w.params['initial_offset_deg.1'].value() == 0
    w.new_xy()
    w.put_xy(.4, 0)
    assert w.table.rowCount() == 0
    w.put_xy(.5, 0)
    assert w.table.rowCount() == 1


def test_dialog_paths_and_save_load(window, tmp_path, monkeypatch):
    from pathlib import Path
    from scara import paths
    monkeypatch.setattr(paths, 'ROOT', tmp_path/'root')
    monkeypatch.chdir(tmp_path)
    w = window
    calls = []
    def save(parent, label, name, filters):
        calls.append(Path(name))
        return name, filters
    def load(parent, label, name, filters):
        assert Path(name) == calls[-1].parent
        return str(calls[-1]), filters
    monkeypatch.setattr(W.QFileDialog, 'getSaveFileName', save)
    monkeypatch.setattr(W.QFileDialog, 'getOpenFileName', load)
    monkeypatch.setattr(W.QFileDialog, 'getExistingDirectory',
                        lambda parent, label, name: calls.append(Path(name)) or '')
    w.params['robot.q2_limit_deg'].setValue(150)
    w.save_settings()
    w.params['robot.q2_limit_deg'].setValue(160)
    w.load_settings()
    assert w.sim.settings.robot.q2_limit_deg == 150
    w.save_cycle()
    w.new_xy()
    w.load_cycle()
    assert w.table.rowCount() == 5
    w.export()
    assert calls == [paths.ROOT/'settings/scara_settings.json', paths.ROOT/'cyclograms/cyclogram.json',
                     paths.ROOT/'experiments']
    assert all(p.exists() for p in calls)
    assert not paths.experiment_path().exists()


def test_theme_switch_while_running_preserves_draft_and_curves(window):
    w = window
    w.resize(1150, 760)
    w.sim.run(.25)
    w.take_snapshot()
    w.table.item(1, 2).setText('17.25')
    w.arm_checks['linear'].setChecked(False)
    w.plot_checks['ref'].setChecked(False)
    w.toggle()
    t = w.sim.t
    for theme in (1, 0):
        w.theme.setCurrentIndex(theme)
        W.QApplication.processEvents()
        assert w.running and w.sim.t == t
        assert w.table.item(1, 2).text() == '17.25'
        assert w.snapshot and not w.linear_arm.isVisible()
        assert not w.curves['q_ref_rad', 1][0].isVisible()
        assert w.view.backgroundBrush().color().name() == w.theme_colors['plot'].lower()
        assert w.view.backgroundBrush().color() == w.angle_plot.backgroundBrush().color()
        assert not w.start.icon().isNull() and not w.logo.pixmap().isNull()
        for curve, source in w.colored_curves:
            assert curve.opts['pen'].color().name() == w.theme_colors[source].lower()
        assert w.ticks.isVisible() == w.zone_check.isChecked()
    w.toggle()
