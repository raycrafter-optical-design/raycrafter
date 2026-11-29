"""GUI tests: mounts: the tool and its panel, and the side view."""

import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox, QTableWidgetItem

from raycrafter.core import step_export
from raycrafter.core.mount_state import Bore
from raycrafter.core.mounts import front_z
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool


@pytest.fixture
def window(application, tmp_path):
    window = MainWindow()
    window.model.mounts_folder = tmp_path / "mounts"
    window.tool_palette.tool_actions[Tool.ADD_MOUNT].trigger()
    return window


def redraw(window):
    window.update_timer.stop()
    window.recompute_and_redraw()


def add_tube(window, name="Tube for 25.4 mm optics"):
    panel = window.mount_panel
    panel.available_box.setCurrentIndex(panel.available_box.findData(name))
    panel.add_button.click()
    redraw(window)
    return panel


def test_the_tool_shows_the_panel_and_adds_a_mount_about_the_first_lens(window):
    assert window.bottom_right.currentWidget() is window.mount_panel
    assert not window.mount_panel.form.isEnabled()

    panel = add_tube(window)

    lens = window.model.state.elements[0]
    middle = 0.5 * (lens.z + lens.back_z)
    assert front_z(window.model.state, 0) == pytest.approx(middle - 12.5)
    assert panel.mount_list.count() == 1 and panel.form.isEnabled()
    assert panel.name_box.text() == "Tube for 25.4 mm optics"
    assert panel.bore_table.rowCount() == 1 and not panel.axis_box.isVisible()
    assert len(window.side_view.mounts.items) == 1
    assert window.side_view.mounts.selected_index == 0
    assert window.model.history.can_undo

    window.undo()
    redraw(window)
    assert window.model.state.mounts == [] and window.side_view.mounts.items == []
    assert panel.mount_list.count() == 0


def test_the_form_changes_the_mount_and_a_refused_value_is_put_back(window):
    panel = add_tube(window)

    panel.z_box.setValue(40.0)
    panel.outer_box.setValue(60.0)
    panel.name_box.setText("mine")
    panel.name_box.setModified(True)
    panel.name_box.editingFinished.emit()
    panel.shape_box.setCurrentIndex(panel.shape_box.findData("square"))
    panel.shape_box.activated.emit(0)
    panel.add_bore()
    panel.bore_table.item(1, 2).setText("6")
    redraw(window)
    mount = window.model.state.mounts[0]
    assert (mount.name, mount.shape, mount.outer_size_mm) == ("mine", "square", 60.0)
    assert mount.bores[1] == Bore(0.0, 0.0, 6.0) and front_z(window.model.state, 0) == 40.0
    # The thin ring in front of the lens clips the 10 mm beam.
    assert min(ring.diameter_mm for ring in window.model.state.bore_surfaces()) == 6.0

    panel.bore_table.setItem(1, 2, QTableWidgetItem("90"))
    assert panel.bore_table.item(1, 2).text() == "6"  # wider than the mount: refused
    assert "does not fit" in window.statusBar().currentMessage()
    panel.bore_table.setItem(1, 2, QTableWidgetItem("wide"))
    assert panel.bore_table.item(1, 2).text() == "6"
    panel.bore_table.setCurrentCell(1, 0)
    panel.remove_bore()
    panel.remove_bore()  # the last bore cannot go
    assert len(window.model.state.mounts[0].bores) == 1


def test_a_mount_follows_a_lens_chosen_in_the_panel(window):
    panel = add_tube(window)
    panel.follows_box.setCurrentIndex(panel.follows_box.findData(0))
    panel.follows_box.activated.emit(0)
    before = front_z(window.model.state, 0)

    window.model.move_element(0, 150.0)
    redraw(window)

    assert front_z(window.model.state, 0) == pytest.approx(before + 50.0)
    assert panel.z_box.value() == pytest.approx(before + 50.0, abs=1e-3)
    assert panel.follows_box.currentData() == 0
    panel.follows_box.setCurrentIndex(panel.follows_box.findData(-1))
    panel.follows_box.activated.emit(0)
    assert window.model.state.mounts[0].anchor_id is None


class FakeDrag:
    """Stands in for pyqtgraph's drag event, in the plot's coordinates."""

    def __init__(self, down_z, z, start=False, finish=False):
        self.down, self.now = QPointF(down_z, 14.0), QPointF(z, 14.0)
        self.start, self.finish = start, finish
        self.accepted = False

    def button(self):
        return Qt.MouseButton.LeftButton

    def isStart(self):
        return self.start

    def isFinish(self):
        return self.finish

    def pos(self):
        return self.now

    def buttonDownPos(self):
        return self.down

    def accept(self):
        self.accepted = True

    def ignore(self):
        self.accepted = False


def test_a_mount_is_dragged_by_its_wall_and_clicked_to_select_it(window):
    add_tube(window)
    window.tools.escape()
    assert window.mount_panel.selected_index is None
    item = window.side_view.mounts.items[0]
    start = front_z(window.model.state, 0)
    # The walls hold it; the opening between them leaves the lens within reach.
    assert item.shape().contains(QPointF(start + 5.0, 14.0))
    assert not item.shape().contains(QPointF(start + 5.0, 0.0))

    item.mouseDragEvent(FakeDrag(start + 5.0, start + 5.0, start=True))
    item.mouseDragEvent(FakeDrag(start + 5.0, start + 25.0))
    assert window.is_dragging()
    assert front_z(window.model.state, 0) == pytest.approx(start + 20.0)
    item.mouseDragEvent(FakeDrag(start + 5.0, start + 35.0, finish=True))
    assert not window.is_dragging()
    assert front_z(window.model.state, 0) == pytest.approx(start + 30.0)

    window.side_view.mount_clicked.emit(0)
    assert window.tool_palette.current_tool() == Tool.ADD_MOUNT
    assert window.mount_panel.selected_index == 0


def test_delete_removes_the_mount_under_the_pointer(window):
    add_tube(window)
    window.side_view.mounts.set_hovered(0)
    window.delete_under_pointer()
    assert window.model.state.mounts == [] and len(window.model.state.elements) == 1


def test_a_mount_is_saved_and_added_again(window, monkeypatch):
    panel = add_tube(window)
    panel.name_box.setText("my tube")
    panel.name_box.setModified(True)
    panel.name_box.editingFinished.emit()
    panel.save_definition()
    assert panel.available_box.findData("my tube") >= 0
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Save)
    panel.save_definition()  # replaces it after asking
    add_tube(window, "my tube")
    assert [mount.name for mount in window.model.state.mounts] == ["my tube", "my tube"]


def test_clashes_are_listed_and_a_step_mount_can_be_added_and_turned(window, monkeypatch, tmp_path):
    messages = []
    monkeypatch.setattr(
        QMessageBox, "information", lambda _parent, _title, text: messages.append(text)
    )
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, text: pytest.fail(text))
    panel = add_tube(window)
    panel.clash_button.click()  # the 50.8 mm lens does not fit the 25.4 mm tube
    assert "ACT508-200-A and Tube for 25.4 mm optics overlap" in messages.pop()
    assert QApplication.overrideCursor() is None

    tube_only = MainWindow().model
    tube_only.state.elements.clear()
    tube_only.add_mount(window.model.state.mounts[0], 0.0)
    tube_only.change_mount(0, bores=[Bore(0.0, 20.0, 25.4), Bore(20.0, 5.0, 20.0)])
    step_path = tube_only.save_step(tmp_path / "VENDOR.step").file_path
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(step_path), ""))

    panel.step_button.click()
    window.show()
    redraw(window)
    mount = window.model.state.mounts[1]
    assert mount.name == "VENDOR" and mount.bores[0].diameter_mm == 25.4
    assert panel.axis_box.isVisible() and panel.axis_box.currentData() == "+z"

    panel.axis_box.setCurrentIndex(panel.axis_box.findData("-z"))
    panel.axis_box.activated.emit(0)
    assert window.model.state.mounts[1].bores[0].diameter_mm == 20.0  # the ring is in front
    window.close()


def test_a_failure_of_the_cad_library_is_shown(window, monkeypatch):
    messages = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda _parent, _title, text: messages.append(text)
    )
    monkeypatch.setattr(step_export, "step_available", lambda: False)
    window.mount_panel.check_clashes()
    assert "raycrafter[cad]" in messages.pop()
    assert QApplication.overrideCursor() is None
