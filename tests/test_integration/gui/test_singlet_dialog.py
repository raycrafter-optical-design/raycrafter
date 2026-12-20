"""GUI tests: the "New…" button of the user parts designs a glass singlet (#368)."""

from PyQt6.QtWidgets import QDialog, QDialogButtonBox

from raycrafter.core.singlet_design import CONIC, MENISCUS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.singlet_dialog import SingletDialog
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def test_the_dialog_shows_the_design_and_refuses_one_that_cannot_be_made(application):
    saved = []
    dialog = SingletDialog(None, 587.6, lambda spec, name: saved.append((spec, name)))
    ok_button = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert dialog.design is not None and ok_button.isEnabled()
    assert dialog.name_box.placeholderText() == "N-BK7 f=100 Ø25.4 best form"
    assert "R1 = " in dialog.result_label.text()

    # The shape factor box is for a meniscus only; it is enabled, never shown or hidden.
    assert not dialog.shape_factor_box.isEnabled()
    dialog.shape_box.setCurrentIndex(dialog.shape_box.findData(MENISCUS))
    assert dialog.shape_factor_box.isEnabled() and dialog.spec().shape_factor == 2.0

    dialog.focal_length_box.setValue(5.0)  # far too strong for 25.4 mm
    assert dialog.design is None and not ok_button.isEnabled()
    assert "cannot reach the rim" in dialog.result_label.text()

    dialog.focal_length_box.setValue(-80.0)
    dialog.asphere_box.setCurrentIndex(dialog.asphere_box.findData(CONIC))
    dialog.centre_thickness_box.setValue(3.0)
    assert ok_button.isEnabled() and "Front conic" in dialog.result_label.text()
    dialog.name_box.setText("Diverger")
    ok_button.click()
    ((spec, name),) = saved
    assert (spec.focal_length_mm, spec.asphere, spec.centre_thickness_mm) == (-80.0, CONIC, 3.0)
    assert spec.min_thickness_mm is None and name == "Diverger"  # "Auto"
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_a_singlet_is_made_from_the_user_parts_page_and_placed(application, monkeypatch, tmp_path):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_LENS].trigger()
    bar = window.context_bar
    assert bar.chosen_user_part() is None and bar.new_part_button.isEnabled()

    def answer(dialog: SingletDialog) -> int:
        dialog.focal_length_box.setValue(50.0)
        dialog.diameter_box.setValue(12.7)
        dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        return dialog.result()

    monkeypatch.setattr(SingletDialog, "exec", answer)
    bar.new_part_button.click()
    name = "N-BK7 f=50 Ø12.7 best form"
    assert [part.name for part in window.model.user_parts()] == [name]
    assert bar.chosen_user_part() == name
    assert window.side_view.placement is not None and window.side_view.placement.name == name

    # A second with the same name is not saved: the dialog stays open and says why.
    def answer_again(dialog: SingletDialog) -> int:
        dialog.focal_length_box.setValue(50.0)
        dialog.diameter_box.setValue(12.7)
        dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).click()
        assert "already" in dialog.result_label.text()
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(SingletDialog, "exec", answer_again)
    bar.new_part_button.click()
    assert len(window.model.user_parts()) == 1

    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 40.0)))
    assert [element.part_number for element in window.model.state.elements].count(name) == 1
    window.close()
