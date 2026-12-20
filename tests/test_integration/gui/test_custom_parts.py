"""GUI tests: the custom parts drawer of the Custom button (#368): its glass singlet form, and
a singlet designed there, saved, chosen and placed."""

from raycrafter.core.singlet_design import CONIC, MENISCUS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.singlet_form import SingletForm
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def test_the_form_shows_the_design_and_refuses_one_that_cannot_be_made(application):
    saved = []
    form = SingletForm(587.6, lambda spec, name: saved.append((spec, name)))
    assert form.design is not None and form.save_button.isEnabled()
    assert form.name_box.placeholderText() == "N-BK7 f=100 Ø25.4 best form"
    assert "R1 = " in form.result_label.text()

    # The shape factor box is for a meniscus only; it is enabled, never shown or hidden.
    assert not form.shape_factor_box.isEnabled()
    form.shape_box.setCurrentIndex(form.shape_box.findData(MENISCUS))
    assert form.shape_factor_box.isEnabled() and form.spec().shape_factor == 2.0

    form.focal_length_box.setValue(5.0)  # far too strong for 25.4 mm
    assert form.design is None and not form.save_button.isEnabled()
    assert "cannot reach the rim" in form.result_label.text()

    form.focal_length_box.setValue(-80.0)
    form.asphere_box.setCurrentIndex(form.asphere_box.findData(CONIC))
    form.centre_thickness_box.setValue(3.0)
    assert form.save_button.isEnabled() and "Front conic" in form.result_label.text()
    form.name_box.setText("Diverger")
    form.save_button.click()
    ((spec, name),) = saved
    assert (spec.focal_length_mm, spec.asphere, spec.centre_thickness_mm) == (-80.0, CONIC, 3.0)
    assert spec.min_thickness_mm is None and name == "Diverger"  # "Auto"
    assert form.name_box.text() == ""  # ready for the next


def test_a_singlet_is_made_in_the_drawer_and_placed(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_LENS].trigger()
    panel = window.custom_parts_panel
    form = window.singlet_form
    assert not window.custom_drawer.isHidden() and window.catalogue_drawer.isHidden()
    assert panel.chosen_part() is None and form.save_button.isEnabled()
    assert form.wavelength_box.value() == window.model.state.selected_field.wavelength_nm

    form.focal_length_box.setValue(50.0)
    form.diameter_box.setValue(12.7)
    form.save_button.click()
    name = "N-BK7 f=50 Ø12.7 best form"
    assert [part.name for part in window.model.user_parts()] == [name]
    assert panel.chosen_part() == name
    assert window.side_view.placement is not None and window.side_view.placement.name == name

    # A second with the same name is not saved: the form says why.
    form.focal_length_box.setValue(50.0)
    form.save_button.click()
    assert "already" in form.result_label.text()
    assert len(window.model.user_parts()) == 1

    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 40.0)))
    assert [element.part_number for element in window.model.state.elements].count(name) == 1
    window.close()
