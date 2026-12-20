"""GUI tests: the custom parts drawer of the Custom button (#368): its glass singlet form, a
singlet designed there, saved, chosen and placed, and the same for a custom mirror."""

from raycrafter.core.mirror_design import OFF_AXIS, PARABOLA
from raycrafter.core.singlet_design import CONIC, MENISCUS, SingletSpec
from raycrafter.core.state import PlacedMirror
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


def test_a_mirror_is_made_in_the_drawer_listed_apart_from_the_lenses_and_placed(
    application, tmp_path
):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.model.make_singlet_part(SingletSpec(50.0, 12.7))  # a lens, not listed with mirrors
    window.show()
    palette = window.tool_palette
    texts = [action.text() for action in palette.custom_family_menu.actions()]
    assert texts == ["Add custom lens (U)", "Add custom mirror", "Add objective (datasheet) (O)"]
    palette.custom_family_menu.actions()[1].trigger()
    assert window.tools.tool == Tool.ADD_CUSTOM_MIRROR
    panel = window.custom_parts_panel
    form = window.mirror_form
    assert panel.list_title.text() == "Custom mirrors" and panel.chosen_part() is None
    assert panel.shown_form() is form and form.isVisible()
    assert not window.singlet_form.isVisible()

    # Only the conic box is for "other conic"; the angle and way round for an OAP. Enabled,
    # never shown or hidden, and the focal length's label says RFL for an OAP.
    assert not form.conic_box.isEnabled() and not form.angle_box.isEnabled()
    form.face_box.setCurrentIndex(form.face_box.findData(OFF_AXIS))
    assert form.angle_box.isEnabled() and form.collimates_box.isEnabled()
    assert form.focal_length_label.text() == "RFL ="
    form.focal_length_box.setValue(-50.0)
    assert form.mirror is None and "concave" in form.result_label.text()
    assert not form.save_button.isEnabled()
    form.face_box.setCurrentIndex(form.face_box.findData(PARABOLA))
    assert form.focal_length_label.text() == "f ="
    form.focal_length_box.setValue(100.0)
    assert "R = 200.00 mm, K = -1" in form.result_label.text()

    form.save_button.click()
    name = "Concave paraboloid f=100 Ø25.4"
    assert panel.chosen_part() == name
    assert window.side_view.placement is not None and window.side_view.placement.name == name
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 330.0)))
    mirrors = [e for e in window.model.state.elements if isinstance(e, PlacedMirror)]
    assert [(mirror.label, mirror.radius_mm, mirror.conic) for mirror in mirrors] == [
        (name, 200.0, -1.0)
    ]

    # Back with the lens tool, the lens is listed and the mirror is not.
    palette.tool_actions[Tool.ADD_CUSTOM_LENS].trigger()
    assert panel.chosen_part() == "N-BK7 f=50 Ø12.7 best form"
    rows = [panel.part_list.item(row).text() for row in range(panel.part_list.count())]
    assert not any(name in row for row in rows)
    window.close()
