"""GUI tests: the custom parts drawer of the Custom button (#368): its glass singlet form, a
singlet designed there, saved, chosen and placed, and the same for a custom mirror."""

import pytest
from PyQt6.QtWidgets import QInputDialog, QMessageBox

from raycrafter.core.mirror_design import OFF_AXIS, PARABOLA, SPHERE, MirrorSpec
from raycrafter.core.singlet_design import CONIC, MENISCUS, SingletSpec
from raycrafter.core.state import PlacedMirror
from raycrafter.gui.agent_link import AgentLink
from raycrafter.gui.custom_part_actions import ASSEMBLY, part_kind, part_label
from raycrafter.gui.custom_parts_panel import LENS, MIRROR
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.mirror_form import MirrorForm
from raycrafter.gui.singlet_form import SingletForm
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis

NARROW_SCREEN_PX = 1150  # as in test_window.py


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
    assert texts == [
        "Add custom lens (U)",
        "Add custom mirror",
        "Add saved assembly",
        "Add objective (datasheet) (O)",
    ]
    palette.custom_family_menu.actions()[1].trigger()
    assert window.tools.tool == Tool.ADD_CUSTOM_MIRROR
    panel = window.custom_parts_panel
    form = window.mirror_form
    assert panel.title_label.text() == "Custom mirrors" and panel.chosen_part() is None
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
    rows = [row.text(0) for row in panel.rows()]
    assert not any(name in row for row in rows)
    window.close()


def test_each_form_fits_the_drawer_of_a_small_window(application, tmp_path):
    """The forms scroll only up and down: at 1150 px each must fit the drawer's width."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.resize(NARROW_SCREEN_PX, 800)
    window.show()
    panel = window.custom_parts_panel
    for tool in (Tool.ADD_CUSTOM_LENS, Tool.ADD_CUSTOM_MIRROR, Tool.ADD_OBJECTIVE):
        window.tool_palette.tool_actions[tool].trigger()
        drawer = window.custom_drawer
        drawer.slide.stop()
        drawer.slide.setCurrentTime(drawer.slide.duration())  # fully in
        application.processEvents()
        viewport_px = panel.form_scroll.viewport().width()
        assert panel.shown_form().minimumSizeHint().width() <= viewport_px, tool
        assert drawer.geometry().right() < window.width()
    window.close()


@pytest.mark.parametrize("size", [(NARROW_SCREEN_PX, 800), (1440, 900)])
def test_the_drawer_fits_its_content_without_scrolling_or_squeezing(application, tmp_path, size):
    """As wide as its list and form need, no wider; the form at its natural width; and on a
    usual screen no scroll bar."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.resize(*size)
    window.show()
    panel = window.custom_parts_panel
    drawer = window.custom_drawer
    for tool in (Tool.ADD_CUSTOM_LENS, Tool.ADD_CUSTOM_MIRROR, Tool.ADD_OBJECTIVE):
        window.tool_palette.tool_actions[tool].trigger()
        drawer.slide.stop()
        drawer.slide.setCurrentTime(drawer.slide.duration())  # fully in
        application.processEvents()
        assert panel.width() == panel.minimumSizeHint().width(), tool  # no room to spare
        assert panel.shown_form().width() >= panel.shown_form().sizeHint().width(), tool
        assert not panel.form_scroll.verticalScrollBar().isVisible(), tool
    window.close()


def test_the_drawer_narrows_when_a_narrower_form_is_shown_in_it(application, tmp_path):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.resize(1440, 900)
    window.show()
    panel = window.custom_parts_panel
    widths = {}
    for tool in (Tool.ADD_CUSTOM_LENS, Tool.ADD_OBJECTIVE):
        window.tool_palette.tool_actions[tool].trigger()
        window.custom_drawer.slide.stop()
        window.custom_drawer.slide.setCurrentTime(window.custom_drawer.slide.duration())
        application.processEvents()
        widths[tool] = panel.width()
    assert widths[Tool.ADD_OBJECTIVE] < widths[Tool.ADD_CUSTOM_LENS] / 2  # no list, short form
    window.close()


def test_the_drawer_widens_when_a_wider_form_is_shown_in_it(application, tmp_path):
    """Switching custom mirror to custom lens with the drawer open fits it to the lens form."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.resize(1090, 800)
    window.show()
    panel = window.custom_parts_panel
    drawer = window.custom_drawer
    for tool in (Tool.ADD_CUSTOM_MIRROR, Tool.ADD_CUSTOM_LENS):
        window.tool_palette.tool_actions[tool].trigger()
        drawer.slide.stop()
        drawer.slide.setCurrentTime(drawer.slide.duration())  # fully in
        application.processEvents()
        assert panel.width() >= panel.minimumSizeHint().width(), tool
    window.close()


def test_a_part_is_renamed_and_deleted_from_the_drawer(application, tmp_path, monkeypatch):
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.model.make_mirror_part(MirrorSpec(100.0, 25.4, PARABOLA), name="Primary")
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_MIRROR].trigger()
    panel = window.custom_parts_panel
    assert panel.chosen_part() == "Primary" and panel.rename_button.isEnabled()

    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("Big primary", True))
    panel.rename_button.click()
    assert panel.chosen_part() == "Big primary"
    assert window.side_view.placement.name == "Big primary"

    answers = iter([QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes])
    monkeypatch.setattr(QMessageBox, "question", lambda *args: next(answers))
    panel.delete_button.click()  # asked, and refused
    assert [part.name for part in window.model.user_parts()] == ["Big primary"]
    panel.delete_button.click()
    assert window.model.user_parts() == []
    assert panel.chosen_part() is None and not panel.rename_button.isEnabled()
    window.close()


def test_the_drawer_lists_the_parts_an_agent_makes_renames_and_deletes(application, tmp_path):
    """The drawer is read again after an agent's part tool, not only when chosen anew."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_MIRROR].trigger()
    panel = window.custom_parts_panel
    assert panel.chosen_part() is None
    link = AgentLink(window, tmp_path / "agent_link.json")  # not started: called directly
    link._run_on_model("make_mirror_part", {"focal_length_mm": 100.0, "diameter_mm": 25.4})
    assert panel.chosen_part() == "Concave sphere f=100 Ø25.4"
    assert window.side_view.placement.name == "Concave sphere f=100 Ø25.4"
    link._run_on_model(
        "rename_user_part", {"name": "Concave sphere f=100 Ø25.4", "new_name": "Primary"}
    )
    assert panel.chosen_part() == "Primary"
    link._run_on_model("delete_user_part", {"name": "Primary"})
    assert panel.chosen_part() is None and window.side_view.placement is None
    window.close()


def test_the_mirror_form_starts_with_a_sphere_as_scripts_do(application):
    form = MirrorForm(lambda spec, name: None)
    assert form.face_box.currentData() == MirrorSpec(100.0, 25.4).face == SPHERE


def test_a_number_typed_but_not_applied_is_saved(application):
    """On macOS a clicked button takes no focus, so a box's typed text is not yet its value
    when Save is pressed: the forms apply it first."""
    saved = []
    form = MirrorForm(lambda spec, name: saved.append(spec))
    form.focal_length_box.lineEdit().setText("250")  # typed; valueChanged not yet sent
    assert form.focal_length_box.value() == 100.0
    form.save_button.click()
    assert saved[-1].focal_length_mm == 250.0

    singlets = []
    singlet = SingletForm(587.6, lambda spec, name: singlets.append(spec))
    singlet.diameter_box.lineEdit().setText("12.7")
    singlet.name_box.setText("Small")
    singlet.name_box.returnPressed.emit()  # Enter in the name box saves too
    assert singlets[-1].diameter_mm == 12.7


def test_with_nothing_to_place_a_click_on_the_bench_selects_the_element(application, tmp_path):
    """As with the catalogue (#454): an empty custom drawer does not trap the click."""
    window = MainWindow(act508_model())
    window.model.parts_folder = tmp_path  # no parts: nothing follows the pointer
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_MIRROR].trigger()
    assert window.side_view.placement is None
    window.tools.on_element_selected(0)
    assert window.tools.tool == Tool.MOVE and window.custom_drawer.isHidden()
    assert window.side_view.selected_index == 0
    window.close()


def test_parts_are_sorted_by_kind_and_a_renamed_mirror_is_labelled_anew(application, tmp_path):
    window = MainWindow(act508_model())
    model = window.model
    model.parts_folder = tmp_path
    model.make_singlet_part(SingletSpec(50.0, 12.7), name="Lens")
    model.make_mirror_part(MirrorSpec(100.0, 25.4, PARABOLA), name="Mirror")
    model.add_lens("LA1509-A")
    model.make_assembly(0, 1)
    model.save_user_part(0, "Pair")
    kinds = {part.name: part_kind(part) for part in model.user_parts()}
    assert kinds == {"Lens": LENS, "Mirror": MIRROR, "Pair": ASSEMBLY}
    labels = {part.name: part_label(part) for part in model.user_parts()}
    assert labels["Mirror"] == "Mirror  (⌀ 25.4 mm)"

    window.show()
    window.tool_palette.tool_actions[Tool.ADD_CUSTOM_MIRROR].trigger()
    model.rename_user_part("Mirror", "Primary")
    (mirror,) = model.user_part("Primary").elements
    assert mirror.label == "Primary"  # the bench shows the new name
    window.close()
