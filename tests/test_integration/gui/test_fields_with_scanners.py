"""GUI tests: with scanners on the bench the light is beams only and the scanners set the
beam's angle and offsets (#487)."""

import pytest

from raycrafter.core import scanners
from raycrafter.core.model import OpticalModel
from raycrafter.gui.field_controls import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool

from .test_fold_mirrors import window_with_a_placed_mirror

SET_BY_SCANNERS = ("angle_deg", "offset_mm", "offset_x_mm")
ANGLE_COLUMN = 3  # of the field table
WIDTH_COLUMN = 2


@pytest.fixture
def window(application):
    window = window_with_a_placed_mirror(application)  # a fold mirror, not yet a scanner
    window.resize(1440, 800)
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    application.processEvents()
    yield window
    window.close()


def geometries(editor) -> dict[str, tuple]:
    """Where each control the scanners affect is, and how big (x, y, width, height)."""
    controls = {
        "light": editor.light_kind_box,
        "list": editor.field_list,
        "profile": editor.profile_box,
        "fill stop": editor.fill_stop_box,
        "round": editor.round_box,
        **editor.value_sliders,
    }
    found = {}
    for name, widget in controls.items():
        corner = widget.mapTo(editor, widget.rect().topLeft())
        found[name] = (corner.x(), corner.y(), widget.width(), widget.height())
    return found


def place_scanner(window) -> None:
    """Make the placed mirror (element 1) scan."""
    window.model.set_mirror_scan(1)
    window.recompute_and_redraw()
    window.field_editor.follow_phantom()


def enabled_kinds(box) -> list:
    return [box.itemData(row) for row in range(box.count()) if box.model().item(row).isEnabled()]


def test_other_kinds_of_light_are_greyed_out_with_a_scanner(window):
    box = window.field_editor.light_kind_box
    assert enabled_kinds(box) == [False, True, GUIDE_LIGHT, PHANTOM_LIGHT]

    place_scanner(window)
    assert enabled_kinds(box) == [False]
    assert box.currentData() is False

    window.model.set_mirror_scan(1, False)
    window.recompute_and_redraw()
    assert not scanners.has_scanners(window.model.state)
    window.field_editor.follow_phantom()
    assert enabled_kinds(box) == [False, True, GUIDE_LIGHT, PHANTOM_LIGHT]


def test_a_mirror_may_not_scan_with_object_points(window):
    window.model.set_finite_object(True)
    with pytest.raises(ValueError, match="beam"):
        window.model.set_mirror_scan(1)


def test_the_angle_and_offsets_are_greyed_out_and_nothing_moves(window, application):
    editor = window.field_editor
    before = geometries(editor)
    assert all(editor.value_sliders[name].isEnabled() for name in SET_BY_SCANNERS)
    assert editor.field_list.may_edit(ANGLE_COLUMN)

    place_scanner(window)
    application.processEvents()
    assert not any(editor.value_sliders[name].isEnabled() for name in SET_BY_SCANNERS)
    assert geometries(editor) == before

    # The width, the wavelength and the profile are still the user's.
    editor.value_sliders["diameter_mm"].box.setValue(3.0)
    assert {light.diameter_mm for light in window.model.state.fields} == {3.0}
    assert editor.value_sliders["wavelength_nm"].isEnabled()
    assert editor.profile_box.isEnabled()
    assert editor.field_list.may_edit(WIDTH_COLUMN)
    assert not editor.field_list.may_edit(ANGLE_COLUMN)


def bar_geometries(settings) -> dict[str, tuple]:
    """Where the field bar's controls are (x, y, width, height), relative to the bar's page."""
    found = {}
    for name, widget in {
        "field": settings.field_box,
        "width": settings.sliders["diameter_mm"],
        "slot": settings.beam_slot,
    }.items():
        corner = widget.mapTo(settings, widget.rect().topLeft())
        found[name] = (corner.x(), corner.y(), widget.width(), widget.height())
    return found


def test_the_context_bar_swaps_angle_and_offset_for_the_wavelength_and_stays_as_wide(
    window, application
):
    """The drop-down takes the room its longer names need (#645) from the slot of the angle and
    offset: what is right of them stays, and so does everything as a field is picked."""
    window.tools.escape()
    window.resize(1150, 700)
    settings = window.context_bar.field_settings
    settings.refresh()
    application.processEvents()
    before = bar_geometries(settings)
    assert settings.sliders["angle_deg"].isVisibleTo(settings)
    assert not settings.wavelength_box.isVisibleTo(settings)
    place_scanner(window)
    settings.refresh()
    application.processEvents()
    scanning = bar_geometries(settings)
    (x, _y, width_px, _h), (x_before, _y, width_before_px, _h) = scanning["slot"], before["slot"]
    assert x + width_px == x_before + width_before_px
    assert scanning["field"][2] > before["field"][2]
    for row in range(settings.field_box.count()):
        settings._on_field_chosen(row)
        application.processEvents()
        assert bar_geometries(settings) == scanning
    settings._on_field_chosen(1)
    # No angle or offset at all, not even greyed out; a wavelength box in their place.
    assert not settings.sliders["angle_deg"].isVisibleTo(settings)
    assert not settings.sliders["offset_mm"].isVisibleTo(settings)
    assert settings.wavelength_box.isVisibleTo(settings)
    assert settings.sliders["diameter_mm"].isEnabled()
    settings.wavelength_box.setValue(640.0)
    assert {light.wavelength_nm for light in window.model.state.fields} == {640.0}
    window.model.set_mirror_scan(1, False)
    window.recompute_and_redraw()
    settings.refresh()
    assert settings.sliders["angle_deg"].isVisibleTo(settings)
    assert not settings.wavelength_box.isVisibleTo(settings)
    assert bar_geometries(settings) == before


def test_the_fields_window_hides_the_angle_and_offsets_and_keeps_their_room(window, application):
    editor = window.field_editor
    before = geometries(editor)
    assert editor.column_labels[ANGLE_COLUMN].text() == "Angle"
    place_scanner(window)
    application.processEvents()
    assert editor.column_labels[ANGLE_COLUMN].text() == ""
    assert not editor.value_sliders["offset_mm"].isVisibleTo(editor)
    assert geometries(editor) == before
    assert not editor.wavelengths_button.isEnabled()  # one wavelength while scanning
    assert not editor.add_button.isEnabled()
    window.model.set_mirror_scan(1, False)
    window.recompute_and_redraw()
    application.processEvents()
    assert editor.column_labels[ANGLE_COLUMN].text() == "Angle"
    assert editor.wavelengths_button.isEnabled()
    assert geometries(editor) == before


def test_the_width_is_capped_at_the_rated_beam_of_a_catalogue_scanner(application):
    window = MainWindow(OpticalModel(empty=True))  # no lens in front of the scanner
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    settings = window.context_bar.field_settings
    editor = window.field_editor
    slider = settings.sliders["diameter_mm"]
    usual_maximum = slider.box.maximum()
    assert usual_maximum > 5.7
    window.model.insert_scanner("GVS002", 50.0)
    window.recompute_and_redraw()
    settings.refresh()
    editor.refresh()
    # the GVS002 passes 5.7 mm at the default +/-5 deg
    assert slider.box.maximum() == 5.7 and slider.slider_maximum == 5.7
    assert editor.value_sliders["diameter_mm"].box.maximum() == 5.7
    assert slider.box.value() == 5.7  # placing set the beams to it
    window.model.delete_element(1)
    window.model.delete_element(0)
    window.recompute_and_redraw()
    settings.refresh()
    editor.refresh()
    assert slider.box.maximum() == usual_maximum
    assert slider.slider_maximum == 50.0
    window.close()
