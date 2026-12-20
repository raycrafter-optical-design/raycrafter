"""GUI tests: with scanners on the bench the light is beams only and the scanners set the
beam's angle and offsets (#487)."""

import pytest
from PyQt6.QtWidgets import QCheckBox

from raycrafter.core import scanners
from raycrafter.gui.field_editor import GUIDE_LIGHT, PHANTOM_LIGHT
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


def test_the_context_bar_greys_out_the_angle_and_y_offset(window):
    window.tools.escape()
    settings = window.context_bar.field_settings
    place_scanner(window)
    settings.refresh()
    assert not settings.sliders["angle_deg"].isEnabled()
    assert not settings.sliders["offset_mm"].isEnabled()
    assert settings.sliders["diameter_mm"].isEnabled()
    assert not settings.sliders["angle_deg"].isHidden()  # the room stays


def test_there_is_no_scan_mirror_box(window):
    texts = [box.text() for box in window.field_editor.findChildren(QCheckBox)]
    assert "Scan mirror" not in texts and "Underfilled" not in texts
