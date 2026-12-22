"""The light guide in the window (#330): an entry of the field editor's "Light" drop-down, with
its core diameter and NA, the profile and fill factor of a beam, and a drawing of the fibre in
place of the list of fields (Rob, 261209: a source of its own, not a set of fields)."""

import copy

from PyQt6.QtWidgets import QInputDialog

from raycrafter.core.state import BeamProfile, LightGuide
from raycrafter.gui.field_controls import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.test_integration.gui.test_fields import editor_of_a_new_window
from tests.test_integration.gui.test_tissue_phantom import choose_light, settle


def shown(editor, name: str) -> bool:
    return editor.value_sliders[name].isVisibleTo(editor)


def test_choosing_a_light_guide_shows_its_values_and_its_profile(application):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    state = window.model.state
    assert state.light_guide.diameter_mm == LightGuide().diameter_mm and len(state.fields) == 3
    assert state.beam_profile == BeamProfile.GAUSSIAN
    assert shown(editor, "guide_diameter_mm") and shown(editor, "guide_numerical_aperture")
    assert not shown(editor, "wavelength_nm")  # several: set with "λ", shown in the drawing
    assert editor.list_stack.currentWidget() is editor.guide_wavelength_list  # no fields
    assert editor.guide_wavelength_list.count() == 1  # one wavelength, one row
    assert editor.fibre_sketch.isVisibleTo(editor)
    assert "core 0.2 mm, NA 0.22" in editor.fibre_sketch.toolTip()
    assert editor.wavelengths_button.isEnabled() and not editor.hue_strip.isEnabled()
    assert not shown(editor, "height_y_mm") and not shown(editor, "numerical_aperture")
    assert not shown(editor, "diameter_mm")
    assert editor.profile_box.isVisibleTo(editor) and editor.fill_group.isVisibleTo(editor)
    assert editor.add_button.isEnabled() and not editor.remove_button.isEnabled()
    assert window.side_view.source_label.toPlainText() == "light guide"
    window.close()


def test_its_sliders_move_its_points_and_undo_takes_them_back(application):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    editor.value_sliders["guide_diameter_mm"].box.setValue(2.0)
    settle(window, application)
    state = window.model.state
    assert [light.height_y_mm for light in state.fields] == [0.0, 1.0, -1.0]
    editor.set_guide_value("guide_numerical_aperture", 1.5)  # a script's: not in air
    settle(window, application)
    assert window.model.state.light_guide.numerical_aperture == LightGuide().numerical_aperture
    assert editor.value_sliders["guide_numerical_aperture"].box.value() == 0.22
    window.undo()
    settle(window, application)
    assert window.model.state.light_guide.diameter_mm == LightGuide().diameter_mm
    window.undo()  # choosing the guide was one step
    settle(window, application)
    assert window.model.state.light_guide is None and not window.model.state.has_finite_object
    assert editor.light_kind_box.currentData() is False
    window.close()


def test_other_light_takes_the_guide_away(application):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    choose_light(window, True)  # object points: the user's own field, made a point
    settle(window, application)
    assert window.model.state.light_guide is None and len(window.model.state.fields) == 1
    assert not shown(editor, "offset_mm") and editor.add_button.isEnabled()
    assert editor.list_stack.currentWidget() is editor.field_list
    assert not editor.profile_box.isVisibleTo(editor)
    choose_light(window, GUIDE_LIGHT)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert window.model.state.light_guide is None
    assert window.model.state.tissue_phantom is not None
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    assert window.model.state.tissue_phantom is None
    assert window.model.state.light_guide is not None
    choose_light(window, False)
    settle(window, application)
    assert window.model.state.light_guide is None and not window.model.state.has_finite_object
    window.close()


def test_a_script_setting_the_guide_shows_in_the_editor(application):
    window, editor = editor_of_a_new_window(application)
    window.model.set_light_guide(0.5, 0.39)
    settle(window, application)
    assert editor.light_kind_box.currentData() == GUIDE_LIGHT
    assert shown(editor, "guide_diameter_mm")
    assert editor.value_sliders["guide_diameter_mm"].box.value() == 0.5
    window.model.set_light_guide(6.0)  # a change of its core alone, from a script
    settle(window, application)
    assert editor.value_sliders["guide_diameter_mm"].box.value() == 6.0
    assert "core 6 mm" in editor.fibre_sketch.toolTip()
    window.model.clear_light_guide()  # the beams come back
    settle(window, application)
    assert editor.light_kind_box.currentData() is False and shown(editor, "offset_mm")
    window.close()


def test_the_default_design_goes_to_a_guide_and_back_to_its_three_beams(application):
    """Rob, 261209: the default design has three beams on the axis, one per wavelength. The
    guide shows no list of them; going back to beams brings back those three, as they were."""
    window = MainWindow()
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    application.processEvents()
    editor = window.field_editor
    before = copy.deepcopy(window.model.state.fields)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    assert not editor.field_list.isVisible() and editor.fibre_sketch.isVisible()
    assert window.spot_panel.getPlotItem().titleLabel.text.startswith("Image of the core")
    reasons = window.model.unavailable_analyses()
    tabs = window.tabs_holding(window.mtf_panel)
    assert not tabs.isTabEnabled(tabs.indexOf(window.mtf_panel))
    assert reasons["mtf"]
    assert len(editor.fibre_sketch.wavelengths) == len(before)  # one colour each
    choose_light(window, False)
    settle(window, application)
    assert window.model.state.fields == before
    assert editor.field_list.count() == len(before)
    window.close()


def test_switching_away_and_back_keeps_the_guides_settings(application):
    """Rob, 261209: he set the core, went to beams and back, and had to type it in again."""
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    editor.value_sliders["guide_diameter_mm"].box.setValue(2.0)
    editor.value_sliders["guide_numerical_aperture"].box.setValue(0.3)
    window.model.set_beam_profile("uniform")
    settle(window, application)
    choose_light(window, False)
    settle(window, application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    guide = window.model.state.light_guide
    assert (guide.diameter_mm, guide.numerical_aperture) == (2.0, 0.3)
    assert window.model.state.beam_profile == BeamProfile.UNIFORM
    window.close()


def test_a_refused_light_still_tells_the_window_the_guide_has_gone(application, monkeypatch):
    """Review of #330: the guide was switched off before a phantom was refused, and the window
    was not told, so it went on showing the guide."""
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    told = []
    editor.fields_changed.connect(told.append)

    def refuse(*_arguments, **_keywords):
        raise ValueError("refused for the test")

    monkeypatch.setattr(window.model, "set_tissue_phantom", refuse)
    choose_light(window, PHANTOM_LIGHT)
    settle(window, application)
    assert window.model.state.light_guide is None and window.model.state.tissue_phantom is None
    assert told and editor.light_kind_box.currentData() != GUIDE_LIGHT
    window.close()


def test_plus_and_minus_add_and_remove_the_guides_wavelengths(application, monkeypatch):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    listed = editor.guide_wavelength_list

    def wavelengths() -> list[float]:
        return list(dict.fromkeys(light.wavelength_nm for light in window.model.state.fields))

    first = wavelengths()[0]
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_kwargs: ("920", True))
    editor.add_button.click()
    settle(window, application)
    assert wavelengths() == [first, 920.0] and listed.count() == 2
    assert len(window.model.state.fields) == 6  # three points at each

    listed.item(0).setSelected(True)
    editor.refresh()  # a redraw keeps the choice
    assert editor.remove_button.isEnabled()
    editor.remove_button.click()
    settle(window, application)
    assert wavelengths() == [920.0] and listed.count() == 1

    listed.item(0).setSelected(True)
    assert not editor.remove_button.isEnabled()  # one always remains
    window.close()


def test_the_offset_label_is_not_drawn_over_the_guides_row(application):
    """The offset row's own label was shown again on a guide, on top of "Core ⌀ (mm)"."""
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    offset_label = editor.form.labelForField(editor.paired_rows["offset"])
    assert not offset_label.isVisibleTo(editor)
    window.close()
