"""The light guide in the window (#330): an entry of the field editor's "Light" drop-down, with
its core diameter and NA, and the profile and fill factor of a beam."""

from raycrafter.core.state import BeamProfile, LightGuide
from raycrafter.gui.field_editor import GUIDE_LIGHT, PHANTOM_LIGHT
from tests.test_integration.gui.test_fields import editor_of_a_new_window
from tests.test_integration.gui.test_tissue_phantom import choose_light, settle


def shown(editor, name: str) -> bool:
    return editor.value_sliders[name].isVisibleTo(editor)


def test_choosing_a_light_guide_shows_its_values_and_its_profile(application):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    state = window.model.state
    assert state.light_guide == LightGuide() and len(state.fields) == 3
    assert state.beam_profile == BeamProfile.GAUSSIAN
    assert shown(editor, "guide_diameter_mm") and shown(editor, "guide_numerical_aperture")
    assert shown(editor, "wavelength_nm")
    assert not shown(editor, "height_y_mm") and not shown(editor, "numerical_aperture")
    assert not shown(editor, "diameter_mm")
    assert editor.profile_box.isVisibleTo(editor) and editor.fill_group.isVisibleTo(editor)
    assert not editor.add_button.isEnabled() and not editor.remove_button.isEnabled()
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
    assert window.model.state.light_guide == LightGuide()
    window.undo()  # choosing the guide was one step
    settle(window, application)
    assert window.model.state.light_guide is None and not window.model.state.has_finite_object
    assert editor.light_kind_box.currentData() is False
    window.close()


def test_other_light_takes_the_guide_away(application):
    window, editor = editor_of_a_new_window(application)
    choose_light(window, GUIDE_LIGHT)
    settle(window, application)
    choose_light(window, True)  # object points: the guide's points stay, as the user's own
    settle(window, application)
    assert window.model.state.light_guide is None and len(window.model.state.fields) == 3
    assert shown(editor, "height_y_mm") and editor.add_button.isEnabled()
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
    window.model.clear_light_guide()
    settle(window, application)
    assert editor.light_kind_box.currentData() is True and shown(editor, "height_y_mm")
    window.close()
