"""GUI tests: the fields' controls on the context bar (shown while nothing is selected)."""

import math

import pytest

from raycrafter.core.state import BeamField, BeamProfile
from raycrafter.gui.field_editor import GUIDE_LIGHT, PHANTOM_LIGHT
from raycrafter.gui.field_settings import ALL_FIELDS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model


@pytest.fixture
def window(application):
    model = act508_model()
    model.state.fields[:] = [BeamField(angle_deg=angle) for angle in (0.0, 2.0, 4.0)]
    window = MainWindow(model)
    window.resize(1440, 800)
    window.show()
    settle(window)
    yield window
    window.close()


def settle(window) -> None:
    window.recompute_and_redraw()
    window.slow_timer.stop()


def angles(window) -> list[float]:
    return [light.angle_deg for light in window.model.state.fields]


def choose(box, data) -> None:
    position = box.findData(data)
    box.setCurrentIndex(position)
    box.activated.emit(position)


def shown_page(window):
    bar = window.context_bar
    return bar.pages.currentWidget()


def test_the_fields_show_while_nothing_is_selected_and_with_add_field(window):
    bar, side_view = window.context_bar, window.side_view
    fields_page = bar.page_of_tool[Tool.MOVE]
    assert shown_page(window) is fields_page

    side_view.set_selected_element(0)  # a catalogue lens has no settings: an empty bar
    assert shown_page(window) is bar.empty_page.parentWidget()
    side_view.set_selected_element(None)
    assert shown_page(window) is fields_page

    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    assert shown_page(window) is fields_page


def test_one_field_is_edited_and_becomes_the_selected_one(window):
    settings = window.context_bar.field_settings
    choose(settings.field_box, 1)
    assert window.model.state.selected_field_index == 1
    settings.sliders["angle_deg"].box.setValue(3.0)
    assert angles(window) == [0.0, 3.0, 4.0]


def test_all_fields_scales_the_angles_keeping_their_spread_through_zero(window):
    settings = window.context_bar.field_settings
    choose(settings.field_box, ALL_FIELDS)
    settle(window)
    box = settings.sliders["angle_deg"].box
    assert box.value() == 4.0  # the outermost field's

    box.setValue(6.0)
    assert angles(window) == pytest.approx([0.0, 3.0, 6.0])
    for value in (0.0, -6.0, 8.0):  # through zero and out the other side
        box.setValue(value)
        settle(window)
    assert angles(window) == pytest.approx([0.0, 4.0, 8.0])


def test_all_fields_shifts_offsets_and_sets_one_width(window):
    settings = window.context_bar.field_settings
    window.model.state.fields[1].offset_mm = 1.0
    choose(settings.field_box, ALL_FIELDS)
    settle(window)
    settings.sliders["offset_mm"].box.setValue(2.0)
    assert [light.offset_mm for light in window.model.state.fields] == [2.0, 3.0, 2.0]
    settings.sliders["diameter_mm"].box.setValue(5.0)
    assert [light.diameter_mm for light in window.model.state.fields] == [5.0, 5.0, 5.0]


def test_the_field_editor_follows_the_bar(window):
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    settings = window.context_bar.field_settings
    choose(settings.field_box, 2)
    settings.sliders["angle_deg"].box.setValue(5.0)
    assert window.field_editor.value_boxes["angle_deg"].value() == 5.0
    assert window.field_editor.field_list.currentRow() == 2


def test_each_kind_of_light_has_its_own_controls(window):
    window.model.remove_fields([1, 2])  # points spread this far would not fit a phantom
    settings = window.context_bar.field_settings
    light_box = window.field_editor.light_kind_box

    def showing() -> set[str]:
        settle(window)
        names = {
            name
            for name, control in [*settings.sliders.items(), *settings.boxes.items()]
            if control.isVisibleTo(settings)
        }
        names |= {"fields"} if settings.field_box.isVisibleTo(settings) else set()
        names |= {"profile"} if settings.profile_box.isVisibleTo(settings) else set()
        return names

    assert showing() == {"fields", "diameter_mm", "angle_deg", "offset_mm"}

    light_box.setCurrentIndex(light_box.findData(True))
    assert showing() == {"fields", "height_y_mm", "numerical_aperture"}
    settings.sliders["numerical_aperture"].box.setValue(0.05)

    light_box.setCurrentIndex(light_box.findData(GUIDE_LIGHT))
    assert showing() == {"profile", "guide_diameter_mm", "guide_numerical_aperture"}
    choose(settings.profile_box, BeamProfile.UNIFORM)
    assert window.model.state.beam_profile == BeamProfile.UNIFORM
    settings.sliders["guide_diameter_mm"].box.setValue(0.4)
    assert window.model.state.light_guide.diameter_mm == 0.4

    light_box.setCurrentIndex(light_box.findData(PHANTOM_LIGHT))
    assert showing() == {"scattering_length_um", "thickness_um", "depth_um"}
    settings.boxes["depth_um"].setValue(137.0)
    assert window.model.state.emitter.depth_um == 137.0
    settings.boxes["scattering_length_um"].setValue(0.0)
    assert math.isinf(window.model.state.tissue_phantom.scattering_length_um)


def test_a_scan_mirror_greys_the_beams_controls(window):
    window.model.state.fields[:] = [BeamField()]
    window.model.set_scan_mirror(True)
    settle(window)
    settings = window.context_bar.field_settings
    assert not any(
        settings.sliders[name].isEnabled() for name in ("diameter_mm", "angle_deg", "offset_mm")
    )


def test_the_fields_controls_fit_beside_the_designs_on_a_laptop(window, application, monkeypatch):
    monkeypatch.setattr(window.design_bar, "ask_name_and_note", lambda *_: ("Straight", ""))
    window.design_bar.add_button.click()
    settle(window)
    application.processEvents()  # the bar fits itself on a posted layout request
    assert not window.design_bar.design_box.isHidden()
    assert window.context_bar.lock_focus_button.isVisible()


def test_changing_the_light_keeps_lock_focus_on_a_narrow_bar(window, application):
    window.resize(1150, 700)
    light_box = window.field_editor.light_kind_box
    for kind in (PHANTOM_LIGHT, False, GUIDE_LIGHT, False):
        light_box.setCurrentIndex(light_box.findData(kind))
        settle(window)
        application.processEvents()  # the bar fits itself on a posted layout request
        assert window.context_bar.lock_focus_button.isVisible(), kind
