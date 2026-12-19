"""GUI tests: each source's values are the same on the context bar and in the light editor."""

import pytest
from PyQt6.QtGui import QColor

from raycrafter.gui.field_editor import GUIDE_LIGHT, PHANTOM_LIGHT, colour_swatch
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.style import style_sheet
from tests.act508 import act508_model

# For each kind of light: a value shown in both places, and two settings of it
SHARED_VALUES = [
    (False, "diameter_mm", 7.0, 4.0),
    (False, "angle_deg", 2.0, -3.0),
    (False, "offset_mm", 1.5, -2.0),
    (True, "height_y_mm", 3.0, -1.0),
    (True, "numerical_aperture", 0.1, 0.05),
    (GUIDE_LIGHT, "guide_diameter_mm", 0.4, 0.1),
    (GUIDE_LIGHT, "guide_numerical_aperture", 0.12, 0.3),
    (PHANTOM_LIGHT, "scattering_length_um", 120.0, 60.0),
    (PHANTOM_LIGHT, "thickness_um", 5.0, 9.0),
    (PHANTOM_LIGHT, "depth_um", 20.0, 40.0),
]


def both_boxes(window, kind, attribute):
    """The value's box on the context bar, and its box in the light editor."""
    editor = window.field_editor
    settings = window.context_bar.field_settings
    if kind == PHANTOM_LIGHT:
        phantom = editor.phantom_editor
        return settings.boxes[attribute], {**phantom.phantom_boxes, **phantom.emitter_boxes}[
            attribute
        ]
    return settings.sliders[attribute].box, editor.value_boxes[attribute]


@pytest.mark.parametrize("kind, attribute, first, second", SHARED_VALUES)
def test_a_value_is_the_same_on_the_bar_and_in_the_editor(
    application, kind, attribute, first, second
):
    window = MainWindow(act508_model())
    window.show()
    window.source_button.button.click()
    light = window.field_editor.light_kind_box
    light.setCurrentIndex(light.findData(kind))
    application.processEvents()
    bar_box, editor_box = both_boxes(window, kind, attribute)

    bar_box.setValue(first)
    application.processEvents()
    assert editor_box.value() == pytest.approx(first)

    editor_box.setValue(second)
    application.processEvents()
    assert bar_box.value() == pytest.approx(second)

    window.source_button.button.click()  # close the editor, then open it again
    window.source_button.button.click()
    application.processEvents()
    assert editor_box.value() == pytest.approx(second)
    window.close()


def test_the_bar_and_the_editor_follow_the_same_field(application):
    window = MainWindow(act508_model())
    window.show()
    window.source_button.button.click()
    editor, settings = window.field_editor, window.context_bar.field_settings
    editor.add_button.click()
    editor.value_boxes["diameter_mm"].setValue(3.0)  # the new, second field
    application.processEvents()

    editor.field_list.setCurrentRow(0)
    application.processEvents()
    assert settings.field_box.currentData() == 0
    assert settings.sliders["diameter_mm"].box.value() == pytest.approx(10.0)

    position = settings.field_box.findData(1)
    settings.field_box.setCurrentIndex(position)
    settings.field_box.activated.emit(position)
    application.processEvents()
    assert editor.field_list.currentRow() == 1
    assert editor.value_boxes["diameter_mm"].value() == pytest.approx(3.0)
    window.close()


@pytest.fixture
def styled(application):
    """The application with RayCrafter's style sheet, taken off again afterwards."""
    before = application.styleSheet()
    application.setStyleSheet(style_sheet())
    yield application
    application.setStyleSheet(before)


@pytest.mark.parametrize("kind", [False, True, GUIDE_LIGHT])
def test_the_colour_is_in_the_middle_of_its_button(styled, kind):
    window = MainWindow(act508_model())
    window.show()
    window.source_button.button.click()
    editor = window.field_editor
    editor.light_kind_box.setCurrentIndex(editor.light_kind_box.findData(kind))
    if kind != GUIDE_LIGHT:
        editor.ray_settings_button.setChecked(True)
    styled.processEvents()
    # Set and grabbed with nothing between: a settled change would put the field's colour back.
    editor.wheel_button.setEnabled(True)  # it is greyed for a light guide
    editor.wheel_button.setIcon(colour_swatch("#ff0000"))

    image = editor.wheel_button.grab().toImage()
    red = [
        (x, y)
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y) == QColor("#ff0000")
    ]
    assert red
    columns, rows = zip(*red)
    assert min(columns) + max(columns) == pytest.approx(image.width() - 1, abs=1)
    assert min(rows) + max(rows) == pytest.approx(image.height() - 1, abs=1)
    window.close()
