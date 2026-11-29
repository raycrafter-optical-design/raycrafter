"""GUI tests: the lens browser and its controls."""

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QListView

from raycrafter.gui.lens_browser import ALL_COATINGS, SUITS_BEAMS
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.range_slider import RangeSlider
from raycrafter.gui.tool_palette import Tool


def test_lens_browser_filters_and_selects(application):
    window = MainWindow()
    browser = window.lens_browser
    controls = browser.filter_controls
    assert controls.coating_combo.currentData() == SUITS_BEAMS  # the default
    assert browser.tree.columnCount() == 3  # no coating column: it is in the part number

    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText(ALL_COATINGS))
    all_coatings_count = len(browser._lens_items())
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText("Uncoated"))
    assert 0 < len(browser._lens_items()) < all_coatings_count
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText(ALL_COATINGS))

    browser.search_box.setText("act508-200")
    assert {item.text(0) for item in browser._lens_items()} >= {"ACT508-200-A", "ACT508-200-B"}
    assert browser.select_part_number("ACT508-200-A")
    assert browser.selected_part_number() == "ACT508-200-A"

    controls.hide_positive_button.setChecked(True)  # pressed: positive lenses are hidden
    assert browser._lens_items() == []
    assert browser.selected_part_number() is None

    # "Expand all" opens every group; then the button closes them all.
    controls.hide_positive_button.setChecked(False)
    browser.search_box.clear()
    assert browser.expand_button.text() == "Expand all"
    browser.expand_button.click()
    assert all(item.isExpanded() for item in browser._group_items())
    assert browser.expand_button.text() == "Collapse all"
    browser.expand_button.click()
    assert not any(item.isExpanded() for item in browser._group_items())
    window.close()


def test_lens_browser_range_sliders_narrow_the_list(application):
    window = MainWindow()
    browser = window.lens_browser
    controls = browser.filter_controls
    shown_before = len(browser._lens_items())
    controls.focal_length_slider.values_changed.emit(0, 500)  # the shorter half, on a log scale
    shortest, longest = browser.lens_filter.focal_length_range_mm
    assert longest < browser.focal_length_range.span[1]
    focal_lengths = [abs(float(item.text(1))) for item in browser._lens_items()]
    assert 0 < len(focal_lengths) < shown_before
    assert max(focal_lengths) <= longest
    assert controls.focal_length_text.text().endswith(" mm")

    # The diameter slider narrows the list further; its span follows the |f| range.
    shown_before = len(browser._lens_items())
    controls.diameter_slider.values_changed.emit(500, 1000)  # the wider lenses
    narrowest, widest = browser.lens_filter.diameter_range_mm
    assert narrowest > browser.diameter_range.span[0]
    assert 0 < len(browser._lens_items()) < shown_before
    window.close()


def test_range_slider_handles_follow_the_mouse_and_cannot_cross(application):
    slider = RangeSlider(0, 100)
    slider.resize(220, 30)
    slider.show()
    received = []
    slider.values_changed.connect(lambda low, high: received.append((low, high)))
    middle_y = slider.height() // 2

    # Press near the right end: the high handle is grabbed and dragged to the left.
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(200, middle_y))
    QTest.mouseMove(slider, QPoint(110, middle_y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(110, middle_y))
    low, high = slider.values()
    assert low == 0 and 40 < high < 60
    assert received[-1] == (low, high)

    # Dragging the low handle past the high one stops it there.
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(10, middle_y))
    QTest.mouseMove(slider, QPoint(210, middle_y))
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(210, middle_y))
    assert slider.values() == (high, high)
    slider.close()


def test_drop_downs_use_a_styled_list_rather_than_the_native_popup(application):
    # The native macOS popup ignores the style sheet, so the highlighted item's text could
    # not be read, and it moves the list so that the items jump about as one is picked.
    window = MainWindow()
    window.tool_palette.tool_actions[Tool.ADD_FIELD].trigger()
    assert type(window.field_editor.light_kind_box.view()) is QListView
    assert type(window.lens_browser.filter_controls.coating_combo.view()) is QListView
