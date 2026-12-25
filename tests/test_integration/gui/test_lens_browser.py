"""GUI tests: the lens browser and its controls."""

import dataclasses

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest

from raycrafter import palette
from raycrafter.core import OpticalModel
from raycrafter.gui.lens_browser import (
    ALL_COATINGS,
    AUTO_OPEN_AT_MOST,
    DERIVED_APERTURES_NOTE,
    LENS_ROLE,
    SUITS_BEAMS,
    TYPE_NAMES,
    VENDOR_COLUMN,
    LensBrowser,
)
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.range_slider import RangeSlider
from raycrafter.gui.tool_palette import Tool
from raycrafter.lenscatalog import other, thorlabs, whitebox
from raycrafter.lenscatalog.catalog import CAMERA_LENSES, UNCOATED, LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog
from tests.act508 import act508_model


def test_lens_browser_filters_and_selects(application):
    window = MainWindow()
    browser = window.lens_browser
    controls = browser.filter_controls
    assert controls.coating_combo.currentData() == SUITS_BEAMS  # the default
    assert controls.focal_length_slider.width() == controls.diameter_slider.width() > 80
    assert browser.tree.topLevelItem(0).text(3).replace(",", "").isdigit()
    assert browser.count_label.text().endswith(f"of {len(browser.entries):,}")
    assert not browser.tree.isColumnHidden(VENDOR_COLUMN)
    offered = [controls.vendor_combo.itemText(row) for row in range(controls.vendor_combo.count())]
    assert offered == ["All vendors", "Thorlabs", "Edmund Optics", "Other", "Whitebox"]

    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText(ALL_COATINGS))
    all_coatings_count = len(browser.shown_entries)
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText("Uncoated"))
    assert 0 < len(browser.shown_entries) < all_coatings_count
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText(ALL_COATINGS))

    browser.search_box.setText("act508-200")
    assert {item.text(0) for item in browser._lens_items()} >= {"ACT508-200-A", "ACT508-200-B"}
    assert browser.select_part_number("ACT508-200-A")
    assert browser.selected_lens().part_number == "ACT508-200-A"

    browser.search_box.setText("not-a-real-part")
    assert browser.shown_entries == [] and browser._lens_items() == []
    assert browser.selected_lens() is None

    # "Expand all" opens every group; then the button closes them all.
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
    shown_before = len(browser.shown_entries)
    controls.focal_length_slider.values_changed.emit(0, 500)  # the shorter half, on a log scale
    shortest, longest = browser.lens_filter.focal_length_range_mm
    assert longest < browser.focal_length_range.span[1]
    focal_lengths = [abs(entry.focal_length) for entry in browser.shown_entries]
    assert 0 < len(focal_lengths) < shown_before
    assert max(focal_lengths) <= longest
    assert controls.focal_length_text.text().endswith(" mm")

    # The diameter slider narrows the list further; its span follows the |f| range.
    shown_before = len(browser.shown_entries)
    controls.diameter_slider.values_changed.emit(500, 1000)  # the wider lenses
    narrowest, widest = browser.lens_filter.diameter_range_mm
    assert narrowest > browser.diameter_range.span[0]
    assert 0 < len(browser.shown_entries) < shown_before
    window.close()


def two_vendor_catalogue() -> LensCatalog:
    """Thorlabs, and "Acme": copies of its uncoated lenses under the same part numbers, with
    a coating of Acme's own on some."""
    lenses = list(thorlabs.load_lenses().values())
    acme = [
        dataclasses.replace(
            entry,
            vendor="Acme",
            description=f"Acme glass {entry.part_number}",
            coating="Acme AR" if entry.part_number.startswith("LB") else UNCOATED,
        )
        for entry in lenses
        if entry.coating == UNCOATED
    ]
    return LensCatalog(lenses + acme)


def choose(combo, text: str) -> None:
    combo.setCurrentIndex(combo.findText(text))


def test_choosing_a_vendor_lists_its_lenses_and_coatings(application):
    browser = LensBrowser(two_vendor_catalogue())
    controls = browser.filter_controls
    coatings = controls.coating_combo
    choose(coatings, ALL_COATINGS)
    assert not browser.tree.isColumnHidden(VENDOR_COLUMN)

    choose(controls.vendor_combo, "Acme")

    assert {entry.vendor for entry in browser.shown_entries} == {"Acme"}
    assert browser.tree.isColumnHidden(VENDOR_COLUMN)
    offered = {coatings.itemData(row) for row in range(coatings.count())}
    assert offered == {SUITS_BEAMS, None, UNCOATED, "Acme AR"}

    choose(coatings, "Acme AR")
    choose(controls.vendor_combo, "Thorlabs")  # which has no such coating
    assert coatings.currentData() == SUITS_BEAMS
    assert coatings.findData("Acme AR") == -1
    browser.close()


def test_the_search_finds_vendor_and_description(application):
    browser = LensBrowser(two_vendor_catalogue())
    choose(browser.filter_controls.coating_combo, ALL_COATINGS)  # "Acme AR" has no range

    browser.search_box.setText("acme glass LB1")

    assert browser.shown_entries
    assert all(entry.vendor == "Acme" for entry in browser.shown_entries)
    assert all(entry.part_number.startswith("LB1") for entry in browser.shown_entries)
    browser.close()


def test_a_group_builds_its_rows_only_when_it_is_opened(application):
    browser = LensBrowser(two_vendor_catalogue())
    assert browser._lens_items() == []  # too many lenses: every group starts closed
    category = browser.tree.topLevelItem(0)
    category.setExpanded(True)
    group = category.child(0)
    assert group.childCount() == 0

    group.setExpanded(True)

    assert group.childCount() > 0
    first = group.child(0)
    assert first.toolTip(0).startswith(first.data(0, LENS_ROLE).vendor)
    browser.close()


def test_a_wide_search_opens_only_the_categories(application):
    browser = LensBrowser(two_vendor_catalogue())

    browser.search_box.setText("L")  # most of the catalogue

    assert len(browser.shown_entries) > AUTO_OPEN_AT_MOST
    assert browser._lens_items() == []
    assert browser.tree.topLevelItem(0).isExpanded()
    browser.close()


def test_the_lens_chosen_from_the_second_vendor_is_the_one_placed(application):
    window = MainWindow(model=OpticalModel(two_vendor_catalogue()))
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    browser = window.lens_browser
    choose(browser.filter_controls.coating_combo, ALL_COATINGS)
    browser.search_box.setText("LB1471")

    assert browser.select_part_number("LB1471", "Acme")

    assert window.side_view.placement.elements[0].vendor == "Acme"
    window.close()


def test_with_one_vendor_there_is_nothing_to_choose(application):
    browser = LensBrowser(thorlabs.load_lenses())

    assert browser.tree.isColumnHidden(VENDOR_COLUMN)
    assert not browser.filter_controls.vendor_combo.isEnabled()
    browser.close()


def test_clearing_a_search_brings_every_lens_back(application):
    # The sliders' free ends once kept the span of the lenses the search had left.
    browser = LensBrowser(thorlabs.load_lenses())
    choose(browser.filter_controls.coating_combo, ALL_COATINGS)
    assert len(browser.shown_entries) == len(browser.entries)

    browser.search_box.setText("LA1509")
    browser.search_box.clear()

    assert len(browser.shown_entries) == len(browser.entries)
    browser.close()


def test_designs_sit_straight_under_their_category(application):
    window = MainWindow()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    browser = window.lens_browser
    choose(browser.filter_controls.vendor_combo, "Other")  # few lenses: every group opens
    assert browser.select_part_number("Note60-Fig1")
    row = browser.tree.selectedItems()[0]
    assert row.parent().text(0).startswith(CAMERA_LENSES)
    assert (row.text(0), row.text(3)) == ("Nikkor 50mm f/1.8S", "SLR lens")
    assert "Note60-Fig1" in row.toolTip(0)
    assert window.side_view.placement.elements[0].part_number == "Note60-Fig1"
    window.close()


def test_a_patent_objective_s_tooltip_says_what_its_patent_states(application):
    browser = LensBrowser(LensCatalog(other.load_lenses().values()))
    assert browser.select_part_number("OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4")

    tooltip = browser.tree.selectedItems()[0].toolTip(0)

    assert "NA 0.94, working distance 2.05 mm" in tooltip
    assert "Its front needs water (n_d 1.333, V_d 55.79)" in tooltip
    assert "after it if" in tooltip and "Immersion tool" in tooltip
    assert DERIVED_APERTURES_NOTE in tooltip and "Source/licence: US 6,501,603 B2" in tooltip
    browser.close()


def test_a_closed_design_category_gets_its_rows_when_opened(application):
    catalog = LensCatalog([*thorlabs.load_lenses().values(), *other.load_lenses().values()])
    browser = LensBrowser(catalog)
    category = browser.group_rows[CAMERA_LENSES]
    assert category.childCount() == 0

    category.setExpanded(True)

    n_camera_lenses = sum(entry.category == CAMERA_LENSES for entry in catalog.values())
    assert category.childCount() == n_camera_lenses > 0
    browser.refresh()  # the rebuilt tree keeps it open, with its rows
    assert browser.group_rows[CAMERA_LENSES].childCount() == n_camera_lenses
    browser.close()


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


def test_the_type_column_renames_families_that_the_catalogue_has(application):
    """#454: a family renamed by a catalogue update would silently show its long name."""
    catalog = load_catalog()
    families = {entry.family for entry in catalog.values()}
    assert set(TYPE_NAMES) <= families


def test_no_type_is_shown_with_brackets():
    """#454: series numbers and other asides are left out of the "Type" column."""
    shown = {TYPE_NAMES.get(entry.family, entry.family) for entry in load_catalog().values()}
    assert not [name for name in shown if "(" in name]


def box_rows(browser: LensBrowser) -> dict:
    browser.search_box.setText("whitebox")
    return {row.data(0, LENS_ROLE).part_number: row for row in browser._lens_items()}


def test_every_black_box_is_listed_and_those_the_beams_cannot_use_are_faded(application):
    browser = LensBrowser(load_catalog())
    browser.set_design_wavelengths([920.0])
    rows = box_rows(browser)
    assert set(rows) == set(whitebox.load_lenses())
    scan, f_theta = rows["Thorlabs SL50-2P2"], rows["Thorlabs FTH100-1064"]
    assert scan.flags() & Qt.ItemFlag.ItemIsSelectable
    assert not f_theta.flags() & (Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEnabled)
    assert f_theta.foreground(0).color().name() == palette.TEXT_DISABLED
    assert f_theta.text(3) == "needs 1062, 1064, 1066 nm"
    assert not browser.select_part_number("Thorlabs FTH100-1064")
    assert browser.selected_lens() is None

    # "All coatings" lists every other lens too, but a box still cannot be used
    choose(browser.filter_controls.coating_combo, ALL_COATINGS)
    faded = box_rows(browser)["Thorlabs FTH100-1064"]
    assert not faded.flags() & Qt.ItemFlag.ItemIsSelectable

    browser.set_design_wavelengths([1064.0])
    assert browser.select_part_number("Thorlabs FTH100-1064")
    browser.set_design_wavelengths([1063.0])  # between two wavelengths of its file
    assert browser.selected_lens() is None


def test_the_open_list_follows_a_changed_wavelength_and_drops_the_ghost(application):
    window = MainWindow(act508_model())
    window.show()
    window.model.set_field_value(0, "wavelength_nm", 1064.0)
    window.tools.choose_tool(Tool.ADD_CATALOGUE_LENS)
    browser = window.lens_browser
    browser.search_box.setText("FTH100")
    assert browser.select_part_number("Thorlabs FTH100-1064")
    window.model.set_field_value(0, "wavelength_nm", 555.0)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert browser.selected_lens() is None
    assert not browser._lens_items()[0].flags() & Qt.ItemFlag.ItemIsSelectable
    window.close()


def test_a_discontinued_lens_says_so_and_can_be_chosen(application):
    browser = LensBrowser(load_catalog())
    chosen = []
    browser.lens_selected.connect(chosen.append)

    browser.search_box.setText("AC508-300-C")
    assert browser.select_part_number("AC508-300-C")

    [row] = browser._lens_items()
    assert row.text(3) == "Discontinued · Achromatic doublets"
    assert "Discontinued: Thorlabs no longer sells it." in row.toolTip(0)
    assert chosen[-1].part_number == "AC508-300-C"

    browser.search_box.setText("AC508-150-C")
    [row] = browser._lens_items()
    assert "Discontinued" not in row.text(3) + row.toolTip(0)

    browser.search_box.setText("AC508-200")
    rows = {row.text(0): row.text(3) for row in browser._lens_items()}
    assert set(rows) == {"AC508-200-A", "AC508-200-B", "AC508-200-C"}
    assert all(text.startswith("Discontinued") for text in rows.values())
