"""GUI tests: the Scanner tool, its context bar page and the fast-axis choice (#451 stage 5)."""

import pytest
from PyQt6.QtWidgets import QLabel

from raycrafter.core import scanners
from raycrafter.core.scanners import DEFAULT_SCAN
from raycrafter.core.state import PlacedMirror, ScanPattern
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.scanner_actions import ScannerActions
from raycrafter.gui.scanner_fill import PICTURE_MARGIN_PX, PICTURE_SIZE_PX, FillPicture
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, scene_point_on_axis


def window_with_the_scanner_tool(application, part_number: str = "GVS002") -> MainWindow:
    """A window on the one-lens bench with the Scanner tool chosen and the part picked."""
    window = MainWindow(act508_model())
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    pick_part(window, part_number)
    return window


def pick_part(window: MainWindow, part_number: str, mirror_index: int | None = None) -> None:
    """Choose a row of the scanner drawer, as a click would."""
    window.scanner_browser.maker_filter.setCurrentIndex(0)
    window.scanner_browser.maker_filter.activated.emit(0)
    assert window.scanner_browser.select(part_number, mirror_index)


def click_at(window: MainWindow, z_mm: float) -> None:
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()


def mirrors_of(window: MainWindow) -> list[PlacedMirror]:
    return [e for e in window.model.state.elements if isinstance(e, PlacedMirror)]


def test_the_tool_has_a_key_and_shows_its_page(application):
    window = window_with_the_scanner_tool(application)
    action = window.tool_palette.tool_actions[Tool.ADD_SCANNER]
    assert action.shortcut().toString() == "S"
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.scanner_page.parentWidget()
    assert window.side_view.placement is not None
    window.close()


def test_a_click_places_a_pair_as_one_tagged_assembly(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    state = window.model.state
    fast, slow = mirrors_of(window)
    assert (fast.name, slow.name) == ("GVS002 fast", "GVS002 slow")
    assert fast.scan.part.part_number == slow.scan.part.part_number == "GVS002"
    assert (fast.scan.part.mirror_index, slow.scan.part.mirror_index) == (0, 1)
    assert fast.assembly_id is not None and fast.assembly_id == slow.assembly_id
    assert state.assembly_names[fast.assembly_id] == "GVS002"
    assert window.tool_palette.current_tool() == Tool.MOVE
    # Selected afterwards: the scanner's page, with the part read-only.
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.scanner_page.parentWidget()
    assert bar.scanner_settings.part_label.text() == "GVS002 fast"  # the selected mirror
    window.close()


def test_a_single_galvo_places_one_mirror_named_by_its_part(application):
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    click_at(window, 200.0)
    (mirror,) = mirrors_of(window)
    assert mirror.name == "QS7X-AG" and mirror.assembly_id is None
    window.close()


def test_a_scanner_goes_in_between_two_lenses(application):
    model = act508_model()
    model.insert_element(model.make_lens("AC254-100-A", front_z=400.0))
    window = MainWindow(model)
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    pick_part(window, "GVS002")
    click_at(window, 280.0)
    elements = window.model.state.elements
    kinds = [type(element).__name__ for element in elements]
    assert kinds == ["PlacedLens", "PlacedMirror", "PlacedMirror", "PlacedLens"]
    assert elements[1].z > elements[0].z and elements[2].z < elements[3].z
    window.close()


def test_the_tool_opens_the_drawer_and_choosing_a_row_makes_the_ghost(application):
    from raycrafter.gui.current_first_combo import CurrentFirstComboBox

    window = window_with_the_scanner_tool(application)
    browser = window.scanner_browser
    assert window.scanner_drawer.isVisible()
    assert browser.chosen() == ("GVS002", None)
    assert len(window.side_view.placement.elements) == 2
    pick_part(window, "QS10X-AG")
    assert browser.chosen() == ("QS10X-AG", None)
    assert len(window.side_view.placement.elements) == 1  # a new, one-mirror ghost
    pick_part(window, "GVS012/M")
    assert len(window.side_view.placement.elements) == 2
    assert window.context_bar.scanner_settings.part_label.text() == "GVS012/M"
    for widget in (browser, window.context_bar.scanner_settings):
        for box in widget.findChildren(CurrentFirstComboBox):
            assert type(box) is CurrentFirstComboBox
    window.close()


def test_the_maker_filter_narrows_the_list(application):
    window = window_with_the_scanner_tool(application)
    browser = window.scanner_browser

    def listed() -> list[str]:
        return [row.text(0) for row in browser.rows()]

    assert {"Thorlabs", "ScannerMAX", "Novanta"} <= set(listed())
    assert [browser.maker_filter.itemText(row) for row in range(browser.maker_filter.count())] == [
        "All makers",
        "Novanta",
        "ScannerMAX",
        "Thorlabs",
    ]
    browser.maker_filter.setCurrentIndex(browser.maker_filter.findData("ScannerMAX"))
    browser.maker_filter.activated.emit(browser.maker_filter.currentIndex())
    texts = listed()
    assert "ScannerMAX" in texts and "Thorlabs" not in texts and "GVS002 (pair)" not in texts
    # The choice (GVS002) is hidden: the first listed part is chosen and made the ghost.
    assert browser.chosen()[0] != "GVS002"
    assert window.scanner_browser.note_label.text().startswith(browser.chosen()[0])
    # Pairs are offered whole and as each mirror alone.
    assert "mirror 1 alone" in " ".join(texts) and "mirror 2 alone" in " ".join(texts)
    window.close()


def test_one_mirror_of_a_pair_alone_is_a_single_scanner_turned_to_scan_in_y(application):
    window = window_with_the_scanner_tool(application)
    pick_part(window, "Saturn 5B-5mm", 1)
    assert len(window.side_view.placement.elements) == 1
    click_at(window, 200.0)
    (mirror,) = mirrors_of(window)
    assert mirror.name == "Saturn 5B-5mm mirror 2"
    assert mirror.assembly_id is None
    assert mirror.turn_deg == 90.0
    assert mirror.scan.part.mirror_index == 1
    window.close()


def test_the_drawing_shows_the_catalogues_outlines_to_scale(application):
    from raycrafter.gui.scanner_picture import outline_bounds_mm
    from raycrafter.lenscatalog import scanners as catalogue

    window = window_with_the_scanner_tool(application)
    browser = window.scanner_browser
    window.resize(1150, 700)
    for part_number, mirror_index, expected_plates in (
        ("GVS002", None, 2),  # a polygon pair
        ("QS7X-AG", None, 1),  # a single
        ("CRS 8 kHz", None, 1),  # a resonant ellipse
        ("Saturn 5B-5mm", 0, 1),  # one mirror of a pair
    ):
        pick_part(window, part_number, mirror_index)
        application.processEvents()
        layout = browser.picture.current_layout()
        assert layout is not None and len(layout.plates) == expected_plates
        entry = catalogue.find_scanner(part_number)
        for plate in layout.plates:
            u0, u1, v0, v1 = outline_bounds_mm(entry.mirrors[plate.number])
            assert plate.face.width() / layout.scale == pytest_approx(u1 - u0)
            assert plate.face.height() / layout.scale == pytest_approx(v1 - v0)
            # The picture holds it all, and painting it works.
            assert browser.picture.rect().contains(plate.face.toRect())
        browser.picture.grab()
    window.close()


def pytest_approx(value: float):
    import pytest

    return pytest.approx(value, rel=1e-6)


def test_the_specs_name_the_catalogue_figures(application):
    from raycrafter.gui.scanner_browser import spec_rows
    from raycrafter.lenscatalog import scanners as catalogue

    pair = dict(spec_rows(catalogue.find_scanner("GVS002"), None))
    assert (
        "close-coupled pair" in pair["Kind"]
        and pair["Widest beam"] == "5.7 mm at \u00b15\u00b0<br>3.3 mm at \u00b125\u00b0"
    )
    assert "Shaft spacing" in pair
    alone = dict(spec_rows(catalogue.find_scanner("GVS002"), 1))
    assert "Shaft spacing" not in alone and "one mirror of a GVS002 pair" in alone["Kind"]
    resonant = dict(spec_rows(catalogue.find_scanner("CRS 8 kHz"), None))
    assert resonant["Clear aperture"] == "5 \u00d7 7.2 mm"
    assert "kHz" in resonant["Frequency"]


def test_rotation_turns_the_first_mirror_and_the_second_follows(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    first, second = mirrors_of(window)
    second_turn_before = second.turn_deg
    settings = window.context_bar.scanner_settings
    settings.rotation_box.setCurrentIndex(settings.rotation_box.findData(90.0))
    settings.rotation_box.activated.emit(settings.rotation_box.currentIndex())
    window.recompute_and_redraw()
    first, second = mirrors_of(window)
    assert first.turn_deg == 90.0
    assert second.turn_deg == (second_turn_before + 90.0) % 360.0
    assert settings.rotation_box.currentData() == 90.0
    window.undo()
    window.recompute_and_redraw()
    first, second = mirrors_of(window)
    assert first.turn_deg == 0.0 and second.turn_deg == second_turn_before
    window.close()


def test_rotating_while_the_second_mirror_is_selected_turns_the_unit(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    window.side_view.set_selected_element(2)
    application.processEvents()
    settings = window.context_bar.scanner_settings
    settings.rotation_box.setCurrentIndex(settings.rotation_box.findData(180.0))
    settings.rotation_box.activated.emit(settings.rotation_box.currentIndex())
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].turn_deg == 180.0
    window.close()


def test_the_bar_caps_the_angle_at_the_parts_limit(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    settings = window.context_bar.scanner_settings
    popup = settings.quick_scan
    scan_before = mirrors_of(window)[0].scan
    assert not hasattr(settings, "pivot_depth")  # the pivot depth is the part's: not shown
    popup.angle_box.setValue(30.0)  # above the GVS002's 25 degrees
    application.processEvents()
    assert mirrors_of(window)[0].scan == scan_before
    assert "scans at most 25 degrees" in window.statusBar().currentMessage()
    assert popup.angle_box.value() == scan_before.max_angle_deg  # shown as it still is
    popup.count_box.setValue(5)
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].scan.angle_count == 5
    window.close()


def test_the_pattern_box_appears_with_two_scanners_and_moves_nothing(application):
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    window.resize(1150, 700)
    window.show()
    click_at(window, 200.0)
    settings = window.context_bar.scanner_settings
    application.processEvents()
    assert not settings.pattern.isVisible()  # one scanner
    others = (settings.part_label, settings.rotation_box, settings.quick_scan.angle_box)
    geometries = [widget.geometry() for widget in others]
    # A second scanner, placed behind the first.
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    pick_part(window, "QS10X-AG")
    click_at(window, 400.0)
    window.side_view.set_selected_element(1)
    window.recompute_and_redraw()
    application.processEvents()
    assert settings.pattern.isVisible()
    assert [widget.geometry() for widget in others] == geometries
    box = settings.pattern.pattern_box
    box.setCurrentIndex(box.findData(ScanPattern.GRID))
    box.activated.emit(box.currentIndex())
    window.recompute_and_redraw()
    assert window.model.state.scan_pattern == ScanPattern.GRID
    window.undo()  # one undo step
    assert window.model.state.scan_pattern == ScanPattern.LINES_AND_CORNERS
    window.close()


def test_a_plain_mirror_keeps_the_mirror_page(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    window.side_view.on_scene_clicked(FakeClick(scene_point_on_axis(window.side_view, 200.0)))
    window.recompute_and_redraw()
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.mirror_page.parentWidget()
    assert window.tool_palette.current_tool() == Tool.MOVE
    window.close()


def test_a_single_scanner_starts_turned_to_scan_in_the_side_view(application):
    """Rob (261220): a single scanner scans in y unless turned; a pair is not turned; a part
    chosen afresh starts at its own default."""
    window = window_with_the_scanner_tool(application, "CRS 8 kHz")
    rotation_box = window.context_bar.scanner_settings.rotation_box
    assert rotation_box.currentData() == 90.0
    pick_part(window, "GVS002")
    assert rotation_box.currentData() == 0.0
    pick_part(window, "CRS 8 kHz")
    click_at(window, 200.0)
    (mirror,) = mirrors_of(window)
    assert mirror.turn_deg == 90.0
    window.close()


def test_splitting_a_placed_pair_makes_two_independent_scanners(application):
    from raycrafter.gui.element_menu import build_element_menu

    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    first_turn, second_turn = (mirror.turn_deg for mirror in mirrors_of(window))
    menu = build_element_menu(window, 1)
    entries = [action.text() for action in menu.actions()]
    assert "Split into two scanners" in entries and "Split assembly" not in entries
    window.split_assembly(1)
    window.recompute_and_redraw()
    first, second = mirrors_of(window)
    assert first.assembly_id is None and second.assembly_id is None
    assert (first.name, second.name) == ("GVS002 fast", "GVS002 slow")  # names stay
    # The second's turn is its own now: rotating it leaves the first alone.
    window.side_view.set_selected_element(2)
    application.processEvents()
    settings = window.context_bar.scanner_settings
    settings.rotation_box.setCurrentIndex(settings.rotation_box.findData(180.0))
    settings.rotation_box.activated.emit(settings.rotation_box.currentIndex())
    window.recompute_and_redraw()
    first_after, second_after = mirrors_of(window)
    assert second_after.turn_deg == 180.0 and first_after.turn_deg == first_turn
    window.undo()
    window.recompute_and_redraw()
    assert mirrors_of(window)[1].turn_deg == second_turn
    window.close()


@pytest.mark.parametrize("mirror_index", [0, 1])
def test_a_lone_mirror_of_a_pair_in_an_assembly_can_be_turned(application, mirror_index):
    """A pair's mirror used alone in a scan engine's assembly was taken for half of a pair."""
    from raycrafter.gui.element_menu import build_element_menu

    window = window_with_the_scanner_tool(application)
    pick_part(window, "Saturn 5B-5mm", mirror_index)
    click_at(window, 200.0)
    for element in window.model.state.elements:  # the lens and the mirror
        element.assembly_id = 1
    window.side_view.set_selected_element(1)
    application.processEvents()
    settings = window.context_bar.scanner_settings
    assert settings.rotation_group.isVisible()
    settings.rotation_box.setCurrentIndex(settings.rotation_box.findData(270.0))
    settings.rotation_box.activated.emit(settings.rotation_box.currentIndex())
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].turn_deg == 270.0
    entries = [action.text() for action in build_element_menu(window, 1).actions()]
    assert "Split assembly" in entries and "Split into two scanners" not in entries
    window.close()


def test_the_bar_changes_the_scan_range_and_count_and_refuses_above_the_cap(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    quick = window.context_bar.scanner_settings.quick_scan
    assert quick.angle_box.isEnabled() and quick.count_box.isEnabled()
    quick.angle_box.setValue(12.0)
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].scan.max_angle_deg == 12.0
    quick.count_box.setValue(7)
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].scan.angle_count == 7
    before = mirrors_of(window)[0].scan
    quick.angle_box.setValue(30.0)  # above the GVS002's 25 degrees
    application.processEvents()
    assert mirrors_of(window)[0].scan == before
    assert "scans at most 25 degrees" in window.statusBar().currentMessage()
    assert quick.angle_box.value() == before.max_angle_deg
    window.undo()
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].scan.angle_count == 3  # one undo step per choice
    window.close()


def test_the_plain_mirror_page_has_the_boxes_for_a_scanning_mirror_and_moves_nothing(
    application,
):
    window = MainWindow(act508_model())
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    click_at(window, 200.0)
    window.side_view.set_selected_element(1)
    application.processEvents()
    settings = window.context_bar.mirror_settings
    assert not settings.quick_scan.count_box.isEnabled()  # it does not scan
    others = [
        settings.incidence_box,
        settings.direction_box,
        settings.quick_scan.scans_box,
        settings.shape_box,
    ]
    geometries = [widget.geometry() for widget in others]
    window.model.set_mirror(1, scan=DEFAULT_SCAN)
    window.request_update()
    window.recompute_and_redraw()
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(1)
    application.processEvents()
    assert settings.quick_scan.count_box.isEnabled()
    assert [widget.geometry() for widget in others] == geometries
    settings.quick_scan.count_box.setValue(9)
    window.recompute_and_redraw()
    assert window.model.state.elements[1].scan.angle_count == 9
    window.close()


# ------------------------------------------------------------------ beams first (Rob, 261220)


def window_with_light(application, light: str, empty: bool) -> MainWindow:
    """A window whose light is object points or a light guide, on an empty bench or not."""
    model = act508_model()
    if empty:
        model.delete_element(0)
    if light == "points":
        model.set_finite_object(True)
    else:
        model.set_light_guide()
    window = MainWindow(model)
    window.resize(1150, 700)
    window.show()
    application.processEvents()
    return window


@pytest.mark.parametrize("light", ["points", "guide"])
def test_an_empty_bench_switches_to_beams_without_asking(application, monkeypatch, light):
    window = window_with_light(application, light, empty=True)
    asked = []
    monkeypatch.setattr(ScannerActions, "ask_to_switch", lambda self: asked.append(1) or False)
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    state = window.model.state
    assert asked == []
    assert not state.has_finite_object and state.light_guide is None
    assert window.tool_palette.current_tool() == Tool.ADD_SCANNER
    window.close()


@pytest.mark.parametrize("agree", [True, False])
def test_a_bench_with_elements_asks_before_switching_to_beams(application, monkeypatch, agree):
    window = window_with_light(application, "points", empty=False)
    asked = []
    monkeypatch.setattr(ScannerActions, "ask_to_switch", lambda self: asked.append(1) or agree)
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    state = window.model.state
    assert asked == [1]
    assert state.has_finite_object is not agree
    expected = Tool.ADD_SCANNER if agree else Tool.MOVE
    assert window.tool_palette.current_tool() == expected
    if agree:
        click_at(window, 200.0)
        assert len(mirrors_of(window)) == 2
    window.close()


# ------------------------------------------------------------------ the page's layout (Rob, 261220)


def test_the_page_names_the_part_in_bold_and_has_no_scanner_title(application):
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    settings = window.context_bar.scanner_settings
    assert settings.part_label.font().bold()
    assert settings.part_label.text() == "QS7X-AG"  # while placing, the part's name
    assert "Scanner" not in [label.text() for label in settings.findChildren(QLabel)]
    click_at(window, 200.0)
    assert settings.part_label.text() == "QS7X-AG"
    labels = [label.text() for label in settings.findChildren(QLabel)]
    assert "Scan ±" in labels and "Angles" in labels
    window.close()


@pytest.mark.parametrize("part_number", ["GVS002", "QS7X-AG"])
def test_the_page_has_no_pivot_depth_or_fast_axis_for_a_catalogue_part(application, part_number):
    window = window_with_the_scanner_tool(application, part_number)
    click_at(window, 200.0)
    settings = window.context_bar.scanner_settings
    assert not hasattr(settings, "pivot_depth") and not hasattr(settings, "scan_settings")
    texts = [
        widget.text()
        for widget in settings.findChildren(QLabel)
        if widget is not settings.part_label
    ]
    assert not any("ivot" in text or "ast axis" in text for text in texts)
    window.close()


def test_orientation_is_not_shown_for_a_pair_and_leaves_no_gap(application):
    window = window_with_the_scanner_tool(application, "GVS002")
    settings = window.context_bar.scanner_settings
    application.processEvents()
    assert not settings.rotation_group.isVisible()  # a pair being placed
    click_at(window, 200.0)
    application.processEvents()
    assert not settings.rotation_group.isVisible()  # the whole pair selected

    # The scan's boxes follow the pair's name directly: a pair is never turned, so no room is
    # kept for "Orientation".
    def gap_after_the_name_px():
        return settings.quick_scan.geometry().left() - settings.part_label.geometry().right() - 1

    assert gap_after_the_name_px() == settings.layout().spacing()
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    pick_part(window, "QS7X-AG")
    click_at(window, 400.0)
    window.side_view.set_selected_element(3)
    window.recompute_and_redraw()
    application.processEvents()
    assert settings.rotation_group.isVisible()  # a single scanner
    assert gap_after_the_name_px() > settings.rotation_group.width()
    window.close()


def test_the_scanner_page_names_the_direction_the_light_goes(application):
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    settings = window.context_bar.scanner_settings
    box = settings.rotation_box
    assert [box.itemText(row) for row in range(box.count())] == ["+y", "-y", "+x", "-x"]
    assert [box.itemData(row) for row in range(box.count())] == [90.0, 270.0, 0.0, 180.0]
    assert "Orientation" in [label.text() for label in settings.findChildren(QLabel)]
    window.close()


def test_the_beam_fill_box_sets_the_beam_width_and_shows_the_edge(application):
    """The scanner page's "Beam fill" (percent of the scanner's width): its picture and, for a
    Gaussian beam, how bright the beam is at the scanner's edge."""
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    controls = window.context_bar.scanner_settings.beam_fill
    assert not controls.isVisible()  # while placing there is no scanner to fill
    click_at(window, 100.0)
    window.model.set_beam_profile("gaussian")
    window.tools.scanner_tool.show_selected()
    application.processEvents()
    state = window.model.state
    mirror = scanners.scanning_mirrors(state)[0]
    assert controls.isVisible()
    assert controls.fill_box.value() == pytest.approx(
        100.0 * state.fields[0].diameter_mm / (2.0 * mirror.half_width_mm), abs=0.5
    )
    controls.fill_box.setValue(100.0)
    controls.fill_box.editingFinished.emit()
    application.processEvents()
    assert state.selected_field.diameter_mm == pytest.approx(2.0 * mirror.half_width_mm)
    assert controls.power_label.text().startswith("power ")
    assert controls.width_label.text() == f"{state.selected_field.diameter_mm:.1f} mm"
    assert controls.picture.fill is not None and controls.picture.fill.fraction == pytest.approx(
        1.0
    )
    assert controls.profile.fill is controls.picture.fill  # the profile beside it shows it too
    window.model.set_beam_profile("uniform")
    window.tools.scanner_tool.show_selected()
    assert controls.power_label.text() == "power 98 %"  # the face's corners are cut off
    window.close()


def test_the_beam_fill_group_keeps_its_room_when_hidden(application):
    """Showing or hiding it moves nothing else on the page."""
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    settings = window.context_bar.scanner_settings
    others = (settings.rotation_group, settings.quick_scan)
    before = [widget.geometry() for widget in others]
    click_at(window, 100.0)
    application.processEvents()
    assert settings.beam_fill.isVisible()
    assert [widget.geometry() for widget in others] == before
    window.close()


def test_the_fill_picture_draws_the_face_s_own_outline(application):
    """A face with corners cut off was drawn as an ellipse (#532): the beam is drawn strongly at
    a place on the face outside that ellipse, and faintly beyond the corner cut off."""
    fill = scanners.BeamFill(
        fraction=3.0,
        gaussian=False,
        across_mm=8.0,
        along_mm=8.0,
        corners_mm=((4, 4), (-4, 4), (-4, -4), (1, -4), (4, -1)),
        power_caught=0.5,
    )
    picture = FillPicture()
    picture.show_fill(fill)
    image = picture.grab().toImage()
    pixels_per_mm = image.width() / PICTURE_SIZE_PX * (PICTURE_SIZE_PX / 2 - PICTURE_MARGIN_PX) / 4

    def colour_at(across_mm: float, along_mm: float):
        middle = image.width() / 2
        x, y = middle + across_mm * pixels_per_mm, middle - along_mm * pixels_per_mm
        return image.pixelColor(int(x), int(y))

    on_face = colour_at(0.0, 0.0)
    assert colour_at(3.1, 3.1) == on_face  # in a corner; an ellipse ends at 2.8 mm
    assert colour_at(3.6, -3.6) != on_face  # beyond the corner cut off
