"""GUI tests: the Scanner tool, its context bar page and the fast-axis choice (#451 stage 5)."""

from raycrafter.core.state import PlacedMirror
from raycrafter.gui.main_window import MainWindow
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


def pick_part(window: MainWindow, part_number: str) -> None:
    box = window.context_bar.scanner_settings.part_box
    box.setCurrentIndex(box.findData(part_number))
    box.activated.emit(box.currentIndex())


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
    settings = bar.scanner_settings
    assert not settings.part_box.isEnabled()
    assert settings.part_box.currentData() == "GVS002"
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


def test_the_drop_down_names_makers_and_is_a_current_first_box(application):
    from raycrafter.gui.current_first_combo import CurrentFirstComboBox

    window = window_with_the_scanner_tool(application)
    settings = window.context_bar.scanner_settings
    box = settings.part_box
    assert isinstance(box, CurrentFirstComboBox)
    texts = [box.itemText(row) for row in range(box.count())]
    assert "Thorlabs GVS002 (pair, 5 mm beam)" in texts
    makers = [text.split(" ")[0] for text in texts]
    assert makers == sorted(makers)  # grouped, the makers in order
    assert box.currentData() == "GVS002"
    pick_part(window, "QS10X-AG")
    assert box.currentData() == "QS10X-AG"
    assert len(window.side_view.placement.elements) == 1  # a new, one-mirror ghost
    pick_part(window, "GVS012/M")
    assert len(window.side_view.placement.elements) == 2
    for widget in settings.findChildren(CurrentFirstComboBox):
        assert type(widget) is CurrentFirstComboBox
    window.close()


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


def test_the_scan_popup_caps_the_angle_at_the_parts_limit(application):
    window = window_with_the_scanner_tool(application)
    click_at(window, 200.0)
    settings = window.context_bar.scanner_settings
    popup = settings.scan_settings
    scan_before = mirrors_of(window)[0].scan
    assert not popup.depth_box.isEnabled()  # the pivot depth is the part's
    popup.angle_box.setValue(30.0)  # above the GVS002's 25 degrees
    application.processEvents()
    assert mirrors_of(window)[0].scan == scan_before
    assert "scans at most 25 degrees" in window.statusBar().currentMessage()
    assert popup.angle_box.value() == scan_before.max_angle_deg  # shown as it still is
    popup.count_box.setValue(5)
    window.recompute_and_redraw()
    assert mirrors_of(window)[0].scan.angle_count == 5
    window.close()


def test_the_fast_axis_box_appears_with_two_scanners_and_moves_nothing(application):
    window = window_with_the_scanner_tool(application, "QS7X-AG")
    click_at(window, 200.0)
    settings = window.context_bar.scanner_settings
    popup = settings.scan_settings
    popup.show()
    application.processEvents()
    assert not popup.fast_box.isVisible()  # one scanner
    geometries = {
        widget: widget.geometry()
        for widget in (popup.angle_box, popup.count_box, popup.pattern_box, popup.scanning_box)
    }
    # A second scanner, placed behind the first.
    window.tool_palette.tool_actions[Tool.ADD_SCANNER].trigger()
    pick_part(window, "QS10X-AG")
    click_at(window, 400.0)
    window.side_view.set_selected_element(1)
    window.recompute_and_redraw()
    popup.show()
    application.processEvents()
    assert popup.fast_box.isVisible()
    for widget, geometry in geometries.items():
        assert widget.geometry() == geometry
    assert popup.fast_box.itemText(0).startswith("Automatic (")
    assert [popup.fast_box.itemText(row) for row in (1, 2)] == ["QS7X-AG", "QS10X-AG"]
    model = window.model
    assert model.state.fast_scanner_id is None

    popup.fast_box.setCurrentIndex(2)
    popup.fast_box.activated.emit(2)
    window.recompute_and_redraw()
    chosen = model.state.elements[popup.fast_box.itemData(2)]
    assert model.state.fast_scanner_id == chosen.element_id
    assert popup.fast_box.currentIndex() == 2

    popup.fast_box.setCurrentIndex(0)
    popup.fast_box.activated.emit(0)
    window.recompute_and_redraw()
    assert model.state.fast_scanner_id is None

    window.undo()  # back to the choice of the first scanner
    window.recompute_and_redraw()
    assert model.state.fast_scanner_id == chosen.element_id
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
