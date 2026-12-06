"""GUI tests: placing, dragging and deleting lenses with the tools."""

import numpy as np
import pytest
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest

from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def test_window_adds_pairs_and_deletes_lenses(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()

    window.model.add_lens("ACT508-200-A")
    window.side_view.rebuild_element_graphics()
    assert len(window.side_view.element_graphics) == 2

    window.make_plossl(0)  # the first lens becomes a pair
    assert len(window.side_view.element_graphics) == 3
    assert not element_menu_action(window, 0, "Split assembly").menu()
    assert element_menu_action(window, 2, "Make Plossl").isEnabled()
    window.model.state.selected_field.angle_deg = 5.0
    window.recompute_and_redraw()
    window.update_slow_plots()
    window.mtf_tabs.setCurrentIndex(1)  # ray fan tab
    assert "EFL=" in window.status_label.text()

    window.delete_element(1)
    window.recompute_and_redraw()
    assert len(window.side_view.element_graphics) == 2
    window.close()


def test_add_catalogue_lens_tool_places_the_lens_chosen_in_the_browser(application):
    """#70: the browser takes the bottom-right corner. Once the chosen lens is placed, the
    tool goes back to Move with it selected: no second ghost appears beside it."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, browser = window.side_view, window.lens_browser
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    assert window.bottom_right.currentWidget() is browser
    assert window.context_bar.pages.currentWidget() is browser.filter_controls
    assert side_view.placement is None  # no lens chosen yet

    browser.search_box.setText("LA1050")
    assert browser.select_part_number(browser._lens_items()[0].text(0))
    assert side_view.placement is not None
    part_number = side_view.placement.elements[0].part_number
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.placement is None
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert window.bottom_right.currentWidget() is window.field_tabs
    assert [lens.part_number for lens in window.model.state.elements].count(part_number) == 1
    assert window.model.state.elements[side_view.selected_index].part_number == part_number

    # Choosing the tool again offers the same lens, for the rare case of wanting another.
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    assert side_view.placement.elements[0].part_number == part_number
    window.close()


def test_placing_a_lens_with_the_ghost(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    existing = window.model.state.elements[0]

    # Pointing at the existing lens snaps the ghost next to it; a click places it there.
    side_view.start_placement([window.model.make_lens("LA1050")])
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, existing.z + 1.0))
    assert side_view.placement.fits
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, existing.z + 1.0)))
    assert side_view.placement is None
    lenses = window.model.state.elements
    assert [lens.part_number for lens in lenses] == ["LA1050", "ACT508-200-A"]
    assert lenses[0].back_z <= lenses[1].z + 1e-9
    assert len(side_view.element_graphics) == 2

    # Escape (here: cancel_placement) leaves the bench unchanged.
    side_view.start_placement([window.model.make_lens("LA1050")])
    side_view.cancel_placement()
    assert len(window.model.state.elements) == 2
    assert all(graphics.region.movable for graphics in side_view.element_graphics)
    window.close()


def test_placing_hovering_and_dragging_a_paraxial_lens(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view

    # The context bar's focal length sets the new lens; a click on the axis places it.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    window.context_bar.focal_length.box.setValue(-80)
    assert side_view.placement.elements[0].paraxial_focal_length_mm == -80.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 40.0)))
    paraxial_lens = window.model.state.elements[0]
    window.tools.escape()  # back to Move, so the lens can be hovered and dragged
    assert paraxial_lens.is_paraxial and paraxial_lens.z == pytest.approx(40.0, abs=1.0)

    # A zero-thickness lens can still be hovered a couple of pixels off its line ...
    window.recompute_and_redraw()
    pixel_mm = side_view.getPlotItem().vb.viewPixelSize()[0]
    near_line = QPointF(paraxial_lens.z + 2 * pixel_mm, 0.0)
    assert side_view.element_index_at(near_line) == 0
    assert not window.build_element_menu(0).actions()[0].isEnabled()  # Flip is greyed out

    # ... and dragged: the drag region is wider than the lens, centred on it.
    graphics = side_view.element_graphics[0]
    region_start, region_end = graphics.region.getRegion()
    assert region_start < paraxial_lens.z < region_end
    graphics.region.setRegion((region_start + 10.0, region_end + 10.0))
    assert paraxial_lens.z == pytest.approx(region_start + 10.0 + graphics.grab_margin_mm)

    # A focal length of zero is not a lens, so nothing follows the pointer.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    window.context_bar.focal_length.box.setValue(0)
    assert side_view.placement is None
    window.close()


def test_the_paraxial_lens_tool_stays_on_until_escape_or_another_tool(application):
    """#70: it places lens after lens; Escape or V goes back to Move."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, palette, tools = window.side_view, window.tool_palette, window.tools
    assert palette.current_tool() == Tool.MOVE
    assert window.context_bar.pages.currentWidget() is window.context_bar.empty_page.parentWidget()

    palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert window.context_bar.pages.currentWidget() is (
        window.context_bar.paraxial_page.parentWidget()
    )
    for z_mm in (30.0, 400.0):
        side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
        assert side_view.placement is not None  # a new ghost follows after each click
    assert sum(lens.is_paraxial for lens in window.model.state.elements) == 2

    # The ghost takes a new focal length at once, and the tool stays on.
    window.context_bar.focal_length.box.setValue(-50)
    assert side_view.placement.elements[0].paraxial_focal_length_mm == -50.0
    assert palette.current_tool() == Tool.ADD_PARAXIAL_LENS

    # Escape goes back to Move with the lens just placed selected, ready to be adjusted.
    tools.escape()
    assert palette.current_tool() == Tool.MOVE and side_view.placement is None
    last_placed = side_view.selected_index
    assert window.model.state.elements[last_placed].z == pytest.approx(400.0, abs=1.0)
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.paraxial_page.parentWidget()
    assert bar.paraxial_values_mm() == (100.0, pytest.approx(50.8))

    # A right click (a cancelled placement) ends the tool too; V chooses Move.
    palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    side_view.cancel_placement()
    assert palette.current_tool() == Tool.MOVE
    palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    QTest.keyClick(window, Qt.Key.Key_V)
    assert palette.current_tool() == Tool.MOVE and side_view.placement is None
    window.close()


def test_a_selected_paraxial_lens_is_edited_from_the_context_bar(application):
    """#70: click a paraxial lens, then its focal length and diameter sliders change it."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, bar = window.side_view, window.context_bar
    window.model.insert_element(window.model.make_paraxial_lens(80.0, z=400.0))
    side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    paraxial_index = next(
        index for index, lens in enumerate(window.model.state.elements) if lens.is_paraxial
    )

    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))
    assert side_view.selected_index == paraxial_index
    assert bar.pages.currentWidget() is bar.paraxial_page.parentWidget()
    assert bar.paraxial_values_mm() == (80.0, pytest.approx(50.8))

    bar.focal_length.slider.setValue(bar.focal_length.slider.maximum())  # 1000 mm
    bar.diameter.box.setValue(20.0)
    lens = window.model.state.elements[paraxial_index]
    assert lens.paraxial_focal_length_mm == pytest.approx(1000.0)
    assert lens.semi_aperture == pytest.approx(10.0)
    bar.sign_button.click()
    assert lens.paraxial_focal_length_mm == pytest.approx(-1000.0) and lens.is_negative

    # The next lens to be placed keeps its own values; a click on empty space deselects.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert bar.paraxial_values_mm() == (100.0, pytest.approx(50.8))
    bar.diameter.box.setValue(12.0)
    assert side_view.placement.elements[0].semi_aperture == pytest.approx(6.0)
    window.tools.escape()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.selected_index is None
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()
    window.close()


def test_a_drag_event_for_a_deleted_lens_is_ignored(application):
    """Pressing Del mid-drag rebuilt the graphics; the next drag event raised ValueError."""
    window = MainWindow(act508_model())
    window.model.add_lens("AC254-050-A")
    window.side_view.rebuild_element_graphics()
    dragged = window.side_view.element_graphics[1]
    window.delete_element(1)  # rebuilds the graphics, so `dragged` is no longer shown
    window.side_view.on_element_dragged(dragged)
    assert len(window.model.state.elements) == 1
    window.close()


def test_a_whitebox_part_chosen_in_the_browser_is_placed_by_a_click(application):
    """#268: a Whitebox (black box) part showed its ghost but a click placed nothing.

    The part is known only from 750 to 1070 nm and the default beam is 555 nm: the refusal
    is shown, not lost; with a beam it covers the part is placed, and traces.
    """
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, browser = window.side_view, window.lens_browser
    part_number = "Thorlabs LSM54-850"
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    controls = browser.filter_controls  # "Suits the beams" would hide the part at 555 nm
    controls.coating_combo.setCurrentIndex(controls.coating_combo.findText("All coatings"))
    browser.search_box.setText(part_number)

    assert browser.select_part_number(part_number)  # beam at 555 nm: no data
    assert side_view.placement is None
    assert "a beam is at 555 nm" in window.statusBar().currentMessage()

    window.model.set_field_value(0, "wavelength_nm", 850.0)
    browser.tree.setCurrentItem(None)  # choose the part afresh
    assert browser.select_part_number(part_number)
    assert side_view.placement.elements[0].is_black_box

    # The beam changes while the ghost follows the pointer: the click says why it fails.
    window.model.state.fields[0].wavelength_nm = 555.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.placement is not None  # still being placed
    assert "a beam is at 555 nm" in window.statusBar().currentMessage()
    assert window.model.state.elements[0].part_number != part_number

    window.model.state.fields[0].wavelength_nm = 850.0
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.placement is None
    assert [lens.part_number for lens in window.model.state.elements].count(part_number) == 1
    box = next(lens for lens in window.model.state.elements if lens.is_black_box)
    assert box.black_box == part_number
    application.processEvents()  # the update runs the trace on the bench with the box
    optic = build_optic(window.model.state)
    state = window.model.state
    rays = trace_rays(optic, launch_rays(state, state.fields[0], optic, np.zeros(1), np.zeros(1)))
    assert np.all(np.isfinite(np.asarray(rays.x)))
    window.close()
