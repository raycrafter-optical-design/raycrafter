"""GUI tests: placing, dragging and deleting lenses with the tools."""

import numpy as np
import pytest
from PyQt6.QtCore import QPoint, QPointF, Qt
from PyQt6.QtTest import QTest

from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.gui.lens_browser import OVERHANG_PX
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
    window.show_tab(window.ray_fan_panel)
    assert "EFL=" in window.status_label.text()

    window.delete_element(1)
    window.recompute_and_redraw()
    assert len(window.side_view.element_graphics) == 2
    window.close()


def test_add_catalogue_lens_tool_places_the_lens_chosen_in_the_browser(application):
    """A fresh choice is required after each placement, but the drawer stays open."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, browser = window.side_view, window.lens_browser
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    assert not window.catalogue_drawer.isHidden()
    assert browser.isAncestorOf(browser.filter_controls)
    from raycrafter.gui.side_readouts import analysis_top

    workspace = window.mode_buttons.parentWidget()
    # The browser overhangs the analysis row a little, top and bottom.
    drawn = window.catalogue_drawer.browser
    row_top = workspace.mapTo(window, QPoint(0, analysis_top(window.mode_buttons))).y()
    assert drawn.mapTo(window, QPoint()).y() == row_top - OVERHANG_PX
    bottom = drawn.mapTo(window, QPoint(0, drawn.height() - 1)).y()
    footer_top = window.footer_row.mapTo(window, QPoint()).y()
    assert footer_top < bottom < footer_top + window.footer_row.height() // 2
    assert side_view.placement is None  # no lens chosen yet

    browser.search_box.setText("LA1050")
    assert browser.select_part_number(browser._lens_items()[0].text(0))
    assert side_view.placement is not None
    part_number = side_view.placement.elements[0].part_number
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.placement is None
    assert window.tool_palette.current_tool() == Tool.ADD_CATALOGUE_LENS
    assert browser.isVisible()
    assert browser.search_box.text() == "LA1050"
    assert [lens.part_number for lens in window.model.state.elements].count(part_number) == 1
    assert browser.select_part_number(part_number)
    assert side_view.placement.elements[0].part_number == part_number
    window.tools.escape()
    assert window.catalogue_drawer.isHidden()
    assert side_view.placement is None
    assert window.tool_palette.current_tool() == Tool.MOVE
    window.close()


def test_clicking_the_wash_beside_the_catalogue_closes_it(application):
    """#454: the faded analysis beside the drawer dismisses it; the drawer itself does not."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_CATALOGUE_LENS].trigger()
    drawer = window.catalogue_drawer
    drawer.slide.setCurrentTime(drawer.slide.duration())
    QTest.mouseClick(drawer, Qt.MouseButton.LeftButton, pos=drawer.browser.geometry().center())
    assert not drawer.isHidden()
    QTest.mouseClick(
        drawer, Qt.MouseButton.LeftButton, pos=drawer._wash_area().topRight() + QPoint(-5, 5)
    )
    assert drawer.isHidden()
    assert window.tool_palette.current_tool() == Tool.MOVE
    window.close()


def test_the_catalogue_keeps_its_search_and_closes_for_direct_tools(application):
    """#454: reopening finds the search as it was; a direct-placement tool closes the drawer."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    actions = window.tool_palette.tool_actions
    actions[Tool.ADD_CATALOGUE_LENS].trigger()
    window.lens_browser.search_box.setText("LA1050")
    actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert window.catalogue_drawer.isHidden()
    actions[Tool.ADD_CATALOGUE_LENS].trigger()
    assert not window.catalogue_drawer.isHidden()
    assert window.lens_browser.search_box.text() == "LA1050"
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

    # A click on the axis places the lens, then Move is active with the new lens selected.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert side_view.placement.elements[0].is_paraxial
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 40.0)))
    paraxial_lens = window.model.state.elements[0]
    assert window.tool_palette.current_tool() == Tool.MOVE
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

    window.close()


def test_the_paraxial_lens_tool_places_one_lens_then_selects_it(application):
    """The bar is empty while the ghost follows; a click places it, selects it, and goes to Move."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view, palette, bar = window.side_view, window.tool_palette, window.context_bar
    assert palette.current_tool() == Tool.MOVE

    palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()
    assert side_view.placement is not None
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 400.0)))

    assert palette.current_tool() == Tool.MOVE and side_view.placement is None
    assert sum(lens.is_paraxial for lens in window.model.state.elements) == 1
    placed = window.model.state.elements[side_view.selected_index]
    assert placed.is_paraxial and placed.z == pytest.approx(400.0, abs=1.0)
    assert bar.pages.currentWidget() is bar.paraxial_page.parentWidget()
    assert bar.paraxial_values_mm() == (100.0, pytest.approx(50.8))

    # Another lens needs the tool chosen again. A cancelled placement and V end it too.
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

    # The next lens to be placed has the default values and an empty bar; a click on empty
    # space deselects.
    window.tool_palette.tool_actions[Tool.ADD_PARAXIAL_LENS].trigger()
    assert bar.pages.currentWidget() is bar.empty_page.parentWidget()
    assert side_view.placement.elements[0].paraxial_focal_length_mm == pytest.approx(100.0)
    window.tools.escape()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 30.0)))
    assert side_view.selected_index is None
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.MOVE]  # the fields'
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


@pytest.mark.parametrize("make", ["lens", "aperture"])
def test_a_ghost_casts_a_shadow_down_and_right_until_it_is_placed(application, make):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    element = (
        window.model.make_lens("LA1050") if make == "lens" else window.model.make_aperture(0.0, 5.0)
    )
    side_view.start_placement([element])
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, 140.0))
    side_view.viewport().repaint()  # paints the shadow
    shadow = side_view.placement.shadow.item
    assert shadow.isVisible() and not shadow.boundingRect().isEmpty()
    assert shadow.zValue() < side_view.placement.ghosts[0].outline.zValue()
    # Offset right (+z) and down the screen (-y).
    assert shadow.pos().x() > 0 and shadow.pos().y() < 0
    if make == "lens":
        # None of it shows through the ghost's see-through glass.
        element = side_view.placement.elements[0]
        inside = side_view.mapFromScene(
            scene_point_on_axis(side_view, (element.z + element.back_z) / 2)
        ) + QPoint(0, -10)
        with_shadow = side_view.viewport().grab().toImage().pixelColor(inside)
        shadow.setVisible(False)
        side_view.viewport().repaint()
        without_shadow = side_view.viewport().grab().toImage().pixelColor(inside)
        assert with_shadow == without_shadow
    side_view.cancel_placement()
    assert shadow.scene() is None  # gone with the ghost
    window.close()
