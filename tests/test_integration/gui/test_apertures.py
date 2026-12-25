"""GUI tests: the aperture tool, its diameter slider and how apertures are shown."""

import numpy as np
import pytest
from PyQt6.QtWidgets import QInputDialog

from raycrafter.core.materials import WATER
from raycrafter.core.plot_geometry import NO_SIZE_PLANE_HALF_HEIGHT_MM
from raycrafter.core.state import PlacedAperture
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def window_with_a_placed_aperture(application, z_mm: float = 60.0) -> MainWindow:
    """A window on whose bench an aperture was placed with the tool, which selects it."""
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    return window


def aperture_of(window: MainWindow) -> PlacedAperture:
    element = window.model.state.elements[0]
    assert isinstance(element, PlacedAperture)
    return element


def test_the_aperture_tool_places_one_open_aperture_and_selects_it(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    side_view = window.side_view
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    assert side_view.placement is not None
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 60.0)))
    assert side_view.placement is None
    assert window.tool_palette.current_tool() == Tool.MOVE
    apertures = [e for e in window.model.state.elements if isinstance(e, PlacedAperture)]
    assert [aperture.z for aperture in apertures] == pytest.approx([60.0], abs=1.0)
    assert apertures[0].is_open
    assert window.model.state.source_z == 100.0  # still at the first lens
    bar = window.context_bar  # its diameter can be set straight away
    assert side_view.selected_index == 0
    assert bar.pages.currentWidget() is bar.aperture_page.parentWidget()
    window.close()


def test_a_selected_aperture_shows_its_diameter_slider(application):
    window = window_with_a_placed_aperture(application)
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.aperture_page.parentWidget()
    slider = bar.aperture_slider
    assert slider.value() == pytest.approx(11.0)  # 10 % wider than the 10 mm beam
    assert slider.box.suffix() == " mm (open)"
    assert slider.slider.value() == slider.slider.maximum()

    window.side_view.set_selected_element(None)
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.MOVE]
    window.close()


def test_dragging_the_aperture_slider_sets_and_opens_it_as_one_undo_step(application):
    window = window_with_a_placed_aperture(application)
    slider = window.context_bar.aperture_slider
    window.model.clear_undo_history()

    slider.slider.setSliderDown(True)
    for step in (700, 400, 0):
        slider.slider.setValue(step)
        window.recompute_and_redraw()
        assert window.is_dragging()
    assert aperture_of(window).diameter_mm == 0.0
    assert "no light" in window.status_label.text()
    assert not window.model.history.can_undo
    slider.slider.setValue(500)
    slider.slider.setSliderDown(False)
    window.recompute_and_redraw()
    assert aperture_of(window).diameter_mm == pytest.approx(5.5)
    assert slider.box.suffix() == " mm"
    window.undo()
    assert aperture_of(window).is_open and not window.model.history.can_undo

    window.recompute_and_redraw()
    window.side_view.set_selected_element(0)
    slider.box.setValue(4.0)  # typed
    assert aperture_of(window).diameter_mm == 4.0
    slider.slider.setValue(slider.slider.maximum())  # the right end opens it
    assert aperture_of(window).is_open
    window.close()


def test_an_aperture_is_drawn_named_and_dragged_like_an_element(application):
    window = window_with_a_placed_aperture(application)
    side_view = window.side_view
    side_view.set_hovered_element(0)
    assert side_view.name_tag.toPlainText() == "Aperture (open)"
    blades_z, blades_y = side_view.element_graphics[0].shape.outline.getData()
    assert blades_z[0] == pytest.approx(60.0, abs=1.0)
    assert blades_y[0] == pytest.approx(5.5)  # the opening's edge

    lens_z = window.model.state.lenses[0].z
    region = side_view.element_graphics[0].region
    margin = side_view.element_graphics[0].grab_margin_mm
    region.setRegion((150.0 - margin, 150.0 + margin))  # dragged past the lens
    window.recompute_and_redraw()
    state = window.model.state
    assert isinstance(state.elements[1], PlacedAperture)
    assert state.elements[1].z == pytest.approx(150.0, abs=0.1)
    assert state.lenses[0].z == lens_z
    assert side_view.element_graphics[1].shape.outline.getData()[0][0] == pytest.approx(
        150.0, abs=0.1
    )
    window.close()


def test_the_menu_of_an_aperture_offers_only_what_applies(application):
    window = window_with_a_placed_aperture(application)
    texts = [action.text() for action in window.build_element_menu(0).actions()]
    assert "Delete\tDel" in texts and "Make assembly" in texts
    assert not any("Plossl" in text or "Replace" in text or "Swap" in text for text in texts)
    assert not element_menu_action(window, 0, "Flip\tF").isEnabled()
    window.flip_lens(0)  # the F key: nothing happens
    window.delete_element(0)
    window.recompute_and_redraw()
    assert len(window.side_view.element_graphics) == 1
    window.close()


def test_apertures_appear_in_the_bench_viewer_report_and_3d_scene(application):
    window = window_with_a_placed_aperture(application)
    window.docked.show_view(DockedView.BENCH)
    row = window.docked.bench_viewer.element_section.child(0)
    assert (row.text(1), row.text(3)) == ("Aperture", "open")
    window.model.set_aperture_diameter(0, 6.0)
    window.recompute_and_redraw()
    assert row.text(3).startswith("Ø6 mm")

    assert "Aperture Ø6 mm" in build_report_html(window.model)
    scene = window.model.build_scene()
    assert [item.kind for item in scene.objects][:2] == ["aperture", "lens"]
    window.docked.show_view(DockedView.VIEW_3D)
    application.processEvents()
    window.close()


def test_an_aperture_is_placed_between_locked_lenses_and_drags_them_with_it(application):
    window = MainWindow(act508_model())
    window.show()
    application.processEvents()
    model, side_view = window.model, window.side_view
    model.insert_element(model.make_lens("AC254-100-A", front_z=250.0))
    model.set_gap_locked(0, True)
    side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    lens_z = [element.z for element in model.state.elements]

    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, 200.0))
    assert side_view.placement.fits
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 200.0)))
    window.recompute_and_redraw()
    assert [type(element).__name__ for element in model.state.elements] == [
        "PlacedLens",
        "PlacedAperture",
        "PlacedLens",
    ]
    assert model.state.elements[1].z == pytest.approx(200.0, abs=1.0)

    graphics = side_view.element_graphics[1]
    region_start, region_end = graphics.region.getRegion()
    graphics.region.setRegion((region_start + 20.0, region_end + 20.0))  # a drag
    # The locked gaps are honoured: the lenses come with the aperture, as with any block.
    assert model.state.elements[1].z == pytest.approx(220.0, abs=1.0)
    assert [model.state.elements[0].z, model.state.elements[2].z] == pytest.approx(
        [z + 20.0 for z in lens_z], abs=1.0
    )
    window.recompute_and_redraw()
    window.close()


# ----------------------------------------------------- a back aperture with no size (#138)


def drawn_heights(window: MainWindow) -> list[float]:
    """The lowest and highest points of the first element's outline."""
    _z, y = window.side_view.element_graphics[0].shape.outline.getData()
    finite = y[np.isfinite(y)]
    return [float(finite.min()), float(finite.max())]


def test_an_open_back_aperture_is_a_plane_with_no_size(application, monkeypatch):
    window = window_with_a_placed_aperture(application)
    side_view = window.side_view
    blades = drawn_heights(window)
    assert "Set pupil diameter…" not in [a.text() for a in window.build_element_menu(0).actions()]

    window.set_back_aperture(0)
    window.recompute_and_redraw()
    plane = [-NO_SIZE_PLANE_HALF_HEIGHT_MM, NO_SIZE_PLANE_HALF_HEIGHT_MM]
    assert drawn_heights(window) == plane != blades
    window.model.state.fields[0].diameter_mm = 30.0  # a wider beam changes nothing
    window.recompute_and_redraw()
    assert drawn_heights(window) == plane
    assert side_view.role_markers.back_aperture_tag.toPlainText().endswith("no size set")
    assert window.context_bar.aperture_slider.box.text() == "no size set"
    assert "no size set" not in window.model.state.elements[0].name
    assert build_report_html(window.model)

    monkeypatch.setattr(QInputDialog, "getDouble", lambda *args, **options: (13.0, True))
    element_menu_action(window, 0, "Set pupil diameter…").trigger()
    window.recompute_and_redraw()
    assert aperture_of(window).diameter_mm == 13.0
    assert drawn_heights(window)[1] != plane[1]
    assert side_view.role_markers.back_aperture_tag.toPlainText() == "back aperture"
    assert window.context_bar.aperture_slider.box.text() == "13.00 mm"

    window.undo()
    window.recompute_and_redraw()
    assert aperture_of(window).is_open and drawn_heights(window) == plane
    window.close()


def test_opening_an_aperture_that_holds_two_media_apart_says_why(application):
    """Release review: the refusal was lost in the Qt slot, so the slider showed the aperture
    open while it stayed closed, and nothing said why."""
    window = window_with_a_placed_aperture(application)
    model = window.model
    model.set_aperture_diameter(0, 5.0)
    model.set_gap_medium(0, WATER)  # behind the aperture; air in front of it
    window.recompute_and_redraw()

    window.tools.on_aperture_changed(None)  # the slider's open end
    application.processEvents()

    assert aperture_of(window).diameter_mm == 5.0
    assert "cannot be opened" in window.statusBar().currentMessage()
    window.close()


# ------------------------------------------------------------------- rectangles (#23)


def choose_shape(settings, shape: str) -> None:
    """Pick a shape in the drop-down, as the mouse does."""
    settings.shape_box.setCurrentIndex(settings.shape_box.findData(shape))
    settings.shape_box.activated.emit(settings.shape_box.currentIndex())


def test_an_aperture_is_made_rectangular_and_round_again_in_the_bar(application):
    window = window_with_a_placed_aperture(application)
    settings = window.context_bar.aperture_settings
    settings.slider.box.setValue(8.0)
    window.recompute_and_redraw()

    choose_shape(settings, "rectangle")
    window.recompute_and_redraw()
    assert aperture_of(window).rectangle_mm == (8.0, 8.0)  # as wide as it was
    assert (settings.width_box.value(), settings.height_box.value()) == (8.0, 8.0)
    settings.width_box.setValue(12.5)
    window.recompute_and_redraw()
    assert aperture_of(window).rectangle_mm == (12.5, 8.0)

    choose_shape(settings, "round")
    window.recompute_and_redraw()
    assert aperture_of(window).diameter_mm == 8.0  # the circle inside
    assert settings.slider.value() == 8.0
    window.close()


def test_an_open_aperture_becomes_the_square_about_its_light(application):
    window = window_with_a_placed_aperture(application)
    choose_shape(window.context_bar.aperture_settings, "rectangle")
    assert aperture_of(window).rectangle_mm == (11.0, 11.0)  # 10 % wider than the 10 mm beam
    window.close()


def test_choosing_the_shape_an_aperture_already_has_keeps_its_size(application):
    """Qt reports a choice in a drop-down also when it is the one already chosen."""
    window = window_with_a_placed_aperture(application)
    settings = window.context_bar.aperture_settings
    choose_shape(settings, "round")
    assert aperture_of(window).is_open

    settings.slider.box.setValue(8.0)
    window.recompute_and_redraw()
    choose_shape(settings, "round")
    assert aperture_of(window).diameter_mm == 8.0

    choose_shape(settings, "rectangle")
    window.recompute_and_redraw()
    settings.width_box.setValue(12.5)
    window.recompute_and_redraw()
    choose_shape(settings, "rectangle")
    assert aperture_of(window).rectangle_mm == (12.5, 8.0)
    window.close()


def test_changing_the_shape_of_an_aperture_resizes_nothing(application):
    window = window_with_a_placed_aperture(application)
    settings = window.context_bar.aperture_settings
    application.processEvents()
    before = settings.shape_box.geometry(), settings.size_slot.geometry(), settings.width()
    choose_shape(settings, "rectangle")
    window.recompute_and_redraw()
    application.processEvents()
    assert settings.size_slot.currentIndex() == 1
    after = settings.shape_box.geometry(), settings.size_slot.geometry(), settings.width()
    assert after == before
    window.close()


def test_the_stop_stays_round_and_a_rectangle_is_not_offered_as_the_stop(application):
    window = window_with_a_placed_aperture(application)
    settings = window.context_bar.aperture_settings
    settings.slider.box.setValue(5.0)
    window.set_stop(0)
    window.recompute_and_redraw()
    choose_shape(settings, "rectangle")
    assert "must be round" in window.statusBar().currentMessage()
    window.recompute_and_redraw()
    assert aperture_of(window).diameter_mm == 5.0
    assert settings.shape_box.currentData() == "round"  # shown as it is again

    window.set_stop(None)
    window.recompute_and_redraw()
    element_menu_action(window, 0, "Aperture stop")  # offered while it is round
    window.model.set_aperture_rectangle(0, 5.0, 4.0)
    with pytest.raises(AssertionError):
        element_menu_action(window, 0, "Aperture stop")
    window.close()
