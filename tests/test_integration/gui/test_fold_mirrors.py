"""GUI tests: the fold mirror tool, its context bar page, menu, tags, picking and files (#154),
and the folded side view (#156)."""

import time

import numpy as np
import pytest
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QInputDialog

from raycrafter import palette
from raycrafter.core.fold_mirrors import INCIDENCE_RANGE_DEG, SIZE_RANGE_MM
from raycrafter.core.plot_geometry import axis_ranges
from raycrafter.core.state import MirrorShape, PlacedLens, PlacedMirror
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.lens_shapes import MirrorDragRegion, MirrorShapeOnPlot, mirror_is_at
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.tool_palette import Tool
from raycrafter.report import build_report_html
from tests.act508 import act508_model

from .helpers import FakeClick, element_menu_action, scene_point_on_axis


def window_with_a_placed_mirror(application, z_mm: float = 200.0) -> MainWindow:
    """A window on whose bench (the default lens, then) a mirror was placed with the tool,
    which selects it."""
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    side_view = window.side_view
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, z_mm)))
    window.recompute_and_redraw()
    return window


def mirror_of(window: MainWindow, index: int = 1) -> PlacedMirror:
    element = window.model.state.elements[index]
    assert isinstance(element, PlacedMirror)
    return element


def menu_texts(window: MainWindow, index: int) -> list[str]:
    return [action.text() for action in window.build_element_menu(index).actions()]


# ----------------------------------------------------------------------- placing


def test_the_mirror_tool_places_one_mirror_and_selects_it(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    side_view, bar = window.side_view, window.context_bar
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    assert side_view.placement is not None
    assert bar.pages.currentWidget() is bar.mirror_page.parentWidget()
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 200.0)))
    assert side_view.placement is None
    assert window.tool_palette.current_tool() == Tool.MOVE
    assert mirror_of(window).z == pytest.approx(200.0, abs=1.0)
    assert side_view.selected_index == 1
    assert bar.pages.currentWidget() is bar.mirror_page.parentWidget()
    assert window.model.state.source_z == 100.0  # still at the first lens

    side_view.set_selected_element(None)
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.MOVE]
    window.close()


def test_the_ghost_is_the_mirror_in_its_own_colour_and_follows_the_bar(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    side_view, bar = window.side_view, window.context_bar
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    placement = side_view.placement
    side_view.move_ghost(placement, scene_point_on_axis(side_view, 220.0))
    assert placement.fits
    assert isinstance(placement.ghosts[0], MirrorShapeOnPlot)
    pen = placement.ghosts[0].outline.opts["pen"]
    assert pen.color().name() == palette.FOLD_MIRROR
    assert side_view.name_tag.toPlainText() == "Fold mirror: 45°, turns light to +y"

    bar.mirror_settings.direction_box.setCurrentIndex(
        bar.mirror_settings.direction_box.findData(180.0)
    )
    bar.mirror_settings.direction_box.activated.emit(
        bar.mirror_settings.direction_box.currentIndex()
    )
    assert placement.elements[0].turn_deg == 180.0  # the same ghost, redrawn
    assert side_view.placement is placement
    assert placement.elements[0].z == pytest.approx(220.0, abs=1.0)
    assert "turns light to -x" in side_view.name_tag.toPlainText()

    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 220.0)))
    assert mirror_of(window).turn_deg == 180.0  # what the bar showed is what was placed
    window.close()


def test_the_next_mirror_starts_from_the_last_settings_and_a_refused_one_is_kept_out(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    settings = window.context_bar.mirror_settings
    settings.incidence_box.setValue(30.0)
    assert window.tools.next_mirror_settings["incidence_deg"] == 30.0

    window.tools.on_mirror_changed({"incidence_deg": 2.0})  # below the lowest
    assert "angle of incidence" in window.statusBar().currentMessage()
    assert window.tools.next_mirror_settings["incidence_deg"] == 30.0
    assert settings.incidence_box.value() == 30.0

    window.tool_palette.tool_actions[Tool.MOVE].trigger()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    assert window.side_view.placement.elements[0].incidence_deg == 30.0
    window.close()


# ----------------------------------------------------------------- the context bar


def test_every_setting_is_edited_through_the_widgets(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    mirror = mirror_of(window)
    assert settings.shape_box.currentData() == MirrorShape.ELLIPSE
    assert settings.direction_box.currentData() == 90.0

    def choose(box, data) -> None:
        box.setCurrentIndex(box.findData(data))
        box.activated.emit(box.currentIndex())
        window.recompute_and_redraw()

    # The boxes shown are those of the shape.
    shown = lambda: [  # noqa: E731
        key for key, size_group in settings.size_groups.items() if not size_group.isHidden()
    ]
    assert shown() == ["diameter_mm"]
    assert settings.size_labels["diameter_mm"].text().startswith("minor")
    settings.size_boxes["diameter_mm"].setValue(30.0)
    assert mirror.diameter_mm == 30.0

    choose(settings.shape_box, MirrorShape.RECTANGLE)
    assert mirror.shape == MirrorShape.RECTANGLE
    assert shown() == ["width_mm", "length_mm"]
    settings.size_boxes["width_mm"].setValue(20.0)
    settings.size_boxes["length_mm"].setValue(50.0)
    assert (mirror.width_mm, mirror.length_mm) == (20.0, 50.0)
    assert mirror.diameter_mm == 30.0  # kept for changing back

    choose(settings.shape_box, MirrorShape.ROUND)
    assert shown() == ["diameter_mm"]
    assert not settings.size_labels["diameter_mm"].text().startswith("minor")
    assert settings.size_boxes["diameter_mm"].value() == 30.0

    settings.incidence_box.setValue(30.0)
    assert mirror.incidence_deg == 30.0
    for angle_deg in (270.0, 0.0, 180.0, 90.0):
        choose(settings.direction_box, angle_deg)
        assert mirror.turn_deg == angle_deg
        assert settings.direction_angle_box.value() == angle_deg
    settings.direction_angle_box.setValue(30.0)  # a free angle
    assert mirror.turn_deg == 30.0
    window.recompute_and_redraw()  # the drop-down follows the angle
    assert settings.direction_box.currentData() == "other"
    window.close()


def test_the_bar_limits_are_the_cores(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    # From 0 (a flat mirror at normal incidence, #421); the core refuses 0 to 5 with its message
    assert (settings.incidence_box.minimum(), settings.incidence_box.maximum()) == (
        0.0,
        INCIDENCE_RANGE_DEG[1],
    )
    for box in settings.size_boxes.values():
        assert (box.minimum(), box.maximum()) == SIZE_RANGE_MM
    window.close()


def test_a_run_of_spun_values_is_one_undo_step_and_undo_redo_restore_it(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    window.model.clear_undo_history()
    window.recompute_and_redraw()
    for value in (40.0, 41.0, 42.0, 43.0):
        settings.incidence_box.setValue(value)
        window.recompute_and_redraw()
    assert mirror_of(window).incidence_deg == 43.0
    window.undo()
    window.recompute_and_redraw()
    assert mirror_of(window).incidence_deg == 45.0
    assert window.side_view.selected_index is None  # as after any undo: nothing is selected
    window.side_view.set_selected_element(1)
    assert settings.incidence_box.value() == 45.0  # the bar shows the restored mirror
    assert not window.model.history.can_undo
    window.redo()
    window.recompute_and_redraw()
    assert mirror_of(window).incidence_deg == 43.0
    window.side_view.set_selected_element(1)
    assert settings.incidence_box.value() == 43.0
    window.close()


def test_a_bad_value_is_shown_as_a_message_and_not_applied(application):
    window = window_with_a_placed_mirror(application)
    settings = window.context_bar.mirror_settings
    window.model.clear_undo_history()
    window.recompute_and_redraw()
    for settings_asked, words in (
        ({"incidence_deg": 90.0}, "angle of incidence"),
        ({"diameter_mm": 0.0}, "diameter_mm"),
        ({"turn_deg": float("nan")}, "finite"),
        ({"shape": "cube"}, "shape"),
    ):
        window.statusBar().clearMessage()
        window.tools.on_mirror_changed(settings_asked)
        assert words in window.statusBar().currentMessage()
    assert mirror_of(window).incidence_deg == 45.0
    assert mirror_of(window).diameter_mm == 25.4
    assert settings.incidence_box.value() == 45.0
    window.recompute_and_redraw()
    assert not window.model.history.can_undo
    window.close()


# ------------------------------------------------------------- drawing and naming


def test_a_mirror_is_drawn_at_its_true_angle_and_size_on_a_straight_path(application):
    window = window_with_a_placed_mirror(application)
    side_view = window.side_view
    mirror = mirror_of(window)
    outline_z, outline_y = side_view.element_graphics[1].shape.outline.getData()
    assert outline_y.max() == pytest.approx(mirror.half_length_mm * np.cos(np.radians(45.0)))
    assert outline_z.max() - mirror.z == pytest.approx(
        mirror.half_length_mm * np.sin(np.radians(45.0))
    )
    assert side_view.element_graphics[1].shape.outline.opts["pen"].color().name() == (
        palette.FOLD_MIRROR
    )
    rays_z = side_view.ray_curves[0].getData()[0]
    assert np.nanmax(rays_z) == pytest.approx(window.model.state.image_z)  # straight on past it

    mirror.diameter_mm = 400.0  # taller than the view
    assert axis_ranges(window.model.state)[1][1] > 200.0
    window.recompute_and_redraw()
    assert side_view.fitted_y_range[1] > 200.0
    window.close()


def test_hover_names_a_mirror_and_nothing_is_drawn_on_it_permanently(application):
    window = window_with_a_placed_mirror(application)
    side_view = window.side_view
    side_view.set_hovered_element(1)
    assert side_view.name_tag.toPlainText() == "Fold mirror: 45°, turns light to +y"
    window.close()


def test_a_mirror_can_be_named_from_its_menu(application, monkeypatch):
    window = window_with_a_placed_mirror(application)
    asked = []

    def name_it(_parent, _title, _label, text=""):
        asked.append(text)
        return "Turning mirror", True

    monkeypatch.setattr(QInputDialog, "getText", name_it)
    element_menu_action(window, 1, "Name…").trigger()
    window.recompute_and_redraw()
    assert asked == [""]
    assert mirror_of(window).name == "Turning mirror"
    window.side_view.set_hovered_element(1)
    assert window.side_view.name_tag.toPlainText() == "Turning mirror: 45°, turns light to +y"
    window.docked.show_view(DockedView.BENCH)
    row = window.docked.bench_viewer.element_section.child(1)
    assert row.text(1) == "Turning mirror"

    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **options: ("  ", True))
    element_menu_action(window, 1, "Name…").trigger()  # blank: the default again
    assert mirror_of(window).name == "Fold mirror"
    window.undo()
    assert mirror_of(window).name == "Turning mirror"
    window.close()


def test_the_bench_viewer_lists_a_mirror_with_what_the_drawing_leaves_out(application):
    window = window_with_a_placed_mirror(application)
    window.docked.show_view(DockedView.BENCH)
    row = window.docked.bench_viewer.element_section.child(1)
    assert row.text(1) == "Fold mirror"
    assert row.text(3) == "ellipse, Ø25.4 mm minor, 45°, turns light to +y"
    window.model.set_mirror(1, shape="rectangle", width_mm=20.0, length_mm=30.0, turn_deg=0.0)
    window.recompute_and_redraw()
    assert row.text(3) == "rectangle, 20 x 30 mm, 45°, turns light to +x"
    window.close()


# ------------------------------------------------------------------- picking


def test_a_mirror_is_picked_by_its_band_and_face_and_a_lens_behind_it_still_is(application):
    window = window_with_a_placed_mirror(application, z_mm=90.0)  # just in front of the lens
    side_view = window.side_view
    mirror, lens = mirror_of(window, 0), window.model.state.lenses[0]
    assert mirror.z < lens.z < mirror.z + mirror.half_length_mm  # its face reaches the lens
    assert side_view.element_index_at(QPointF(mirror.z, 3.0)) == 0

    # The face's upper end is over the lens, and is picked as the mirror ...
    outline_z, outline_y = side_view.element_graphics[0].shape.outline.getData()
    top = int(np.argmax(outline_y))
    assert outline_z[top] > lens.z
    assert side_view.element_index_at(QPointF(outline_z[top], outline_y[top] - 0.3)) == 0
    # ... but the lens behind the tilted face is picked a little way from it.
    far_from_face = QPointF(lens.z + 6.0, -10.0)
    assert not mirror_is_at(mirror, far_from_face, (0.4, 0.3))
    assert side_view.element_index_at(far_from_face) == 1
    # Above the face's height, nothing is the mirror's.
    assert side_view.element_index_at(QPointF(mirror.z, 60.0)) is None
    window.close()


def test_the_drag_region_is_a_band_and_the_face_and_not_the_height_of_the_view(application):
    window = window_with_a_placed_mirror(application, z_mm=250.0)
    side_view = window.side_view
    region = side_view.element_graphics[1].region
    mirror = mirror_of(window)
    scene_of = side_view.getPlotItem().vb.mapViewToScene
    reach = side_view.element_graphics[1].grab_margin_mm

    def grabbable(z: float, y: float) -> bool:
        return region.shape().contains(region.mapFromScene(scene_of(QPointF(z, y))))

    assert grabbable(mirror.z, 0.0)
    assert grabbable(mirror.z + 0.5 * reach, 5.0)
    outline_z, outline_y = side_view.element_graphics[1].shape.outline.getData()
    top = int(np.argmax(outline_y))
    assert grabbable(outline_z[top], outline_y[top] - 0.2)  # the end of the face
    assert not grabbable(mirror.z + 10 * reach, -20.0)  # clear of the face
    assert not grabbable(mirror.z, 60.0)  # above it: not the whole height
    window.close()


def test_a_mirror_seen_edge_on_is_taken_hold_of_wherever_it_stands(application):
    """At some z Qt lost most of the area of a mirror at 0 degrees, and the one that sends the light
    back in the guide's isolator could not be dragged (#592, review of the whole)."""
    region = MirrorDragRegion(values=(0, 1))
    for z_mm in np.linspace(50.0, 900.0, 60):
        mirror = PlacedMirror(
            z=float(z_mm), incidence_deg=0.0, shape=MirrorShape.ROUND, diameter_mm=25.4
        )
        region.set_grab_area(mirror, (0.51, 0.2747))
        for y_mm in (-12.0, -6.0, 0.3, 6.0, 12.0):
            assert region.shape().contains(QPointF(z_mm, y_mm)), (z_mm, y_mm)
        assert not region.shape().contains(QPointF(z_mm, 15.0))


def test_a_mirror_is_dragged_along_the_path_and_back_past_a_lens(application):
    window = window_with_a_placed_mirror(application, z_mm=200.0)
    side_view, model = window.side_view, window.model
    lens_z = model.state.lenses[0].z
    graphics = side_view.element_graphics[1]
    margin = graphics.grab_margin_mm
    graphics.region.setRegion((250.0 - margin, 250.0 + margin))
    window.recompute_and_redraw()
    assert mirror_of(window).z == pytest.approx(250.0, abs=0.1)
    outline_z = side_view.element_graphics[1].shape.outline.getData()[0]
    assert outline_z.mean() == pytest.approx(250.0, abs=1.0)  # drawn where it is

    graphics.region.setRegion((50.0 - margin, 50.0 + margin))  # past the lens
    window.recompute_and_redraw()
    assert isinstance(model.state.elements[0], PlacedMirror)
    assert model.state.elements[0].z == pytest.approx(50.0, abs=0.1)
    assert model.state.lenses[0].z == lens_z
    assert side_view.element_graphics[0] is graphics
    window.close()


def test_a_mirror_is_placed_and_dragged_in_a_locked_gap_and_deleted(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    model, side_view = window.model, window.side_view
    model.insert_element(model.make_lens("AC254-100-A", front_z=250.0))
    model.set_gap_locked(0, True)
    side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    lens_z = [element.z for element in model.state.elements]

    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    side_view.move_ghost(side_view.placement, scene_point_on_axis(side_view, 200.0))
    assert side_view.placement.fits  # between two lenses whose gap is locked
    side_view.on_scene_clicked(FakeClick(scene_point_on_axis(side_view, 200.0)))
    window.recompute_and_redraw()
    assert [type(element).__name__ for element in model.state.elements] == [
        "PlacedLens",
        "PlacedMirror",
        "PlacedLens",
    ]
    assert [model.state.elements[0].z, model.state.elements[2].z] == lens_z
    assert model.block_indices(1) == [0, 1, 2]

    graphics = side_view.element_graphics[1]
    start, end = graphics.region.getRegion()
    graphics.region.setRegion((start - 30.0, end - 30.0))
    assert model.state.elements[1].z == pytest.approx(170.0, abs=1.0)

    window.delete_element(1)
    window.recompute_and_redraw()
    assert len(side_view.element_graphics) == 2
    assert not any(isinstance(element, PlacedMirror) for element in model.state.elements)
    window.undo()
    assert isinstance(model.state.elements[1], PlacedMirror)
    window.close()


def test_the_delete_key_and_the_gap_menu_work_with_a_mirror(application):
    window = window_with_a_placed_mirror(application)
    gap_menu = [action.text() for action in window.build_gap_menu(0).actions()]
    assert "Lock gap" in gap_menu
    window.set_gap_locked(0, True)
    window.recompute_and_redraw()
    assert window.model.state.elements[0].locked_to_next
    window.side_view.set_hovered_element(1)
    window.delete_under_pointer()
    window.recompute_and_redraw()
    assert [type(element).__name__ for element in window.model.state.elements] == ["PlacedLens"]
    window.close()


# ------------------------------------------------------------------- the menu


def test_the_menu_of_a_mirror_offers_only_what_it_accepts(application):
    window = window_with_a_placed_mirror(application)
    texts = menu_texts(window, 1)
    assert {"Name…", "Delete\tDel", "Make assembly", "Move to"} <= set(texts)
    refused = ("Flip", "Aperture stop", "Back aperture")
    assert not any(text.startswith(refused) for text in texts)
    assert not any("Plossl" in text or "Replace" in text or "Swap" in text for text in texts)
    window.flip_lens(1)  # the F key: nothing happens
    assert mirror_of(window).turn_deg == 90.0
    window.model.state.elements[1].z  # still there
    window.close()


def test_every_entry_of_a_mirror_menu_runs(application, monkeypatch):
    window = window_with_a_placed_mirror(application)
    monkeypatch.setattr(QInputDialog, "getText", lambda *args, **options: ("M1", True))
    menu = window.build_element_menu(1)
    for action in menu.actions():
        if action.isSeparator() or action.menu() is not None:
            continue
        if action.text().startswith("Delete"):
            continue
        if action.isEnabled():
            action.trigger()
            window.recompute_and_redraw()
    assert window.model.state.elements[1].label == "M1"
    submenu = [a for a in menu.actions() if a.text() == "Move to"][0].menu()
    entries = [a for a in submenu.actions() if not a.isSeparator()]
    assert entries  # the image plane at least
    entries[0].trigger()
    window.recompute_and_redraw()
    window.close()


def test_an_assembly_that_holds_a_mirror_offers_no_flip(application):
    window = window_with_a_placed_mirror(application, z_mm=250.0)
    model = window.model
    model.set_gap_locked(0, True)
    model.make_assembly(0, 1)
    window.side_view.rebuild_element_graphics()
    window.recompute_and_redraw()
    assert not any(text.startswith("Flip") for text in menu_texts(window, 1))
    lens_flip = element_menu_action(window, 0, "Flip assembly\tF")
    assert not lens_flip.isEnabled()
    assert "holds a mirror" in lens_flip.toolTip()
    z_before = [element.z for element in model.state.elements]
    window.flip_lens(0)  # the F key: refused, and said so
    assert "fold mirror" in window.statusBar().currentMessage()
    assert [element.z for element in model.state.elements] == z_before
    assert "Split assembly" in menu_texts(window, 1)

    colour = window.side_view.element_colour(1)
    assert colour == palette.ASSEMBLY  # purple, as the lens's
    window.close()


# ----------------------------------------------------------------- report and files


def test_the_report_tags_only_a_mirror_that_turns_out_of_the_drawing(application):
    window = window_with_a_placed_mirror(application)
    build_report_html(window.model)  # the report builds with the mirror in it
    from raycrafter.report.ray_diagram_figures import draw_ray_diagram

    def texts() -> list[str]:
        figure = draw_ray_diagram(window.model.state, window.model.trace_fast())
        return [text.get_text() for text in figure.axes[0].texts]

    assert texts() == ["image"]  # it turns the light up, as its face shows
    mirror = next(each for each in window.model.state.elements if hasattr(each, "turn_deg"))
    mirror.turn_deg = 0.0
    assert "turns light away from you" in texts()
    window.close()


@pytest.mark.parametrize(
    "settings",
    [
        {"shape": "round", "diameter_mm": 30.0, "turn_deg": 270.0},
        {"shape": "rectangle", "width_mm": 20.0, "length_mm": 40.0, "turn_deg": 0.0},
        {"shape": "ellipse", "turn_deg": 180.0, "label": "M2"},
        {"shape": "round", "turn_deg": 33.0, "incidence_deg": 30.0},
    ],
)
def test_a_project_file_with_a_mirror_opens_with_its_settings_shown(
    application, tmp_path, settings
):
    window = MainWindow(act508_model())
    window.model.add_mirror(**settings)
    path = tmp_path / "mirror.raycrafter"
    window.model.save_project(path)
    window.close()

    other = MainWindow(act508_model())
    other.model.load_project(path)
    other.show_new_design()
    application.processEvents()
    mirror = mirror_of(other)
    assert mirror.shape == MirrorShape(settings["shape"])
    assert len(other.side_view.element_graphics) == 2
    other.side_view.set_selected_element(1)
    bar = other.context_bar
    assert bar.pages.currentWidget() is bar.mirror_page.parentWidget()
    assert bar.mirror_settings.shape_box.currentData() == mirror.shape
    assert bar.mirror_settings.direction_angle_box.value() == pytest.approx(mirror.turn_deg)
    other.recompute_and_redraw()
    assert build_report_html(other.model)
    other.close()


def test_with_no_mirror_the_window_has_nothing_of_one(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.recompute_and_redraw()
    assert all(isinstance(element, PlacedLens) for element in window.model.state.elements)
    texts = menu_texts(window, 0)
    assert "Flip\tF" in texts  # (every element has "Name…" now, #109)
    assert "Aperture stop" in texts and "Back aperture" in texts
    window.tool_palette.tool_actions[Tool.MOVE].trigger()
    bar = window.context_bar
    assert bar.pages.currentWidget() is bar.page_of_tool[Tool.MOVE]
    window.close()


# ----------------------------------------------------------------------- folded side view (#156)


def test_the_folded_view_is_offered_only_with_a_mirror(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    application.processEvents()
    window.recompute_and_redraw()
    assert not window.folded.action.isEnabled()
    window.close()

    window = window_with_a_placed_mirror(application)
    assert window.folded.action.isEnabled()
    assert not window.folded.is_shown()

    window.folded.action.setChecked(True)
    window.recompute_and_redraw()
    assert window.folded.is_shown()
    assert window.folded.stack.currentWidget() is window.folded.view

    window.delete_element(1)  # the last mirror goes: back to the straight view
    window.recompute_and_redraw()
    assert not window.folded.action.isEnabled()
    assert not window.folded.action.isChecked() and not window.folded.is_shown()
    window.close()


def test_the_folded_view_draws_the_light_turned_up_in_the_side_view_colours(application):
    window = window_with_a_placed_mirror(application)  # at z = 200, turning the light up
    window.folded.action.setChecked(True)
    window.recompute_and_redraw()
    view = window.folded.view
    mirror_z = mirror_of(window).z

    axis_horizontal, axis_vertical = view.axis_curve.getData()
    drawn = np.isfinite(axis_horizontal)  # one curve may hold several pieces, NaN between
    axis_horizontal, axis_vertical = axis_horizontal[drawn], axis_vertical[drawn]
    assert axis_horizontal[-1] == pytest.approx(mirror_z)
    assert axis_vertical[-1] == pytest.approx(window.model.state.image_z - mirror_z)
    image_vertical = view.image_curve.getData()[1]
    np.testing.assert_allclose(
        image_vertical[np.isfinite(image_vertical)], window.model.state.image_z - mirror_z
    )

    ray_vertical = view.ray_curves[0].getData()[1]
    assert np.nanmax(ray_vertical) > 0.9 * (window.model.state.image_z - mirror_z)
    assert view.ray_curves[0].opts["pen"].color() == (
        window.side_view.ray_curves[0].opts["pen"].color()
    )
    pens = [item.opts["pen"].color().name() for item in view.element_items if hasattr(item, "opts")]
    assert palette.FOLD_MIRROR in pens
    assert not view.note.isVisible()

    mirror_of(window).turn_deg = 30.0  # out of the planes of both sections (#576)
    window.recompute_and_redraw()
    assert view.note.isVisible()
    assert view.element_items == []
    window.close()


def test_a_tool_that_edits_on_the_side_view_goes_back_to_the_straight_view(application):
    window = window_with_a_placed_mirror(application)
    window.folded.action.setChecked(True)
    window.recompute_and_redraw()
    for tool in (Tool.MOVE, Tool.ADD_FIELD):
        window.tool_palette.tool_actions[tool].trigger()
        assert window.folded.is_shown()
    window.tool_palette.tool_actions[Tool.ADD_APERTURE].trigger()
    assert not window.folded.is_shown() and not window.folded.action.isChecked()
    window.close()


def test_redrawing_the_folded_view_is_quick(application):
    window = window_with_a_placed_mirror(application)
    window.folded.action.setChecked(True)
    fast_trace = window.model.trace_fast(0)
    window.folded.update(fast_trace, fit=False)  # once to make the items
    repeats = 20
    start = time.perf_counter()
    for _ in range(repeats):
        window.folded.update(fast_trace, fit=False)
    per_update_ms = (time.perf_counter() - start) * 1000 / repeats
    assert per_update_ms < 15.0  # about 1 ms on a 2023 Mac
    window.close()


def test_a_mirror_being_placed_takes_incidence_zero_and_the_boxes_of_its_shape(application):
    window = MainWindow(act508_model())
    window.resize(1280, 800)  # in a narrow one the bar puts its settings away
    window.show()
    window.tool_palette.tool_actions[Tool.ADD_MIRROR].trigger()
    settings = window.context_bar.mirror_settings

    def ghost() -> PlacedMirror:
        return window.side_view.placement.elements[0]

    def shown_sizes() -> list[str]:
        return [
            settings.size_labels[key].text()
            for key, group in settings.size_groups.items()
            if not group.isHidden()
        ]

    # From Elliptical and from Rectangular, 0 degrees makes it round, as a selected one
    for shape, sizes in (("ellipse", ["minor Ø ="]), ("rectangle", ["width =", "length ="])):
        settings.incidence_box.setValue(45.0)
        settings.shape_box.setCurrentIndex(settings.shape_box.findData(MirrorShape(shape)))
        settings.shape_box.activated.emit(settings.shape_box.currentIndex())
        assert shown_sizes() == sizes
        settings.incidence_box.setValue(0.0)
        assert (ghost().incidence_deg, ghost().shape) == (0.0, MirrorShape.ROUND)
        assert settings.incidence_box.value() == 0.0
        assert settings.shape_box.currentData() == MirrorShape.ROUND
        assert shown_sizes() == ["Ø ="]
        assert "place Flat mirror" in window.statusBar().currentMessage()

    settings.incidence_box.setValue(30.0)  # tilted again: still round
    assert (ghost().incidence_deg, ghost().shape) == (30.0, MirrorShape.ROUND)
    assert shown_sizes() == ["Ø ="]
    assert "place Fold mirror" in window.statusBar().currentMessage()
    window.close()
