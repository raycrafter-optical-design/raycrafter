"""GUI tests: the x-z view of benches with mirrors, scanners, obstructions, cage cubes and tilted
plates (#576).

The main check: a bench turned by a quarter turn about its axis shows in x-z, item by item, what
the bench as it was shows in y-z. Both are built separately through ``Bench``.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
from PyQt6.QtCore import QPointF

from raycrafter.api import Bench
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import save_project
from raycrafter.core.section_view import X_SECTION, Y_SECTION
from raycrafter.core.state import state_to_dict
from raycrafter.core.svg_export import save_svg
from raycrafter.gui.main_window import MainWindow

from .helpers import FakeClick, scene_point_on_axis


def model_of(bench: Bench) -> OpticalModel:
    assert bench._tools is not None
    return bench._tools.model


# Each bench below is made as it is, or turned (``turned``) by a quarter turn from +y towards +x:
# what was at y is then at x, and what was at x at -y.


def galvo_pair(turned: bool) -> OpticalModel:
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=4.0)
    bench.add_scanner("GVS002", z_mm=40.0, light_to="+x" if turned else "+y")
    bench.add_lens("AC254-050-A", front_z_mm=80.0)
    bench.set_image_z(133.0)
    return model_of(bench)


def folds(turned: bool) -> OpticalModel:
    """Two folds in one plane, seen by a beam that leans, with a tilted plate between them."""
    bench = Bench(empty=True)
    lean = {"angle_deg": 0.5, "angle_x_deg": 1.5} if not turned else {}
    if turned:
        lean = {"angle_deg": -1.5, "angle_x_deg": 0.5}
    bench.set_field(0, diameter_mm=8.0, **lean)
    bench.add_mirror(60.0, incidence_deg=45.0, turn_deg=0.0 if turned else 90.0)
    plate = bench.add_window(front_z_mm=110.0, diameter_mm=25.4, thickness_mm=3.0)
    bench.set_plate_tilt(plate.index, -30.0 if turned else 30.0, "y" if turned else "x")
    bench.add_mirror(160.0, incidence_deg=30.0, turn_deg=180.0 if turned else 270.0)
    bench.add_lens("AC254-050-A", front_z_mm=190.0)
    bench.set_image_z(240.0)
    return model_of(bench)


def plate_across(turned: bool) -> OpticalModel:
    """A plate tilted across the first view, so its rims show there."""
    bench = Bench(empty=True)
    plate = bench.add_window(front_z_mm=60.0, diameter_mm=25.4, thickness_mm=3.0)
    bench.set_plate_tilt(plate.index, 30.0, "x" if turned else "y")
    bench.set_image_z(150.0)
    return model_of(bench)


def obstructed(turned: bool) -> OpticalModel:
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=20.0)
    bench.add_lens("AC254-100-A", front_z_mm=30.0)
    sides = {"width_mm": 10.0, "height_mm": 6.0}
    place = {"centre_x_mm": 1.0, "centre_y_mm": 3.0, "vane_angle_deg": 20.0}
    if turned:
        sides = {"width_mm": 6.0, "height_mm": 10.0}
        place = {"centre_x_mm": 3.0, "centre_y_mm": -1.0, "vane_angle_deg": -70.0}
    bench.add_obstruction("rectangle", vane_count=3, vane_width_mm=1.0, **sides, **place)
    bench.set_image_z(120.0)
    return model_of(bench)


def return_mirror(turned: bool) -> OpticalModel:
    """Light sent back through a lens by a flat mirror tilted towards one side (#588)."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=5.0)
    bench.add_lens("AC254-100-A", front_z_mm=30.0)
    mirror = bench.add_mirror(60.0, incidence_deg=0.0)
    bench.set_mirror(mirror.index, tilt_deg=2.0, turn_deg=0.0 if turned else 90.0)
    bench.send_light_back(mirror.index)
    return model_of(bench)


def cube(turned: bool) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_instrument("cage_cube", {"roll": "0" if turned else "90"}, front_z=50.0)
    model.state.image_z = 200.0
    return model


BENCHES = [galvo_pair, folds, plate_across, obstructed, return_mirror, cube]


def shown(model: OpticalModel, application, section: str) -> MainWindow:
    window = MainWindow(model)
    window.show()
    application.processEvents()
    if window.side_view.section != section:
        window.side_view.section_switch.button.click()
    window.recompute_and_redraw()
    application.processEvents()
    assert window.side_view.section == section
    return window


def points_of(item) -> np.ndarray:
    """What a graphics item draws, as an (n, 2) array of the plot's mm."""
    if hasattr(item, "getData"):
        horizontal, vertical = item.getData()
        if horizontal is None:
            return np.empty((0, 2))
        return np.column_stack([horizontal, vertical]).astype(float)
    if hasattr(item, "polygon"):
        return np.array([(point.x(), point.y()) for point in item.polygon()])
    path = item.path()
    places = [path.elementAt(index) for index in range(path.elementCount())]
    return np.array([(place.x, place.y) for place in places]).reshape(-1, 2)


def same_shape(first: np.ndarray, second: np.ndarray) -> bool:
    """Whether two items draw the same: point by point, or as sets of points where an outline
    starts at another corner or runs the other way."""
    if first.shape != second.shape:
        return False
    if np.allclose(first, second, atol=1e-6, equal_nan=True):
        return True
    ordered = [
        points[np.lexsort(np.round(points, 5).T)]
        for points in (np.unique(np.round(each, 5), axis=0) for each in (first, second))
    ]
    return ordered[0].shape == ordered[1].shape and np.allclose(*ordered, atol=2e-5, equal_nan=True)


def straight_drawing(window: MainWindow) -> list[np.ndarray]:
    view = window.side_view
    items = [item for graphics in view.element_graphics for item in graphics.shape.items]
    items += [shape for shape in view.mirror.shapes if shape.isVisible()]
    return [points_of(item) for item in items if hasattr(item, "path") or hasattr(item, "getData")]


def rays_of(curves) -> list[np.ndarray]:
    return [points_of(curve) for curve in curves]


@pytest.mark.parametrize("make", BENCHES)
def test_a_bench_turned_by_90_degrees_shows_in_x_z_what_it_showed_in_y_z(application, make):
    first = shown(make(False), application, Y_SECTION)
    second = shown(make(True), application, X_SECTION)
    parts, turned_parts = straight_drawing(first), straight_drawing(second)
    assert len(parts) == len(turned_parts) > 0
    for part, turned_part in zip(parts, turned_parts):
        assert same_shape(part, turned_part)
    rays, turned_rays = (rays_of(window.side_view.ray_curves) for window in (first, second))
    assert len(rays) == len(turned_rays) > 0
    for ray, turned_ray in zip(rays, turned_rays):
        np.testing.assert_allclose(ray, turned_ray, atol=1e-6, equal_nan=True)
    assert first.side_view.fitted_y_range == pytest.approx(second.side_view.fitted_y_range)
    first.close()
    second.close()


@pytest.mark.parametrize("make", [folds, cube, return_mirror])
def test_a_bench_folded_to_the_side_is_drawn_folded_in_x_z(application, make):
    """The folded view of the bench turned by 90 degrees, in x-z, is that of the bench in y-z.
    (Where only x-z can be drawn the view goes there by itself, and back when unfolded.)"""
    windows = []
    for turned in (False, True):
        window = shown(make(turned), application, Y_SECTION)
        window.view_buttons.fold_button.click()
        if turned and make is return_mirror:  # no fold leaves either plane: both are drawn
            assert window.side_view.section == Y_SECTION
            window.side_view.section_switch.button.click()
        application.processEvents()
        window.recompute_and_redraw()
        assert not window.folded.view.note.isVisible()
        assert window.side_view.section == (X_SECTION if turned else Y_SECTION)
        windows.append(window)
    views = [window.folded.view for window in windows]
    for ray, turned_ray in zip(*(rays_of(view.ray_curves) for view in views), strict=True):
        np.testing.assert_allclose(ray, turned_ray, atol=1e-6, equal_nan=True)
    drawn = [
        [points_of(item) for item in view.element_items if hasattr(item, "getData")]
        for view in views
    ]
    assert len(drawn[0]) == len(drawn[1]) > 0
    for part, turned_part in zip(*drawn):
        assert same_shape(part, turned_part)
    if make is not return_mirror:
        pill = windows[1].side_view.section_switch.button
        assert not pill.isEnabled() and pill.toolTip() == "Folds out of y/z"
        windows[1].view_buttons.fold_button.click()  # straight again: as it was before
        assert windows[1].side_view.section == Y_SECTION and pill.isEnabled()
    for window in windows:
        window.close()


def test_a_fold_out_of_both_planes_stays_undrawn_when_folded(application):
    bench = Bench(empty=True)
    bench.add_mirror(60.0, incidence_deg=45.0, turn_deg=30.0)
    window = shown(model_of(bench), application, Y_SECTION)
    window.view_buttons.fold_button.click()
    window.recompute_and_redraw()
    pill = window.side_view.section_switch.button
    assert window.folded.view.note.isVisible()
    assert not pill.isEnabled() and pill.toolTip() == "Folds out of x/z"
    window.close()


@pytest.mark.parametrize("make", BENCHES)
def test_switching_the_view_changes_no_number_and_no_file(application, tmp_path, make):
    window = shown(make(False), application, Y_SECTION)
    model, view = window.model, window.side_view
    model.state.selected_field_index = 0

    def written(name: str) -> tuple[dict, bytes, bytes]:
        """The design, its saved file and its SVG drawing."""
        save_project(model.state, tmp_path / f"{name}.raycrafter")
        save_svg(model.state, tmp_path / f"{name}.svg")
        return (
            copy.deepcopy(state_to_dict(model.state)),
            (tmp_path / f"{name}.raycrafter").read_bytes(),
            (tmp_path / f"{name}.svg").read_bytes(),
        )

    before = written("before")
    in_y = window.drawn_traces[0]
    view.section_switch.button.click()
    window.recompute_and_redraw()
    assert view.section == X_SECTION
    in_x = window.drawn_traces[0]
    for spot, spot_x in zip(in_y.spots, in_x.spots, strict=True):
        for name, value in vars(spot).items():
            np.testing.assert_equal(vars(spot_x)[name], value, err_msg=name)
    assert in_x.summary == in_y.summary
    np.testing.assert_array_equal(in_x.chief_ray_image_points, in_y.chief_ray_image_points)
    assert in_x.aperture_open_diameters_mm == in_y.aperture_open_diameters_mm
    after = written("after")
    assert after[0] == before[0] and after[2] == before[2]
    # The file is the same but for the time it was saved at, if it has one
    lines = [content.decode("utf-8").splitlines() for content in (before[1], after[1])]
    changed = [pair for pair in zip(*lines, strict=True) if pair[0] != pair[1]]
    assert all("saved" in line or "time" in line for pair in changed for line in pair)
    window.close()


def test_what_the_stop_sets_is_the_same_in_both_views(application):
    """The beam's width a filled stop sets is read from a fan along y, also in the x-z view,
    whose own fan runs along x (it read 0 mm there)."""
    bench = Bench(empty=True)
    lens = bench.add_lens("AC254-100-A", front_z_mm=30.0)
    aperture = bench.add_aperture(60.0, 8.0)
    bench.set_stop(aperture.index)
    bench.set_fields_fill_stop(True)
    model = model_of(bench)
    along_y, along_x = (model.trace_fast(fan_along=axis) for axis in ("y", "x"))
    assert lens.index == 0 and along_y.stop_values[0].diameter_mm > 5.0
    assert along_x.stop_values[0].diameter_mm == pytest.approx(along_y.stop_values[0].diameter_mm)
    assert along_x.stop_values[0].offset_mm == pytest.approx(
        along_y.stop_values[0].offset_mm, abs=1e-9
    )


def test_a_scanner_swings_only_in_the_view_it_scans_in(application):
    """GVS002 with its first mirror scanning in x: from above, that one's face tilts and swings;
    the other's, which scans in y, is seen lying symmetrically about the axis at each end."""
    window = shown(galvo_pair(True), application, X_SECTION)
    swings = [points_of(shape) for shape in window.side_view.mirror.shapes if shape.isVisible()]
    assert len(swings) == 4

    def lean_deg(points: np.ndarray) -> float:
        """The angle of the face's longer direction from the axis across, 0 if it is symmetric."""
        away = points[:-1] - points[:-1].mean(axis=0)
        return float(
            np.degrees(np.arctan2((away[:, 0] * away[:, 1]).sum(), (away[:, 1] ** 2).sum()))
        )

    first_low, first_high, second_low, second_high = (lean_deg(points) for points in swings)
    # Half the optical angle of 5 degrees to each side of 45
    assert sorted(abs(angle) for angle in (first_low, first_high)) == pytest.approx([42.5, 47.5])
    assert (second_low, second_high) == pytest.approx((0.0, 0.0), abs=2.0)
    tag_index = 0
    window.side_view.set_hovered_element(tag_index)
    assert window.side_view.name_tag.toPlainText() == "GVS002: scans in x"
    window.close()


def test_the_image_line_is_thick_where_the_image_is_flat_in_the_view(application):
    """An image curved in y only: a thin line beside its curve in y-z, the plain line in x-z."""
    model = folds(False)
    model.state.image_tangential_radius_mm = -60.0
    model.state.image_sagittal_radius_mm = float("inf")
    window = shown(model, application, Y_SECTION)
    view = window.side_view
    for section, width_px in ((Y_SECTION, 1), (X_SECTION, 3), (Y_SECTION, 1)):
        if view.section != section:
            view.section_switch.button.click()
        assert view.section == section and view.image_line.pen.width() == width_px
    window.close()


# ------------------------------------------------------------------ editing in the x-z view


def test_a_mirror_is_picked_and_dragged_by_its_face_as_drawn_from_above(application):
    window = shown(folds(True), application, X_SECTION)
    view = window.side_view
    mirror = view.model.state.elements[0]
    outline = points_of(view.element_graphics[0].shape.outline)
    tip = outline[np.argmax(outline[:, 1])]
    end = 0.9 * tip + 0.1 * np.array([mirror.z, 0.0])  # near a tip of the leaning face
    assert abs(end[0] - mirror.z) > 5.0
    assert view.element_index_at(QPointF(*end)) == 0
    graphics = view.element_graphics[0]
    assert graphics.region.shape().contains(QPointF(*end))
    low, high = graphics.region.getRegion()
    graphics.region.setRegion((low - 7.0, high - 7.0))
    view.on_element_drag_finished()
    window.recompute_and_redraw()
    assert mirror.z == pytest.approx(53.0, abs=0.01) and mirror.turn_deg == 0.0
    assert points_of(graphics.shape.outline)[:, 0].mean() == pytest.approx(53.0, abs=0.5)
    window.close()


def test_a_part_is_placed_from_above_as_its_ghost_shows(application):
    window = shown(folds(True), application, X_SECTION)
    view = window.side_view
    count = len(view.model.state.elements)
    view.start_placement([make_mirror(0.0, turn_deg=0.0)])
    view.move_ghost(view.placement, scene_point_on_axis(view, 30.0))
    ghost = points_of(view.placement.ghosts[0].outline)
    view.on_scene_clicked(FakeClick(scene_point_on_axis(view, 30.0)))
    window.recompute_and_redraw()
    assert len(view.model.state.elements) == count + 1
    placed = view.model.state.elements[0]
    assert placed.turn_deg == 0.0  # as it was made, not as it is drawn
    np.testing.assert_allclose(points_of(view.element_graphics[0].shape.outline), ghost, atol=1e-9)
    view.set_hovered_element(0)
    assert "turns light to +x" in view.name_tag.toPlainText()
    window.close()


def test_a_design_that_scans_only_in_x_opens_from_above(application, tmp_path):
    """Opening turns the view, and back for the next design; an edit or the user's own choice of
    section is left alone."""
    paths = {}
    for name, light_to in (("x", "+x"), ("y", "+y")):
        bench = Bench(empty=True)
        bench.add_scanner("QS7X-AG", z_mm=40.0, light_to=light_to)
        paths[name] = tmp_path / f"{name}.raycrafter"
        save_project(model_of(bench).state, paths[name])
    window = MainWindow()
    window.show()
    switch = window.side_view.section_switch
    window.files._load_project(str(paths["x"]))
    assert window.side_view.section == X_SECTION and switch.button.text() == "x/z"
    window.files._load_project(str(paths["y"]))
    assert window.side_view.section == Y_SECTION

    window.model.set_mirror(0, turn_deg=0.0)  # an edit: it scans in x now
    window.request_update()
    assert window.side_view.section == Y_SECTION

    switch.toggle()  # the user's choice stays for the next design
    window.files._load_project(str(paths["y"]))
    assert window.side_view.section == X_SECTION
    window.close()
