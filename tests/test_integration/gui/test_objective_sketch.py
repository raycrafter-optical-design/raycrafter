"""The diagram of a datasheet objective (#587): where its parts are for known objectives, what
stops the light in it, and that its labels are legible for the hard cases."""

import math
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QFontDatabase

from raycrafter.core.objective import AplanaticObjective, acceptance_share
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture
from raycrafter.gui import objective_sketch
from raycrafter.gui.objective_panel import medium_name
from raycrafter.gui.objective_sketch import (
    BEAM_BEYOND_PX,
    MIN_HEIGHT_PX,
    MIN_WIDTH_PX,
    PUPIL_DISTANCE,
    PUPIL_SIZE,
    WORKING_DISTANCE,
    ObjectiveSketch,
    field_curve,
    objective_drawing,
    tick_step,
)

AREA = QRectF(100.0, 20.0, 400.0, 300.0)
DRY = AplanaticObjective(9.0, 0.8, working_distance_mm=0.6)


def test_the_geometry_of_a_known_objective():
    """f 9 mm, NA 0.8 in air: a cone of asin(0.8) = 53.13 deg and a back aperture of 14.4 mm."""
    drawing = objective_drawing(DRY, AREA)
    scale = drawing.scale
    assert drawing.half_angle_deg == pytest.approx(53.130, abs=1e-3)
    assert 2.0 * drawing.pupil_half_px / scale == pytest.approx(14.4)
    assert (drawing.sphere_x - drawing.sample_x) / scale == pytest.approx(9.0)  # n f
    assert (drawing.pupil_x - drawing.sphere_x) / scale == pytest.approx(9.0)  # at f
    assert (drawing.front_x - drawing.sample_x) / scale == pytest.approx(0.6)
    assert drawing.not_to_scale == ()

    # The marginal ray leaves the axis at that angle, meets the sphere, and leaves parallel.
    marginal = min((ray for ray in drawing.rays if ray.passes), key=lambda ray: ray.points[1].y())
    start, on_sphere, end = marginal.points
    run, rise = on_sphere.x() - start.x(), start.y() - on_sphere.y()
    assert math.degrees(math.atan2(rise, run)) == pytest.approx(53.130, abs=1e-3)
    assert math.hypot(run, rise) / scale == pytest.approx(9.0)
    assert end.y() == on_sphere.y() and end.x() == drawing.pupil_x + BEAM_BEYOND_PX
    assert rise == pytest.approx(drawing.beam_half_px)


def test_immersion_widens_the_principal_sphere_to_n_f():
    drawing = objective_drawing(AplanaticObjective(9.0, 1.0, 1.333, 2.0), AREA)
    assert drawing.half_angle_deg == pytest.approx(math.degrees(math.asin(1.0 / 1.333)))
    assert (drawing.sphere_x - drawing.sample_x) / drawing.scale == pytest.approx(9.0 * 1.333)
    assert 2.0 * drawing.beam_half_px / drawing.scale == pytest.approx(18.0)


def test_a_small_back_aperture_stops_the_marginal_rays_there():
    drawing = objective_drawing(AplanaticObjective(9.0, 0.8, 1.0, 2.0, 8.0), AREA)
    assert drawing.accepted_sine == pytest.approx(4.0 / 9.0, abs=0.003)  # 8 mm / (2 f)
    stopped = [ray for ray in drawing.rays if not ray.passes]
    assert len(stopped) == 2 and all(ray.points[-1].x() == drawing.pupil_x for ray in stopped)


@pytest.mark.parametrize("diameter_mm", [0.5, 3.0, 10.0])
def test_the_beam_is_as_wide_as_a_small_back_aperture(diameter_mm):
    """Its width is written beside the aperture's, so it may not be a step of a scan too small."""
    objective = AplanaticObjective(9.0, 0.8, 1.0, 0.6, diameter_mm)
    beam_mm = (
        2.0 * objective.object_sphere_radius_mm * objective_drawing(objective, AREA).accepted_sine
    )
    assert beam_mm == pytest.approx(diameter_mm, rel=1e-5)


def test_a_small_front_aperture_stops_the_marginal_rays_there():
    objective = AplanaticObjective(9.0, 0.8, 1.0, 2.0, field_limit=FrontAperture(3.0, 2.0))
    drawing = objective_drawing(objective, AREA)
    place, half = drawing.front_aperture
    assert (place - drawing.sample_x) / drawing.scale == pytest.approx(2.0)
    assert half / drawing.scale == pytest.approx(1.5)
    assert drawing.accepted_sine == pytest.approx(0.6, abs=0.003)  # 1.5 mm at 2 mm: 3-4-5
    stopped = [ray for ray in drawing.rays if not ray.passes]
    assert len(stopped) == 2 and all(ray.points[-1].x() == place for ray in stopped)


def test_what_cannot_be_to_scale_is_named_and_still_in_order():
    far = objective_drawing(AplanaticObjective(9.0, 0.8, 1.0, 0.001, 200.0, 400.0), AREA)
    assert far.not_to_scale == (WORKING_DISTANCE, PUPIL_DISTANCE, PUPIL_SIZE)
    assert far.sample_x < far.front_x < far.sphere_x < far.pupil_x
    assert AREA.left() <= far.sample_x and far.pupil_x <= AREA.right()


@pytest.mark.parametrize(
    "limit", [FrontAperture(4.0, 2.0), FieldFalloff((0.0, 0.5, 1.0), (1.0, 0.6, 0.0))]
)
def test_the_light_collected_across_the_field_is_what_the_objective_accepts(limit):
    assert field_curve(DRY) is None  # no field limit, nothing to show
    objective = AplanaticObjective(9.0, 0.8, 1.0, 2.0, field_limit=limit)
    curve = field_curve(objective)
    exact = acceptance_share(objective, curve.heights_mm)
    np.testing.assert_allclose(curve.shares, exact, atol=0.02)
    assert curve.heights_mm[0] == 0.0 and curve.shares[-1] == pytest.approx(0.0, abs=0.01)
    assert np.diff(curve.shares).max() < 0.01  # it falls, but for the sampling of the cone
    half_mm = curve.half_light_mm
    assert acceptance_share(objective, [half_mm])[0] == pytest.approx(0.5, abs=0.02)


def test_the_field_curve_has_the_corners_and_the_end_of_a_table():
    table = FieldFalloff((0.0, 0.13, 1.0), (1.0, 0.9, 0.7))
    curve = field_curve(AplanaticObjective(9.0, 0.8, 1.0, 2.0, field_limit=table))
    assert 0.13 in curve.heights_mm
    assert curve.edge_mm == curve.half_light_mm == 1.0  # still 70 % there, then nothing
    dim = FrontAperture(0.5, 2.0)  # less than half of the cone, even from the axis
    curve = field_curve(AplanaticObjective(9.0, 0.8, 1.0, 2.0, field_limit=dim))
    assert curve.shares[0] < 0.5 and curve.half_light_mm is None


@pytest.mark.parametrize("size", [(465, 287), (561, 401)])
def test_the_field_plot_is_as_tall_for_a_small_field_as_for_a_large_one(application, size):
    sketch = ObjectiveSketch()
    sketch.resize(*size)
    heights_px = []
    for limit, edge in (
        (FrontAperture(4.54, 2.0), "4"),
        (FieldFalloff((0.0, 0.04), (1.0, 0.0)), "0.04"),
    ):
        sketch.show_objective(AplanaticObjective(9.0, 1.0, 1.333, 2.0, field_limit=limit), "Water")
        sketch.grab()
        plot = [(text, box) for text, box in sketch.labels if box.left() > size[0] - 145]
        boxes = dict(plot[:-5])  # its title, unit and heights; then come the shares and notes
        assert plot[-1][0] == "own scale"
        # 0 mm is on the section's axis, and the ticks are as far above it as below.
        axis_y = sketch.drawing.axis_y
        assert boxes["0"].center().y() == pytest.approx(axis_y, abs=1.0)
        above, below = boxes[edge].center().y(), boxes["\N{MINUS SIGN}" + edge].center().y()
        assert above + below == pytest.approx(2.0 * axis_y, abs=2.0)
        heights_px.append(axis_y - boxes["mm from the axis"].bottom())
    assert heights_px[0] == pytest.approx(heights_px[1]) and heights_px[0] > 55


@pytest.mark.parametrize("reach, step", [(4.54, 2.0), (1.0, 0.5), (0.6, 0.5), (3.0, 2.0), (59, 20)])
def test_an_axis_has_one_or_two_ticks_each_side(reach, step):
    assert tick_step(reach) == pytest.approx(step)
    assert 1 <= reach / step < 3


HARD_CASES = {
    "dry": DRY,
    "NA 0.95 in air": AplanaticObjective(4.0, 0.95, 1.0, 0.2),
    "NA 1.0 in water": AplanaticObjective(9.0, 1.0, 1.333, 2.0),
    "NA 1.4 in oil": AplanaticObjective(3.0, 1.4, 1.515, 0.13),
    "low NA, long working distance": AplanaticObjective(45.0, 0.13, 1.0, 40.0),
    "very low NA": AplanaticObjective(200.0, 0.02, 1.4, 100.0),
    "very short working distance": AplanaticObjective(9.0, 0.8, 1.0, 0.01),
    "working distance not stated": AplanaticObjective(9.0, 0.5),
    "back aperture far away": AplanaticObjective(9.0, 0.8, 1.0, 2.0, None, 200.0),
    "back aperture at the sphere": AplanaticObjective(9.0, 1.0, 1.333, 2.0, 60.0, 0.02),
    "wide back aperture": AplanaticObjective(9.0, 0.8, 1.0, 2.0, 60.0, 30.0),
    "narrow back aperture": AplanaticObjective(9.0, 0.8, 1.0, 2.0, 8.0),
    "front aperture": AplanaticObjective(9.0, 1.0, 1.333, 2.0, None, None, FrontAperture(3, 2)),
    "wide front aperture": AplanaticObjective(
        9.0, 0.8, 1.0, 0.6, None, 60.0, FrontAperture(300, 3)
    ),
    "nothing to scale": AplanaticObjective(
        9.0, 0.8, 1.0, 0.001, 200.0, 400.0, FrontAperture(300.0, 0.001)
    ),
    "fall-off": AplanaticObjective(
        9.0, 1.0, 1.333, 2.0, None, None, FieldFalloff((0.0, 0.3, 1.0), (1.0, 0.8, 0.0))
    ),
}


@pytest.fixture(params=["this computer's serif", "DejaVu Serif"])
def lettering(application, request, monkeypatch):
    """The diagram's font: this computer's, or a wide one, which Linux has where none of
    ``style.SERIF_FAMILIES`` is installed (the file is matplotlib's)."""
    if request.param != "DejaVu Serif":
        yield request.param
        return
    font_file = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSerif.ttf"
    font_id = QFontDatabase.addApplicationFont(str(font_file))
    assert QFontDatabase.applicationFontFamilies(font_id) == [request.param]
    monkeypatch.setattr(objective_sketch, "serif_family", lambda: request.param)
    yield request.param
    QFontDatabase.removeApplicationFont(font_id)


@pytest.mark.parametrize("name", HARD_CASES)
@pytest.mark.parametrize("size", [(MIN_WIDTH_PX, MIN_HEIGHT_PX), (480, 275), (640, 390)])
def test_no_label_is_cut_off_or_over_another(lettering, name, size):
    sketch = ObjectiveSketch()
    sketch.resize(*size)
    objective = HARD_CASES[name]
    sketch.show_objective(objective, medium_name(objective.object_index))
    sketch.grab()
    page = QRectF(sketch.rect())
    assert len(sketch.labels) >= 10
    for number, (text, box) in enumerate(sketch.labels):
        assert "…" not in text
        assert page.contains(box), text
        for other_text, other_box in sketch.labels[number + 1 :]:
            # Lines of text may touch; the letters are a little inside their boxes.
            overlap = box.adjusted(1, 2, -1, -2).intersects(other_box.adjusted(1, 2, -1, -2))
            assert not overlap, (text, other_text)
