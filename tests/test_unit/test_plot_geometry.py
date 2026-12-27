"""Tests of the side view's axis ranges (``raycrafter.core.plot_geometry.axis_ranges``)."""

import math

import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.element_drawing import (
    mirror_outline_mm,
    mirror_size_text,
    mirror_tag_text,
    mirror_text,
    mirror_turn_text,
    scanner_hover_text,
)
from raycrafter.core.plot_geometry import (
    DEFAULT_AXIS_Y_RANGE,
    DEFAULT_AXIS_Z_RANGE,
    IMAGE_EDGE_GAP_MM,
    axis_ranges,
)
from raycrafter.core.state import MirrorShape, OpticalState


def test_a_design_that_fits_gets_the_default_ranges():
    assert axis_ranges(OpticalModel().state) == (DEFAULT_AXIS_Z_RANGE, DEFAULT_AXIS_Y_RANGE)
    assert axis_ranges(OpticalState()) == (DEFAULT_AXIS_Z_RANGE, DEFAULT_AXIS_Y_RANGE)


def test_a_long_design_is_shown_up_to_beyond_its_image_plane():
    model = OpticalModel()
    model.insert_element(model.make_paraxial_lens(50.0, z=700.0))
    model.state.image_z = 760.0

    (z_min, z_max), y_range = axis_ranges(model.state)
    assert z_min == DEFAULT_AXIS_Z_RANGE[0]
    assert z_max - IMAGE_EDGE_GAP_MM > 760.0  # the image plane can still be dragged a little
    assert y_range == DEFAULT_AXIS_Y_RANGE


def test_a_tall_lens_widens_the_y_range():
    model = OpticalModel()
    model.state.elements[0].semi_aperture = 50.0
    _z_range, (y_min, y_max) = axis_ranges(model.state)
    assert y_max > 50.0 and y_min == pytest.approx(-y_max)


# ---------------------------------------------------------------- fold mirrors (#154)


def test_a_tall_or_far_reaching_mirror_widens_the_ranges():
    model = OpticalModel()
    model.insert_element(model.make_mirror(200.0, shape="round", diameter_mm=300.0))
    _z_range, (y_min, y_max) = axis_ranges(model.state)
    # turned up at 45 degrees, its face is 300 mm along the tilt and so 212 mm high
    assert y_max > 106.0 and y_min == pytest.approx(-y_max)

    model = OpticalModel()  # a face reaching past the image plane on its far side
    model.state.image_z = 440.0
    model.insert_element(model.make_mirror(430.0, shape="round", diameter_mm=100.0))
    (_z_min, z_max), _y_range = axis_ranges(model.state)
    assert z_max - IMAGE_EDGE_GAP_MM > 430.0 + 0.5 * 100.0 * math.sin(math.radians(45.0))


def test_the_mirror_outline_is_the_face_seen_from_the_side():
    mirror = OpticalModel().make_mirror(50.0, shape="round", diameter_mm=20.0, turn_deg=90.0)
    outline_z, outline_y = mirror_outline_mm(mirror)  # edge on: a line at 45 degrees
    assert outline_y.max() == pytest.approx(10.0 * math.cos(math.radians(45.0)))
    assert outline_z.max() - 50.0 == pytest.approx(10.0 * math.sin(math.radians(45.0)))

    mirror = OpticalModel().make_mirror(50.0, shape="round", diameter_mm=20.0, turn_deg=0.0)
    outline_z, outline_y = mirror_outline_mm(mirror)  # facing the viewer: height is the width
    assert outline_y.max() == pytest.approx(10.0)
    assert outline_z.max() - outline_z.min() == pytest.approx(20.0 * math.sin(math.radians(45.0)))


@pytest.mark.parametrize(
    ("turn_deg", "text"),
    [
        (90.0, "+y"),
        (270.0, "-y"),
        (0.0, "+x"),
        (180.0, "-x"),
        (-90.0, "-y"),
        (450.0, "+y"),
        (30.0, "30° from +x"),
    ],
)
def test_turn_directions_are_named_by_where_the_light_goes(turn_deg, text):
    assert mirror_turn_text(turn_deg) == text


def test_mirror_texts_say_it_is_drawn_unfolded():
    mirror = OpticalModel().make_mirror(50.0, turn_deg=0.0, incidence_deg=30.0)
    assert mirror_text(mirror) == "Fold mirror: 30°, turns light to +x"
    assert mirror_tag_text(mirror) == "fold, to +x"
    mirror.label = "M1"
    assert mirror_text(mirror).startswith("M1: ")
    sizes = {
        "round": "Ø25.4 mm",
        "ellipse": "Ø25.4 mm minor",
        "rectangle": "25.4 x 36 mm",
    }
    for shape, text in sizes.items():
        mirror.shape = MirrorShape(shape)
        assert mirror_size_text(mirror) == text


def test_a_scanner_is_named_by_its_part_and_the_axis_it_scans_in():
    model = OpticalModel()
    model.add_scanner("GVS002")
    mirror = next(
        element for element in model.state.elements if getattr(element, "scan", None) is not None
    )
    for turn_deg, text in [
        (90.0, "GVS002: scans in y"),
        (270.0, "GVS002: scans in y"),
        (0.0, "GVS002: scans in x"),
        (180.0, "GVS002: scans in x"),
        (30.0, "GVS002: scans at 30° from +x"),
    ]:
        mirror.turn_deg = turn_deg
        assert scanner_hover_text(mirror) == text


def test_a_closely_fitted_view_ends_just_beyond_the_image():
    """With little width (#227), the z axis ends just past the image, however short the design;
    the heights are as usual."""
    state = OpticalModel().state
    (z_min, z_max), y_range = axis_ranges(state, close_z=True)
    assert z_min == DEFAULT_AXIS_Z_RANGE[0]
    assert state.image_z + IMAGE_EDGE_GAP_MM < z_max < 1.1 * state.image_z
    assert y_range == axis_ranges(state)[1]


def test_the_field_of_view_fits_its_plot_and_titles_itself_in_one_line():
    """#345, Rob 261213: on a laptop the field of view's plot wasted a fifth of its height on
    margins, a drop-down and a second title line."""
    import numpy as np

    from raycrafter.core.distortion import compute_distortion
    from raycrafter.core.field_sweep import compute_footprint
    from raycrafter.core.plot_geometry import (
        field_of_view_heading,
        field_of_view_title,
        footprint_view_ranges_mm,
    )
    from raycrafter.core.state import BeamField

    model = OpticalModel()
    model.state.fields.append(BeamField(angle_deg=4.0))
    model.state.selected_field_index = 1
    footprint = compute_footprint(model.state)
    (_x_low, _x_high), (y_low, y_high) = footprint_view_ranges_mm(footprint, None)
    reach_y = np.nanmax(np.abs(footprint.grid_chief_ray_points[..., 1]))
    assert y_high - y_low < 2.2 * reach_y  # the margin is small

    rules = [compute_distortion(model.state, mapping=rule) for rule in ("f-tan", "f-theta")]
    title = field_of_view_title(footprint, rules)
    assert title.startswith("Distortion ") and "<br>" not in title and len(title) < 45
    assert title.count("%") == 2 and "f-tan θ" in title and title.endswith("f-θ")
    assert field_of_view_title(footprint, []) == ""
    # Its size stands beside the plot's name
    assert field_of_view_heading(footprint, rules).endswith(" mm, ±4°")


def test_a_scanners_tag_says_how_it_scans_not_fold():
    model = OpticalModel(empty=True)
    model.insert_scanner("GVS002", 50.0)
    fast, slow = model.state.elements
    assert mirror_tag_text(fast) == "GVS002: scans in x"
    assert mirror_tag_text(slow).startswith("GVS002: scans in ")
    assert "fold" not in mirror_tag_text(slow)
