"""Rays through focus (#82).

The physics check is axial colour: for an N-BK7 singlet with a narrow beam the best focus
moves between 486 and 656 nm by about f / V (V = 64.2), and for an achromat far less.
"""

import json
import math

import numpy as np
import pytest

from raycrafter import palette
from raycrafter.control.tools import DesignTools
from raycrafter.core import focal_rays
from raycrafter.core.focal_rays import FAN_RAYS, compute_focal_rays, focus_groups
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import focus_entry_labels, ray_line_segments
from raycrafter.core.state import BeamField
from tests.act508 import act508_bench, act508_model

N_BK7_ABBE_NUMBER = 64.17


def lens_with_colours(part_number: str, diameter_mm: float = 1.0) -> OpticalModel:
    """One lens and a narrow beam at 486, 588 and 656 nm, focused at 588 nm."""
    model = OpticalModel(empty=True)
    model.add_lens(part_number)
    model.state.fields = [
        BeamField(diameter_mm=diameter_mm, wavelength_nm=nm) for nm in (588.0, 486.0, 656.0)
    ]
    model.autofocus()
    return model


def foci(model: OpticalModel) -> dict[float, float]:
    result = compute_focal_rays(model.state)
    return {each.wavelength_nm: each.best_focus_mm for each in result.wavelengths}


def test_a_singlets_axial_colour_is_f_over_the_abbe_number():
    best = foci(lens_with_colours("LB1471"))  # N-BK7, f = 50 mm
    assert list(best) == [486.0, 588.0, 656.0]
    assert best[588.0] == pytest.approx(0.0, abs=1e-3)
    assert best[656.0] - best[486.0] == pytest.approx(50.0 / N_BK7_ABBE_NUMBER, rel=0.05)


def test_an_achromats_is_far_smaller():
    singlet = foci(lens_with_colours("LB1471"))
    achromat = foci(lens_with_colours("AC254-050-A"))
    assert abs(achromat[656.0] - achromat[486.0]) < 0.25 * (singlet[656.0] - singlet[486.0])


def test_the_view_covers_the_image_plane_and_every_focus_and_the_rays_are_straight():
    model = lens_with_colours("LB1471")
    result = compute_focal_rays(model.state)
    start, end = result.z_range_mm
    for rays in result.wavelengths:
        assert start < rays.best_focus_mm < end and start < 0.0 < end
        assert rays.start_y_um.size == rays.end_y_um.size == FAN_RAYS
    # At the image plane the extended lines are where the traced rays are.
    middle = result.wavelengths[1]  # 588 nm
    at_image = middle.start_y_um + (0.0 - start) / (end - start) * (
        middle.end_y_um - middle.start_y_um
    )
    edges = model.compute_ray_fan().tangential_error[[0, -1]]  # 588 nm is selected
    assert at_image[[0, -1]] == pytest.approx(edges * 1000.0, abs=1e-6)
    z, y = ray_line_segments(result.z_range_mm, middle)
    assert z.size == y.size == 3 * FAN_RAYS and np.isnan(y[2])


def test_a_slow_beam_is_shown_about_a_depth_of_focus_either_side():
    model = act508_model()  # a 10 mm beam into f = 200 mm: NA 0.025, depth of focus ~0.9 mm
    model.autofocus()
    start, end = compute_focal_rays(model.state).z_range_mm
    assert -1.2 < start < -0.8 and 0.8 < end < 1.2


def test_an_aberrated_caustic_is_shown_whole():
    # Strong spherical aberration: the 588 nm fan's rays cross over about 1 mm.
    model = lens_with_colours("LA1050-A", diameter_mm=20.0)
    start, end = compute_focal_rays(model.state).z_range_mm
    assert start < -0.5 and end > 1.0  # the old view, 3 depths of focus, was +-0.36 mm


def test_a_sharp_focus_still_leaves_room_to_drag_the_image_plane():
    model = lens_with_colours("AL5040-A", diameter_mm=10.0)  # depth of focus ~0.03 mm
    start, end = compute_focal_rays(model.state).z_range_mm
    assert start <= -focal_rays.SMALLEST_MARGIN_MM and end >= focal_rays.SMALLEST_MARGIN_MM


def test_the_view_never_reaches_back_past_the_last_lens():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(2.0, 50.0, 5.0))
    model.state.fields = [BeamField(diameter_mm=0.02)]  # a very deep focus, 2 mm behind
    model.state.image_z = 52.0
    assert compute_focal_rays(model.state).z_range_mm[0] == pytest.approx(-2.0)


def test_lateral_colour_shows_as_a_height_difference():
    model = lens_with_colours("LB1471")
    for light in model.state.fields:
        light.angle_deg = 5.0
    result = compute_focal_rays(model.state)
    start, end = result.z_range_mm
    share = -start / (end - start)
    centres = [
        each.start_y_um[FAN_RAYS // 2] * (1 - share) + each.end_y_um[FAN_RAYS // 2] * share
        for each in result.wavelengths
    ]
    assert centres[1] == pytest.approx(0.0, abs=1e-6)  # the selected wavelength's chief ray
    assert centres[0] * centres[2] < 0.0  # blue and red either side of it


def test_the_chosen_beam_is_traced_at_wavelengths_no_field_of_its_shape_has():
    model = act508_model()
    model.state.fields = [
        BeamField(wavelength_nm=555.0),
        BeamField(angle_deg=2.0, wavelength_nm=850.0),
    ]
    result = compute_focal_rays(model.state, 1)
    assert [each.wavelength_nm for each in result.wavelengths] == [555.0, 850.0]


def test_one_wavelength_is_drawn_in_the_fields_colour_and_several_by_wavelength():
    model = act508_model()
    model.state.fields = [BeamField(), BeamField(angle_deg=2.0)]
    model.set_field_colour(1, "#d90001")
    assert compute_focal_rays(model.state, 1).colours == ("#d90001",)

    model.state.fields[0].wavelength_nm = 850.0
    assert compute_focal_rays(model.state, 1).colours == tuple(
        palette.curve_colours([555.0, 850.0])
    )


@pytest.mark.parametrize(
    "spoil, reason",
    [
        (lambda model: model.delete_element(0), "No lens"),
        (lambda model: model.insert_element(model.make_aperture(50.0, 0.0)), "No light"),
    ],
)
def test_with_nothing_to_show_it_says_why(spoil, reason):
    model = act508_model()
    spoil(model)
    result = compute_focal_rays(model.state)
    assert reason in result.unavailable_reason and result.wavelengths == []


@pytest.mark.parametrize("focal_length_mm", [None, -50.0])
def test_collimated_or_virtual_light_has_no_real_focus(focal_length_mm):
    model = OpticalModel(empty=True)
    if focal_length_mm is None:  # a telescope
        model.insert_element(model.make_paraxial_lens(100.0, 50.0, 25.4))
        model.insert_element(model.make_paraxial_lens(50.0, 200.0, 25.4))
    else:
        model.insert_element(model.make_paraxial_lens(focal_length_mm, 50.0, 25.4))
    model.state.image_z = 300.0
    assert "No real focus" in compute_focal_rays(model.state).unavailable_reason


def test_fields_alike_but_for_wavelength_share_an_entry():
    model = act508_model()
    model.state.fields = [
        BeamField(),
        BeamField(wavelength_nm=486.0, colour="#000000"),
        BeamField(angle_deg=2.0),
        BeamField(angle_deg=2.0, diameter_mm=5.0),
        BeamField(angle_deg=2.01),
    ]
    groups = focus_groups(model.state)
    assert groups == [(0, 1), (2,), (3,), (4,)]
    assert focus_entry_labels(model.state, groups) == [
        "+0.0 deg",
        "+2.0 deg, Ø10 mm (field 2)",
        "+2.0 deg, Ø5 mm",
        "+2.0 deg, Ø10 mm (field 4)",
    ]


def test_scripts_and_agents():
    bench = act508_bench()
    bench.autofocus()
    assert not bench.rays_through_focus().unavailable_reason
    with pytest.raises((ValueError, IndexError)):
        bench.rays_through_focus(4)
    tools = DesignTools(lens_with_colours("LB1471"))
    output = tools.get_focal_rays()
    assert [each["wavelength_nm"] for each in output["wavelengths"]] == [486.0, 588.0, 656.0]
    assert output["wavelengths"][1]["best_focus_mm"] == pytest.approx(0.0, abs=1e-3)
    span = output["wavelengths"][1]["fan_y_range_at_image_plane_um"]
    assert span[0] == pytest.approx(-span[1], abs=1e-2) and math.isfinite(span[1])
    json.dumps(output, allow_nan=False)
