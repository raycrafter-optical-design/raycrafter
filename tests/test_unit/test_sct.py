"""The Schmidt-Cassegrain telescope instrument (#421): ``raycrafter.core.sct_design`` and
``raycrafter.core.sct``.

Physics, checked by RayCrafter's own trace (Optiland), not the designer's: the focal length,
the spacing, the secondary's radius and the back focus against the two-mirror formulae; the
secondary's size and the obstruction ratio; the corrector cancelling the mirrors' spherical
aberration, and a flat plate leaving the spheres' third-order value; the coma left in the
classic design against its third-order value; the two flat secondaries' focus and primary.
Third-order values come from ``mirror_seidel_sums``, Welford's surface sums for the two
spheres, written here apart from RayCrafter's own Seidel analysis.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import instruments, sct
from raycrafter.core.element_drawing import mirror_outline_mm, obstruction_lines_mm
from raycrafter.core.fold_mirrors import hole_radius_mm, is_mirror_hole
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective_design import D_LINE_NM
from raycrafter.core.scene import mirror_object
from raycrafter.core.sct_design import (
    ASPHERE,
    CONVEX,
    FLAT_PLATE,
    FLAT_SAME_PRIMARY,
    FLAT_SLOWER_PRIMARY,
    design_sct,
    two_mirror_layout,
)
from raycrafter.core.state import (
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)
from raycrafter.core.vignetting import compute_vignetting

SCT = sct.KIND.name
MM_PER_INCH = 25.4
D_8_INCH_MM = 8 * MM_PER_INCH


def bench(**inputs) -> Bench:
    """An empty bench with an SCT on it, its beam at the d line."""
    telescope = Bench(empty=True)
    telescope.add_instrument(SCT, **inputs)
    telescope.set_field_wavelengths([D_LINE_NM])
    return telescope


def default_design(**changes):
    """The design of the default inputs with these changes."""
    return sct.design(sct.KIND.checked_inputs(changes))


def mirror_seidel_sums(
    diameter_mm: float,
    primary_radius_mm: float,
    secondary_radius_mm: float,
    spacing_mm: float,
    stop_in_front_mm: float,
    angle_rad: float,
) -> tuple[float, float, float]:
    """(S_I, S_II, the marginal ray's slope at the image) of two spherical mirrors, the stop
    ``stop_in_front_mm`` in front of the primary (Welford, *Aberrations of Optical Systems*).

    Folded, with z along the light coming in and y up: a reflection is a refraction into index
    -n; slopes are dy/dz and curvatures 1/R with the centre towards +z. Each surface adds
    S_I = -A^2 h delta(u/n) and S_II = -A A' h delta(u/n), with A = n (h c + u) for the
    marginal ray (h, u) and A' the same for the chief ray. Radii as ``PlacedMirror``'s.
    """
    height, slope, index = 0.5 * diameter_mm, 0.0, 1.0
    chief_height, chief_slope = stop_in_front_mm * angle_rad, angle_rad
    sum_i = sum_ii = 0.0
    # The concave primary faces the light coming in (+z): its centre is towards -z. The convex
    # secondary faces the light going back (-z): its centre is also towards -z.
    for curvature, gap_mm in (
        (-1.0 / primary_radius_mm, spacing_mm),
        (1.0 / secondary_radius_mm, 0),
    ):
        refraction = index * (height * curvature + slope)
        chief_refraction = index * (chief_height * curvature + chief_slope)
        index_after = -index
        slope_after = (index * slope - height * curvature * (index_after - index)) / index_after
        chief_after = (
            index * chief_slope - chief_height * curvature * (index_after - index)
        ) / index_after
        change = slope_after / index_after - slope / index
        sum_i += -(refraction**2) * height * change
        sum_ii += -refraction * chief_refraction * height * change
        index, slope, chief_slope = index_after, slope_after, chief_after
        height -= gap_mm * slope  # from the primary back to the secondary: z falls by d
        chief_height -= gap_mm * chief_slope
    return sum_i, sum_ii, slope


# ------------------------------------------------------------------ the layout


@pytest.mark.parametrize(
    ("aperture_in", "primary_ratio", "focal_ratio", "back_focus_mm"),
    [(8, 2.0, 10.0, 150.0), (5, 2.5, 12.0, 100.0), (14, 2.0, 11.0, 200.0), (18, 1.8, 8.0, 250.0)],
)
def test_a_flat_plate_gives_the_two_mirror_formulae_exactly(
    aperture_in, primary_ratio, focal_ratio, back_focus_mm
):
    """A flat plate has no power, so the formulae hold: the paraxial focal length N D, the
    secondary d in front of the primary and of radius 2 p q / (q - p), the paraxial focus b
    behind the primary (RayCrafter's back focal length is from the secondary: d + b)."""
    diameter_mm = aperture_in * MM_PER_INCH
    primary_focal_mm = primary_ratio * diameter_mm
    magnification = focal_ratio / primary_ratio
    spacing_mm = (magnification * primary_focal_mm - back_focus_mm) / (magnification + 1)
    to_focus_mm = primary_focal_mm - spacing_mm
    image_mm = spacing_mm + back_focus_mm
    design = design_sct(
        diameter_mm, primary_ratio, focal_ratio, back_focus_mm, 0.0, FLAT_PLATE, CONVEX
    )
    assert design.spacing_mm == pytest.approx(spacing_mm)
    assert design.secondary_radius_mm == pytest.approx(
        -2 * to_focus_mm * image_mm / (image_mm - to_focus_mm)
    )
    telescope = bench(
        aperture_in=aperture_in,
        primary_ratio=primary_ratio,
        focal_ratio=focal_ratio,
        back_focus_mm=back_focus_mm,
        field_mm=0.0,
        corrector=FLAT_PLATE,
    )
    summary = telescope.summary()
    assert summary.effective_focal_length_mm == pytest.approx(focal_ratio * diameter_mm, rel=1e-6)
    assert summary.back_focal_length_mm == pytest.approx(image_mm, abs=1e-3)


def test_the_schmidt_corrector_keeps_the_focal_length_and_the_back_focus():
    """The plate's weak power is made up by the secondary and the spacing: f = N D still, and
    the image (the d line's best focus) b behind the primary."""
    telescope = bench()
    summary = telescope.summary()
    assert summary.effective_focal_length_mm == pytest.approx(10 * D_8_INCH_MM, rel=1e-5)
    assert summary.f_number == pytest.approx(10.0, rel=1e-5)
    design = default_design()
    assert design.back_focus_mm == pytest.approx(150.0, abs=0.01)
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {})
    primary, secondary = model.state.elements[3], model.state.elements[4]
    assert secondary.z - primary.z == pytest.approx(design.spacing_mm)
    # Unfolded, the image is d + b behind the secondary.
    assert model.state.image_z - secondary.z - design.spacing_mm == pytest.approx(150.0, abs=0.01)


def test_the_elements_are_corrector_shadow_holes_primary_and_secondary():
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {})
    corrector, shadow, hole, primary, secondary, back = model.state.elements
    assert isinstance(corrector, PlacedLens) and corrector.is_stop
    assert corrector.surfaces[0].material_after == "N-BK7"
    assert corrector.surfaces[1].aspheric_coefficients[0] == 0.0  # no r^2 term
    assert isinstance(shadow, PlacedObstruction) and shadow.vane_count == 0
    assert isinstance(primary, PlacedMirror) and primary.radius_mm > 0 and primary.conic == 0
    assert isinstance(secondary, PlacedMirror) and secondary.radius_mm < 0
    assert shadow.diameter_mm == pytest.approx(secondary.diameter_mm)
    assert isinstance(hole, PlacedObstruction) and isinstance(back, PlacedAperture)
    assert hole.diameter_mm == pytest.approx(back.diameter_mm)
    # The light crosses the primary again d behind the secondary, unfolded.
    assert back.z == pytest.approx(secondary.z + default_design().spacing_mm)


# ------------------------------------------------------------------ the secondary's size


def test_with_no_field_the_secondary_is_the_cone_of_light_on_the_axis():
    """The cone converging on the primary's focus is D p / f1 wide at the secondary (with a flat
    plate, a little less, the spheres' rim rays focusing short)."""
    layout = two_mirror_layout(D_8_INCH_MM, 2.0, 10.0, 150.0)
    cone_mm = (
        D_8_INCH_MM * layout.primary_focus_behind_secondary_mm / layout.primary_focal_length_mm
    )
    for corrector, tolerance in ((ASPHERE, 0.005), (FLAT_PLATE, 0.03)):
        design = default_design(field_mm=0.0, corrector=corrector)
        assert 2 * design.secondary_semi_aperture_mm == pytest.approx(cone_mm, rel=tolerance)
        assert design.obstruction_share == pytest.approx(cone_mm / D_8_INCH_MM, rel=tolerance)


def test_the_field_is_fully_lit_to_its_edge_and_no_further():
    """At the edge of the illuminated field only the secondary's shadow stops light, as on the
    axis (its share of the area); a little beyond it the mirrors start to cut the beam."""
    telescope = bench()
    design = default_design()
    edge_deg = math.degrees(math.atan(0.5 * design.field_diameter_mm / design.focal_length_mm))
    result = telescope.vignetting(max_angle_deg=1.5 * edge_deg, points=7)
    shadow_share = design.obstruction_share**2
    for angle_deg, transmitted in zip(result.angles_deg, result.transmitted, strict=True):
        if angle_deg <= edge_deg * 1.001:
            assert transmitted == pytest.approx(1 - shadow_share, abs=0.005)
    assert result.transmitted[-1] < 1 - shadow_share - 0.002


def test_a_wider_field_needs_a_larger_secondary():
    shares = [default_design(field_mm=field).obstruction_share for field in (0.0, 18.0, 40.0)]
    assert shares[0] < shares[1] < shares[2]
    shown = {result.name: result.value for result in sct.results(sct.KIND.default_inputs())}
    assert shown["obstruction_percent"] == pytest.approx(100 * shares[1])


# ------------------------------------------------------------------ aberrations


def test_the_corrector_cancels_the_spherical_aberration():
    """With the Schmidt plate, the Seidel S_I of the whole telescope is a tiny share of the
    mirrors', and the on-axis Strehl ratio at the d line is near 1."""
    telescope = bench()
    terms = telescope.seidel().terms
    mirrors_s1 = terms[2, 0] + terms[3, 0]
    assert abs(terms[:, 0].sum()) < 0.002 * abs(mirrors_s1)
    assert telescope.psf().strehl > 0.99


def test_a_flat_plate_leaves_the_spheres_third_order_spherical_aberration():
    design = default_design(corrector=FLAT_PLATE)
    expected_s1, _, _ = mirror_seidel_sums(
        design.diameter_mm,
        design.primary_radius_mm,
        design.secondary_radius_mm,
        design.spacing_mm,
        design.tube_length_mm,
        0.0,
    )
    terms = bench(corrector=FLAT_PLATE).seidel().terms
    assert terms[:, 0].sum() == pytest.approx(expected_s1, rel=1e-3)
    assert abs(terms[0, 0] + terms[1, 0]) < 1e-6 * expected_s1  # a plate in collimated light


def test_the_classic_design_keeps_its_coma():
    """A quarter of a degree off the axis: the coma of the real rays (the part of the tangential
    ray fan the same either side of the chief ray) against the third-order tangential coma of
    the two spheres, 3 S_II / (2 n' u'), the stop at the corrector. It is several times a
    paraboloid's of the same focal ratio, 3 theta f / (16 N^2), as is known of the classic SCT."""
    angle_deg = 0.25
    design = default_design()
    _, sum_ii, image_slope = mirror_seidel_sums(
        design.diameter_mm,
        design.primary_radius_mm,
        design.secondary_radius_mm,
        design.spacing_mm,
        design.tube_length_mm,
        math.radians(angle_deg),
    )
    third_order_mm = abs(3 * sum_ii / (2 * image_slope))
    telescope = bench()
    telescope.remove_fields([1])  # the edge field (#459): the Seidel sums are for one angle
    telescope.set_field(0, angle_deg=angle_deg)
    errors_mm = telescope.ray_fan().tangential_error
    coma_mm = np.nanmax(np.abs(0.5 * (errors_mm + errors_mm[::-1])))
    assert coma_mm == pytest.approx(third_order_mm, rel=0.12)
    terms = telescope.seidel().terms
    assert terms[2, 1] + terms[3, 1] == pytest.approx(sum_ii, rel=0.06)
    paraboloid_mm = 3 * math.radians(angle_deg) * design.focal_length_mm / (16 * 10.0**2)
    assert 3 < coma_mm / paraboloid_mm < 6


# ------------------------------------------------------------------ the flat secondaries


def test_a_flat_secondary_on_the_same_primary_focuses_inside_the_tube():
    """The issue's example: an 8 inch f/2 primary with the f/10 telescope's spacing; a flat
    secondary sends the primary's focus to p in front of itself, d - p (about 220 mm) in front
    of the primary, and the focal length is the primary's. It is built, with a warning."""
    layout = two_mirror_layout(D_8_INCH_MM, 2.0, 10.0, 150.0)
    design = default_design(secondary=FLAT_SAME_PRIMARY)
    assert design.focus_inside_tube
    assert -design.back_focus_mm == pytest.approx(
        layout.flat_focus_in_front_of_primary_mm, rel=0.015
    )
    assert -design.back_focus_mm == pytest.approx(220, abs=5)
    telescope = bench(secondary=FLAT_SAME_PRIMARY)
    assert telescope.summary().effective_focal_length_mm == pytest.approx(
        layout.primary_focal_length_mm, rel=0.01
    )
    shown = {
        result.name: result
        for result in sct.results(sct.KIND.checked_inputs({"secondary": FLAT_SAME_PRIMARY}))
    }
    assert shown["back_focus_mm"].warning
    assert "inside the tube" in shown["back_focus_mm"].text()


def test_a_flat_secondary_done_properly_needs_a_slower_primary_and_a_large_secondary():
    """The issue's example: the same tube (d) and back focus b need f1 = 2 d + b, about f/3.8,
    and the on-axis cone at the secondary is then about 60 % of D."""
    layout = two_mirror_layout(D_8_INCH_MM, 2.0, 10.0, 150.0)
    design = default_design(secondary=FLAT_SLOWER_PRIMARY, field_mm=0.0)
    slower_mm = 2 * layout.spacing_mm + 150.0
    assert design.primary_focal_ratio == pytest.approx(slower_mm / D_8_INCH_MM, rel=0.005)
    assert design.primary_focal_ratio == pytest.approx(3.8, abs=0.05)
    assert design.back_focus_mm == pytest.approx(150.0, abs=0.05)
    assert design.obstruction_share == pytest.approx(0.6, abs=0.02)
    assert bench(secondary=FLAT_SLOWER_PRIMARY).psf().strehl > 0.99
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {"secondary": FLAT_SLOWER_PRIMARY})
    secondary = model.state.elements[4]
    assert secondary.radius_mm is None and secondary.incidence_deg == 0.0


# ------------------------------------------------------------------ the primary's hole


@pytest.mark.parametrize(("field_mm", "back_focus_mm"), [(0.0, 150.0), (18.0, 150.0), (40.0, 80.0)])
def test_the_hole_is_as_wide_as_the_secondarys_shadow(field_mm, back_focus_mm):
    """Which passes the fully lit field: by hand, the light's edge runs straight from the
    secondary's rim (radius s) to the field's edge (h = half the field) at the focus, b behind
    the primary and d + b behind the secondary, so at the primary it is h + (s - h) b / (d + b)
    from the axis."""
    design = default_design(field_mm=field_mm, back_focus_mm=back_focus_mm)
    s, h = design.secondary_semi_aperture_mm, 0.5 * field_mm
    by_hand = h + (s - h) * design.back_focus_mm / design.image_distance_mm
    assert design.hole_semi_aperture_mm == s
    assert by_hand < s
    assert not design.hole_wider_than_secondary


def test_a_focus_inside_the_tube_has_no_hole():
    design = default_design(secondary=FLAT_SAME_PRIMARY)
    assert design.hole_semi_aperture_mm == 0.0
    assert len(design.elements()) == 4


def test_light_landing_on_the_hole_is_not_reflected():
    """A 5 inch with the widest field: the hole is wider than the secondary's shadow, so on the
    axis the primary loses the ring between the two, and the results warn."""
    inputs = {"aperture_in": 5.0, "field_mm": 46.0}
    design = default_design(**inputs)
    assert design.hole_wider_than_secondary
    lost = (design.hole_semi_aperture_mm / (0.5 * design.diameter_mm)) ** 2
    result = bench(**inputs).vignetting(max_angle_deg=0.01, points=2)
    assert result.transmitted[0] == pytest.approx(1 - lost, abs=0.005)
    shown = {each.name: each for each in sct.results(sct.KIND.checked_inputs(inputs))}
    assert shown["primary_hole_mm"].warning
    assert "wider than the secondary" in shown["primary_hole_mm"].text()


def test_the_return_beam_must_fit_through_the_hole():
    """With the aperture in the hole shut down, the fully lit field's light is cut."""
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {})
    open_share = compute_vignetting(model.state, 0.01, 2).transmitted[0]
    back = model.state.elements[-1]
    back.diameter_mm = 8.0  # the cone there is about 16 mm across
    assert compute_vignetting(model.state, 0.01, 2).transmitted[0] < open_share - 0.05


def test_the_mirror_is_drawn_with_its_hole():
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {})
    state = model.state
    hole, primary = state.elements[2], state.elements[3]
    radius = 0.5 * hole.diameter_mm
    assert hole_radius_mm(state, primary) == pytest.approx(radius)
    assert hole_radius_mm(state, state.elements[4]) == 0.0  # the secondary has none
    assert is_mirror_hole(state, hole) and not is_mirror_hole(state, state.elements[1])
    assert obstruction_lines_mm(state, hole).body is None
    _, outline_y = mirror_outline_mm(primary, radius)
    assert np.nanmin(np.abs(outline_y)) == pytest.approx(radius)
    mesh = mirror_object(primary, radius).meshes[0]
    assert np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 1]).min() == pytest.approx(radius)


# ------------------------------------------------------------------ the instrument


def test_a_rebuild_follows_each_input():
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {})
    for changes in ({"aperture_in": 11.0}, {"focal_ratio": 12.0}, {"back_focus_mm": 120.0}):
        model.set_instrument_inputs(0, changes)
        inputs = model.state.instruments[instruments.instrument_id(model.state, 0)].inputs
        design = sct.design(inputs)
        assert model.state.elements[3].radius_mm == pytest.approx(design.primary_radius_mm)
    shown = {result.name: result.value for result in instruments.instrument_results(model.state, 0)}
    assert shown["focal_length_mm"] == pytest.approx(11 * MM_PER_INCH * 12.0, rel=1e-4)
    assert shown["back_focus_mm"] == pytest.approx(120.0, abs=0.05)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"aperture_in": 20.0}, "Aperture must be from 5 to 18 in"),
        ({"focal_ratio": 4.0, "primary_ratio": 4.0}, "must be slower than the primary's"),
        ({"secondary": "concave"}, "Secondary must be one of"),
        (
            {"aperture_in": 5.0, "field_mm": 46.0, "secondary": FLAT_SLOWER_PRIMARY},
            "secondary would be 86 %",
        ),
    ],
)
def test_inputs_that_make_no_telescope_are_refused(changes, message):
    model = OpticalModel(empty=True)
    with pytest.raises(ValueError, match=message):
        model.add_instrument(SCT, changes)


def test_a_project_file_keeps_it(tmp_path):
    model = OpticalModel(empty=True)
    model.add_instrument(SCT, {"aperture_in": 11.0, "secondary": FLAT_SLOWER_PRIMARY})
    path = tmp_path / "sct.raycrafter"
    model.save_project(path)
    assert '"sct"' in json.dumps(json.loads(path.read_text()))
    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.elements[3].radius_mm == pytest.approx(model.state.elements[3].radius_mm)
    assert reopened.state.image_z == pytest.approx(model.state.image_z)


def test_the_summary_says_where_the_focus_is():
    text = sct.summary(sct.KIND.checked_inputs({"secondary": FLAT_SAME_PRIMARY}))
    assert "inside the tube" in text and "Focal length 406 mm" in text
    text = sct.summary(sct.KIND.default_inputs())
    assert "Focal length 2032 mm, f/10.00" in text and "150.0 mm behind the primary" in text
