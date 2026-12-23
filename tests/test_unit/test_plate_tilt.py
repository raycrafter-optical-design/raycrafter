"""Flat plates tilted on the bench (#425): traced tilted, about their centres.

Checked against the physics: the sideways shift of a ray (``zmx_plate.plate_shift_mm``) and
the separation of the tangential and sagittal foci of a converging beam (Coddington's equations,
``zmx_plate.astigmatism_waves``, itself checked against Optiland's trace of Zemax's own tilted
plate in ``test_zmx_plate``).
"""

import math

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core import field_launch
from raycrafter.core.analysis import trace_fast
from raycrafter.core.focusing import source_image_z
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.overlays import compute_annotations, exit_pupil_distance_mm
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.plate_tilt import (
    MAX_PLATE_TILT_DEG,
    optiland_angles,
    rotation_xy,
    set_plate_tilt,
    tilt_problem,
    total_tilt_deg,
)
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import BeamField, ObjectPoint
from raycrafter.core.zmx_plate import ZmxTiltedPlate, astigmatism_waves, plate_shift_mm

THICKNESS_MM = 1.1
WAVELENGTH_NM = 920.0
LENS_Z = 100.0
PLATE_Z = 120.0
FOCAL_LENGTH_MM = 50.0


def bench(lens: bool = True, beam_diameter_mm: float = 0.5) -> OpticalModel:
    """A beam focused by an ideal lens (or collimated, without it) through an N-BK7 plate."""
    model = OpticalModel(empty=True)
    if lens:
        model.insert_element(model.make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z, 10.0))
    model.insert_element(
        model.make_window(diameter_mm=25.0, thickness_mm=THICKNESS_MM, material="N-BK7", z=PLATE_Z)
    )
    model.state.fields = [BeamField(diameter_mm=beam_diameter_mm, wavelength_nm=WAVELENGTH_NM)]
    model.state.image_z = LENS_Z + FOCAL_LENGTH_MM + 5.0
    return model


def plate_index(model: OpticalModel) -> int:
    return len(model.state.elements) - 1


def rays_at_image(model: OpticalModel, pupil_x, pupil_y) -> dict[str, np.ndarray]:
    """Where the rays through these pupil points reach the image plane, and their directions."""
    state = model.state
    optic = build_optic(state)
    rays = launch_rays(state, state.fields[0], optic, np.asarray(pupil_x), np.asarray(pupil_y))
    trace_rays(optic, rays)
    return {name: np.asarray(getattr(optic.surfaces, name))[-1] for name in "xyzLMN"}


def glass_index(model: OpticalModel) -> float:
    optic = build_optic(model.state)
    first, _last = model.state.surface_range(plate_index(model))
    material = optic.surfaces.surfaces[first].material_post
    return float(np.ravel(material.n(WAVELENGTH_NM / 1000.0))[0])


def focus_separation_mm(model: OpticalModel, tangential_in_y: bool = True) -> float:
    """How far behind the sagittal focus the tangential one is, along the chief ray (mm)."""
    rays = rays_at_image(model, [0.0, 0.0, 0.0, 1.0, -1.0], [0.0, 1.0, -1.0, 0.0, 0.0])

    def focus(rows: list[int], along: str, slope: str) -> float:
        # Where each marginal ray crosses the chief ray's line in its own section.
        chief = rays[along][0]
        return float(
            np.mean(
                [(chief - rays[along][row]) / (rays[slope][row] / rays["N"][row]) for row in rows]
            )
        )

    in_y, in_x = focus([1, 2], "y", "M"), focus([3, 4], "x", "L")
    return in_y - in_x if tangential_in_y else in_x - in_y


# ---------------------------------------------------------------------------------- physics


@pytest.mark.parametrize("tilt_deg", [45.0, -30.0, 10.0])
def test_a_collimated_beam_is_shifted_by_the_plate_and_keeps_its_direction(tilt_deg):
    model = bench(lens=False)
    set_plate_tilt(model.state, 0, tilt_deg, 0.0)
    rays = rays_at_image(model, [0.0], [0.0])
    expected = plate_shift_mm(THICKNESS_MM, tilt_deg, glass_index(model))
    # Turned by the right-hand rule about x, the plate's normal leans towards -y for a positive
    # tilt; the ray, bent towards the normal inside, comes out on the -y side.
    assert rays["y"][0] == pytest.approx(-math.copysign(expected, tilt_deg), abs=1e-6)
    assert rays["x"][0] == pytest.approx(0.0, abs=1e-9)
    assert rays["M"][0] == pytest.approx(0.0, abs=1e-9)  # a plate turns no ray


def test_a_tilt_about_y_shifts_the_beam_in_x():
    model = bench(lens=False)
    set_plate_tilt(model.state, 0, 0.0, 45.0)
    rays = rays_at_image(model, [0.0], [0.0])
    expected = plate_shift_mm(THICKNESS_MM, 45.0, glass_index(model))
    assert abs(rays["x"][0]) == pytest.approx(expected, abs=1e-6)
    assert rays["y"][0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("tilt_deg", [45.0, 20.0])
def test_a_converging_beam_gets_the_astigmatism_of_the_formula(tilt_deg):
    model = bench()
    set_plate_tilt(model.state, plate_index(model), tilt_deg, 0.0)
    plate = ZmxTiltedPlate(0, 0, "x", tilt_deg, 0.0, THICKNESS_MM)
    # ``astigmatism_waves`` with a marginal angle of 1 rad gives the separation A / (4 sqrt 6 lambda).
    formula_mm = astigmatism_waves(plate, glass_index(model), tilt_deg, 1.0, WAVELENGTH_NM) * (
        WAVELENGTH_NM * 1e-6 * 4.0 * math.sqrt(6.0)
    )
    assert focus_separation_mm(model) == pytest.approx(formula_mm, rel=0.01)


def test_tilted_about_y_the_astigmatism_turns_with_it():
    about_x, about_y = bench(), bench()
    set_plate_tilt(about_x.state, plate_index(about_x), 45.0, 0.0)
    set_plate_tilt(about_y.state, plate_index(about_y), 0.0, 45.0)
    assert focus_separation_mm(about_y, tangential_in_y=False) == pytest.approx(
        focus_separation_mm(about_x), rel=1e-6
    )


def test_an_untilted_plate_adds_no_astigmatism_and_a_plate_set_straight_is_as_before():
    never = bench()
    straightened = bench()
    set_plate_tilt(straightened.state, plate_index(straightened), 45.0, 0.0)
    set_plate_tilt(straightened.state, plate_index(straightened), 0.0, 0.0)
    assert focus_separation_mm(never) == pytest.approx(0.0, abs=1e-9)
    pupil = ([0.0, 1.0, 0.3], [0.0, 0.0, -0.7])
    before, after = rays_at_image(never, *pupil), rays_at_image(straightened, *pupil)
    for name in "xyzLMN":
        assert after[name] == pytest.approx(before[name], abs=1e-12)


# ------------------------------------------------------------ the plate turns about its centre


def test_the_plate_turns_about_its_centre_and_the_parts_behind_stay_on_the_axis():
    model = bench()
    index = plate_index(model)
    set_plate_tilt(model.state, index, 45.0, 0.0)
    optic = build_optic(model.state)
    first, last = model.state.surface_range(index)
    surfaces = optic.surfaces.surfaces
    front, back = surfaces[first].geometry.cs, surfaces[last].geometry.cs
    # The centre is where the untilted plate's was; the faces lie T/2 either side along the
    # turned normal, (0, -sin, cos) for a turn about x.
    half = THICKNESS_MM / 2.0 * math.sqrt(0.5)
    assert float(front.y) == pytest.approx(half, abs=1e-12)
    assert float(back.y) == pytest.approx(-half, abs=1e-12)
    centre_z = 0.5 * (float(front.z) + float(back.z))
    assert float(back.z) - float(front.z) == pytest.approx(2.0 * half, abs=1e-12)
    assert float(front.rx) == pytest.approx(math.radians(45.0)) == float(back.rx)
    image = surfaces[-1].geometry.cs
    assert float(image.x) == float(image.y) == 0.0  # what is behind stays on the axis
    assert float(image.z) - centre_z == pytest.approx(
        model.state.image_z - (PLATE_Z + THICKNESS_MM / 2.0), abs=1e-12
    )


def test_a_tilted_first_plate_leaves_optilands_z_anchored_where_the_bench_has_it():
    # Optiland's z is anchored on the first surface; tilting the first element moves its front
    # vertex along the axis by T (1 - cos) / 2, which must not move the source with it.
    model = bench(lens=False)
    model.state.fields = [ObjectPoint(height_y_mm=0.0, numerical_aperture=0.05)]
    model.state.source_z = PLATE_Z - 30.0
    set_plate_tilt(model.state, 0, 45.0, 0.0)
    optic = build_optic(model.state)
    image_local_z = float(optic.surfaces.surfaces[-1].geometry.cs.z)
    assert field_launch.local_z(model.state, optic, model.state.image_z) == pytest.approx(
        image_local_z, abs=1e-12
    )


# ------------------------------------------------------------------------------------ rules


def test_only_a_flat_plate_can_be_tilted_about_one_axis_and_by_at_most_the_limit():
    model = bench()
    lens, plate = model.state.elements
    assert "Only a flat plate" in tilt_problem(lens, 10.0, 0.0)
    assert tilt_problem(lens, 0.0, 0.0) == ""  # straight is always fine
    assert tilt_problem(plate, 45.0, 0.0) == ""
    assert "at most" in tilt_problem(plate, MAX_PLATE_TILT_DEG + 1.0, 0.0)
    assert tilt_problem(plate, 0.0, -MAX_PLATE_TILT_DEG) == ""
    assert "not both" in tilt_problem(plate, 10.0, 5.0)
    assert "finite" in tilt_problem(plate, math.nan, 0.0)
    with pytest.raises(ValueError, match="Only a flat plate"):
        set_plate_tilt(model.state, 0, 5.0, 0.0)
    assert lens.tilt_x_deg == 0.0


def test_the_total_tilt_combines_both_turns():
    assert total_tilt_deg(30.0, 0.0) == pytest.approx(30.0)
    assert total_tilt_deg(0.0, -30.0) == pytest.approx(30.0)
    # The normal (sin b cos a, -sin a, cos a cos b): its angle to z from cos a cos b.
    assert total_tilt_deg(30.0, 40.0) == pytest.approx(
        math.degrees(math.acos(math.cos(math.radians(30.0)) * math.cos(math.radians(40.0))))
    )


# --------------------------------------------------------------- with a tolerance analysis


def test_a_tolerance_tilt_of_a_tilted_plate_adds_to_its_tilt():
    model = bench()
    index = plate_index(model)
    set_plate_tilt(model.state, index, 45.0, 0.0)
    shaken = perturbed(model.state, {index: ElementErrors(tilt_x_deg=0.5)})
    optic = build_optic(shaken)
    first, last = shaken.surface_range(index)
    for number in (first, last):
        assert float(optic.surfaces.surfaces[number].geometry.cs.rx) == pytest.approx(
            math.radians(45.5)
        )


def test_a_misaligned_lens_turned_about_the_axis_keeps_its_turn():
    # Before #425 a misaligned lens was given the turn of its errors alone, so a cylinder turned
    # by 90 deg lost its quarter turn (Optiland's rz) in a tolerance analysis.
    model = bench(lens=False)
    plate = model.state.elements[0]
    plate.rotation_deg = 90.0
    shaken = perturbed(model.state, {0: ElementErrors(decentre_x_mm=0.1)})
    optic = build_optic(shaken)
    first, last = shaken.surface_range(0)
    for number in (first, last):
        assert float(optic.surfaces.surfaces[number].geometry.cs.rz) == pytest.approx(
            math.radians(90.0)
        )


def test_optiland_angles_undo_the_rotation():
    rotation = rotation_xy(20.0, -35.0)
    angle_x, angle_y, angle_z = optiland_angles(rotation)
    assert (angle_x, angle_y, angle_z) == pytest.approx(
        (math.radians(20.0), math.radians(-35.0), 0.0)
    )


# ------------------------------------------------------------------- rectangular plates (#438)

RECTANGLE_MM = (10.0, 6.0)
CLIPPED_THICKNESS_MM = 3.0


def clipped_by_hand(x, y, tilt_x_deg, tilt_y_deg, rotation_deg, index):
    """Which rays along z pass both faces of the rectangle, and where they leave (x, y), by
    Snell's law in vector form, for a plate centred on the axis at z = 0."""
    a, b, r = (math.radians(value) for value in (tilt_x_deg, tilt_y_deg, rotation_deg))
    about_x = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    about_y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    about_z = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    axes = about_y @ about_x @ about_z  # the plate's own x, y and normal, as columns
    normal = axes[:, 2]
    start = np.column_stack([x, y, np.full_like(x, -50.0)])
    along = np.array([0.0, 0.0, 1.0])
    cosine = float(normal @ along)
    inside_glass = along / index + (math.sqrt(1 - (1 - cosine**2) / index**2) - cosine / index) * (
        normal
    )
    passed = np.ones(len(x), dtype=bool)
    point, direction = start, along
    for face, next_direction in ((-1.0, inside_glass), (1.0, along)):
        on_face = face * CLIPPED_THICKNESS_MM / 2 * normal
        distance = (on_face - point) @ normal / float(normal @ direction)
        point = point + distance[:, np.newaxis] * direction
        local = (point - on_face) @ axes
        passed &= (np.abs(local[:, 0]) <= RECTANGLE_MM[0] / 2) & (
            np.abs(local[:, 1]) <= RECTANGLE_MM[1] / 2
        )
        direction = next_direction
    return passed, point[:, 0], point[:, 1]


@pytest.mark.parametrize(("tilt_x_deg", "tilt_y_deg"), [(40.0, 0.0), (0.0, -35.0)])
@pytest.mark.parametrize("rotation_deg", [0.0, 30.0, 90.0])
def test_a_tilted_rectangular_plate_clips_and_shifts_as_worked_by_hand(
    tilt_x_deg, tilt_y_deg, rotation_deg
):
    model = OpticalModel(empty=True)
    model.insert_element(
        model.make_window(
            diameter_mm=25.0, thickness_mm=CLIPPED_THICKNESS_MM, material="N-BK7", z=PLATE_Z
        )
    )
    plate = model.state.elements[0]
    plate.rectangle_mm = RECTANGLE_MM
    plate.semi_aperture = RECTANGLE_MM[1] / 2
    plate.rotation_deg = rotation_deg
    model.state.fields = [BeamField(diameter_mm=14.0, wavelength_nm=WAVELENGTH_NM)]
    model.state.image_z = PLATE_Z + 50.0
    set_plate_tilt(model.state, 0, tilt_x_deg, tilt_y_deg)

    pupil_x, pupil_y = (grid.ravel() for grid in np.meshgrid(*[np.linspace(-0.7, 0.7, 41)] * 2))
    state = model.state
    optic = build_optic(state)
    rays = launch_rays(state, state.fields[0], optic, pupil_x, pupil_y)
    start_x, start_y = np.array(rays.x, dtype=float), np.array(rays.y, dtype=float)
    trace_rays(optic, rays)
    expected, x, y = clipped_by_hand(
        start_x, start_y, tilt_x_deg, tilt_y_deg, rotation_deg, glass_index(model)
    )
    passed = np.asarray(rays.i) > 0.0
    assert 0 < expected.sum() < len(expected)
    np.testing.assert_array_equal(passed, expected)
    assert np.asarray(optic.surfaces.x)[-1][passed] == pytest.approx(x[expected], abs=1e-6)
    assert np.asarray(optic.surfaces.y)[-1][passed] == pytest.approx(y[expected], abs=1e-6)


# ------------------------------------------------- paraxial values with an object point


def plate_first(second: str, tilt_deg: float) -> OpticalModel:
    """A plate in front of every other element, with an object point (a sample's filter)."""
    model = OpticalModel(empty=True)
    model.append_element(
        model.make_window(diameter_mm=25.0, thickness_mm=1.0, material="N-BK7", z=0.0)
    )
    if second == "glass":
        model.append_element(model.make_lens("AC254-050-A", 0.0))
    elif second == "ideal":
        model.append_element(model.make_paraxial_lens(50.0, 0.0, 25.4))
    model.set_finite_object(True)
    model.set_plate_tilt(0, tilt_deg, 0.0)
    return model


@pytest.mark.parametrize("second", ["glass", "ideal", "none"])
def test_a_tilted_plate_in_front_of_everything_is_traced_from_an_object_point(second):
    # Optiland refuses the paraxial trace of this one (UnsupportedParaxialGeometryError).
    tilted, straight = plate_first(second, 10.0), plate_first(second, 0.0)
    summary = tilted.trace_fast().summary
    assert summary == straight.trace_fast().summary  # a flat plate has no power
    if second != "none":
        assert summary is not None and math.isfinite(summary.effective_focal_length)
    tilted.build_scene()
    expected = compute_seidel(straight.state)
    result = compute_seidel(tilted.state)
    assert result.unavailable_reason == expected.unavailable_reason
    np.testing.assert_allclose(result.terms, expected.terms)
    assert source_image_z(tilted.state) == source_image_z(straight.state)


@pytest.mark.parametrize("error", [ElementErrors(tilt_x_deg=0.5), ElementErrors(decentre_y_mm=0.1)])
def test_a_misaligned_first_element_is_traced_from_an_object_point(error):
    model = plate_first("glass", 0.0)
    shaken = perturbed(model.state, {0: error})
    assert trace_fast(shaken).summary == model.trace_fast().summary


# ---------------------------------------------------------------------------------- pupils (#542)


def plate_between_media(tilt_deg: float, axis: str = "x", medium: str = "water") -> Bench:
    """The evaluation's ``plate_tilt_in_water``: an achromat, ``medium`` up to a window, then air."""
    tilted = Bench(empty=True)
    tilted.add_lens("AC254-100-A", front_z_mm=100.0)
    tilted.set_field(0, diameter_mm=10.0, angle_deg=0.0, wavelength_nm=550.0)
    tilted.add_window(front_z_mm=150.0, diameter_mm=25.4, thickness_mm=3.0, material="N-BK7")
    tilted.set_gap_medium(0, medium)
    tilted.set_plate_tilt(1, tilt_deg, axis=axis)
    tilted.set_image_z(241.808)
    return tilted


def test_a_wavefront_behind_a_plate_that_turns_the_light_is_zemaxs():
    """The exit pupil was looked for as if the light on the axis stayed there: 87.7 mm in front of
    the image, not Zemax's 123.165, and Z4 was off by 0.033 waves (#542)."""
    tilted = plate_between_media(20.0)
    assert exit_pupil_distance_mm(tilted.state()) == pytest.approx(123.1648125, abs=1e-3)
    terms = tilted.zernike().coefficients_waves
    # Zemax's Zernike Standard terms of plate_tilt_in_water (OpticStudio 24.1.3, 2026-12-23).
    assert terms[3] == pytest.approx(-0.46966999, abs=1e-5)
    assert terms[5] == pytest.approx(-2.70247352, abs=1e-5)


@pytest.mark.parametrize(
    ("tilt_deg", "axis", "zemax_mm"), [(30.0, "x", 101.1282929), (45.0, "y", 101.4586287)]
)
def test_the_exit_pupil_behind_a_plate_in_air_is_zemaxs(tilt_deg, axis, zemax_mm):
    """The evaluation's ``plate_tilt_30deg_about_x`` and ``plate_tilt_45deg_about_y``."""
    tilted = Bench(empty=True)
    tilted.add_lens("AC254-100-A", front_z_mm=100.0)
    tilted.add_window(front_z_mm=150.0, diameter_mm=25.4, thickness_mm=2.0, material="N-BK7")
    tilted.set_field(0, diameter_mm=11.0, angle_deg=0.0, wavelength_nm=550.0)
    tilted.set_plate_tilt(1, tilt_deg, axis=axis)
    tilted.set_image_z(204.344 if axis == "x" else 204.437)
    assert exit_pupil_distance_mm(tilted.state()) == pytest.approx(zemax_mm, abs=1e-4)


@pytest.mark.parametrize("image_radius_mm", [-50.0, -25.0, 20.0])
def test_a_curved_image_does_not_move_the_exit_pupil_behind_a_tilted_plate(image_radius_mm):
    """The two rays that find it land at different z there."""
    tilted = plate_between_media(20.0)
    tilted.set_image_radius(image_radius_mm)
    assert exit_pupil_distance_mm(tilted.state()) == pytest.approx(123.1648125, abs=1e-3)


@pytest.mark.parametrize(("tilt_deg", "axis"), [(45.0, "x"), (10.0, "x"), (10.0, "y")])
def test_a_tilted_plate_in_front_of_the_lens_does_not_hide_a_defocus(tilt_deg, axis):
    """A plate in a collimated beam only shifts it. The pupil was taken 8 mm behind the image, which
    made this design, 5.96 waves (Z4) out of focus, look diffraction-limited."""

    def defocus_waves(tilt: float) -> float:
        design = Bench(empty=True)
        design.add_window(front_z_mm=60.0, diameter_mm=25.4, thickness_mm=3.0, material="N-BK7")
        design.add_lens("AC254-100-A", front_z_mm=100.0)
        design.set_field(0, diameter_mm=10.0, angle_deg=0.0, wavelength_nm=550.0)
        if tilt:
            design.set_plate_tilt(0, tilt, axis=axis)
        design.set_image_z(195.0)
        return float(design.zernike().coefficients_waves[3])

    assert defocus_waves(0.0) == pytest.approx(-5.956, abs=0.01)
    assert defocus_waves(tilt_deg) == pytest.approx(defocus_waves(0.0), abs=0.01)


@pytest.mark.parametrize("medium", ["air", "water"])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_the_drawn_exit_pupil_is_the_wavefronts_behind_a_tilted_plate(medium, axis):
    """The teaching overlay's pupil: with the shift of the plate taken for the pupil's place, it was
    drawn up to kilometres away and as large (#542)."""
    state = plate_between_media(20.0, axis, medium).state()
    straight = compute_annotations(plate_between_media(0.0, axis, medium).state())
    drawn = compute_annotations(state).plane("exit_pupil")
    distance_mm = exit_pupil_distance_mm(state)
    assert distance_mm is not None
    assert state.image_z - drawn.z_mm == pytest.approx(distance_mm, rel=1e-4)
    assert drawn.radius_mm == pytest.approx(straight.plane("exit_pupil").radius_mm, rel=0.06)
