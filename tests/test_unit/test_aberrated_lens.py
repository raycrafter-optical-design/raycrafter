"""The paraxial lens with aberrations (#323): its traced rays, its Seidel read-back, its file."""

import math

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.aberrated_lens import (
    TERM_NAMES,
    from_waves,
    petzval_um,
    seidel_sums_mm,
    seidel_terms_mm,
    wavefront_gradient,
    wavefront_mm,
)
from raycrafter.core.optic_builder import build_optic, build_optic_for_beam
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.seidel import IDEAL_LENS_REASON, _paraxial_system, compute_seidel
from raycrafter.core.state import LensAberrations, ObjectPoint
from raycrafter.report.report_header import ideal_lenses_only

WAVELENGTH_NM = 555.0
FOCAL_LENGTH_MM = 100.0
LENS_Z_MM = 50.0
FULL_FIELD_DEG = 5.0


def lens_bench(
    coefficients_waves: dict[str, float] | None,
    diameter_mm: float = 20.0,
    field_deg: float = FULL_FIELD_DEG,
) -> OpticalModel:
    """A paraxial lens (with these aberrations, or None for a plain one) as the stop, a
    collimated beam filling it on the axis and a second at ``field_deg``, the image at its
    focus."""
    model = OpticalModel(empty=True)
    aberrations = (
        None
        if coefficients_waves is None
        else from_waves(coefficients_waves, FULL_FIELD_DEG, WAVELENGTH_NM)
    )
    model.insert_element(
        model.make_paraxial_lens(FOCAL_LENGTH_MM, LENS_Z_MM, diameter_mm, aberrations)
    )
    beam = model.state.selected_field
    beam.diameter_mm, beam.wavelength_nm = diameter_mm, WAVELENGTH_NM
    model.add_field().angle_deg = field_deg
    model.select_field(0)
    model.state.image_z = LENS_Z_MM + FOCAL_LENGTH_MM
    return model


def trace_through(model: OpticalModel, x_mm, y_mm, slope_x: float, slope_y: float) -> RealRays:
    """Rays of one collimated beam with slopes (L / N, M / N) that cross the lens at (x, y),
    traced to the image; the lens is at Optiland's z = 0."""
    x_mm, y_mm = np.asarray(x_mm, dtype=float), np.asarray(y_mm, dtype=float)
    norm = math.sqrt(1.0 + slope_x**2 + slope_y**2)
    start_z = -1.0
    rays = RealRays(
        x_mm + start_z * slope_x,
        y_mm + start_z * slope_y,
        np.full(x_mm.shape, start_z),
        np.full(x_mm.shape, slope_x / norm),
        np.full(x_mm.shape, slope_y / norm),
        np.full(x_mm.shape, 1.0 / norm),
        np.ones(x_mm.shape),
        np.full(x_mm.shape, WAVELENGTH_NM * 1e-3),
    )
    build_optic(model.state).surfaces.trace(rays)
    return rays


def pupil_grid(semi_aperture_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Points across the lens, inside its rim."""
    x, y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9))
    inside = x**2 + y**2 <= 1.0
    return x[inside] * semi_aperture_mm, y[inside] * semi_aperture_mm


@pytest.mark.parametrize("term", TERM_NAMES)
def test_each_term_alone_is_read_back_by_the_seidel_analysis(term):
    # The exact case: the lens is the stop, the object at infinity, the beam fills the lens and
    # the largest field is the lens's full field.
    result = compute_seidel(lens_bench({term: 1.0}).state)
    assert not result.unavailable_reason
    for name, value in result.wavefront_coefficients_waves.items():
        assert value == pytest.approx(1.0 if name == term else 0.0, abs=1e-9)
    assert result.surface_labels == ["Aberrated f=+100 mm"]


def test_terms_dialled_together_are_each_read_back_and_their_deviations_add():
    mixed = {"W040": 0.7, "W131": -0.4, "W222": 0.3, "W220": 0.5, "W311": -0.2}
    read = compute_seidel(lens_bench(mixed).state).wavefront_coefficients_waves
    assert read == pytest.approx(mixed, abs=1e-9)

    # A field out of the side view's plane too: (2, 3) degrees
    slope_x, slope_y = math.tan(math.radians(2.0)), math.tan(math.radians(3.0))
    x, y = pupil_grid(5.0)

    def deviation(coefficients):
        model = lens_bench(coefficients, diameter_mm=10.0)
        plain = trace_through(lens_bench(None, diameter_mm=10.0), x, y, slope_x, slope_y)
        rays = trace_through(model, x, y, slope_x, slope_y)
        return np.column_stack([rays.x - plain.x, rays.y - plain.y])

    together = deviation(mixed)
    one_by_one = sum(deviation({name: value}) for name, value in mixed.items())
    assert np.abs(together).max() > 1e-3  # a real deviation, mm
    assert together == pytest.approx(one_by_one, rel=1e-4, abs=1e-8)


@pytest.mark.parametrize("term", TERM_NAMES)
def test_transverse_aberration_is_minus_f_times_the_gradient_of_w(term):
    # epsilon = -(f / n') grad W at the focus, to first order in the ray angles: the lens turns
    # direction cosines, not slopes, so a ray leaving at slope s moves about (1 + 1.5 s^2) times
    # as far (an f/10 lens, 4 degrees off axis here: up to 2 %). A field in x and y, so theta
    # is from its own direction.
    model = lens_bench({term: 2.0}, diameter_mm=10.0)
    aberrations = model.state.elements[0].aberrations
    slope_x, slope_y = math.tan(math.radians(2.5)), math.tan(math.radians(-3.0))
    x, y = pupil_grid(5.0)
    rays = trace_through(model, x, y, slope_x, slope_y)
    perfect_x, perfect_y = FOCAL_LENGTH_MM * slope_x, FOCAL_LENGTH_MM * slope_y
    gradient_x, gradient_y = wavefront_gradient(aberrations, 5.0, x, y, slope_x, slope_y)
    expected = -FOCAL_LENGTH_MM * np.column_stack([gradient_x, gradient_y])
    traced = np.column_stack([rays.x - perfect_x, rays.y - perfect_y])
    assert np.abs(expected).max() > 1e-3
    assert np.abs(traced - expected).max() < 0.03 * np.abs(expected).max()


def test_with_every_term_zero_it_is_the_plain_paraxial_lens():
    zero = lens_bench(dict.fromkeys(TERM_NAMES, 0.0))
    plain = lens_bench(None)
    x, y = pupil_grid(10.0)
    for slopes in ((0.0, 0.0), (0.03, -0.05)):
        ours, theirs = trace_through(zero, x, y, *slopes), trace_through(plain, x, y, *slopes)
        for name in ("x", "y", "z", "L", "M", "N", "opd", "i"):
            assert np.array_equal(getattr(ours, name), getattr(theirs, name))
    assert zero.state.elements[0].part_number == "Aberrated f=+100 mm"
    assert plain.state.elements[0].part_number == "Paraxial f=+100 mm"
    # Its Seidel row is zero, where a plain ideal lens is still refused (#232).
    assert compute_seidel(zero.state).sums == pytest.approx(np.zeros(7), abs=1e-15)
    assert compute_seidel(plain.state).unavailable_reason == IDEAL_LENS_REASON


def test_positive_w040_focuses_the_rim_short_as_a_simple_positive_lens_does():
    rays = trace_through(lens_bench({"W040": 1.0}), [0.0, 10.0], [0.0, 0.0], 0.0, 0.0)
    assert rays.x[1] < 0.0  # crossed the axis before the paraxial focus


def test_it_traces_like_the_real_singlet_whose_seidel_terms_it_is_given():
    # LA1509-A (f = 100 mm) as the stop, an f/10 beam and a 3 degree field, at its paraxial
    # focus: a paraxial lens of the same f and diameter, given LA1509-A's five Seidel terms,
    # gives the same ray fans to within the higher orders. This ties the signs to a real lens.
    real = OpticalModel(empty=True)
    real.add_lens("LA1509-A")
    real.state.selected_field.diameter_mm = 10.0
    real.state.selected_field.wavelength_nm = WAVELENGTH_NM
    real.add_field().angle_deg = 3.0
    real.select_field(0)
    heights, slopes = build_optic_for_beam(
        real.state, real.state.selected_field
    ).paraxial.marginal_ray()
    real.state.image_z = real.state.last_back_z() - np.ravel(heights)[-2] / np.ravel(slopes)[-2]
    terms = compute_seidel(real.state).wavefront_coefficients_waves
    stand_in = OpticalModel(empty=True)
    stand_in.insert_element(
        stand_in.make_paraxial_lens(
            FOCAL_LENGTH_MM, LENS_Z_MM, 10.0, from_waves(terms, 3.0, WAVELENGTH_NM)
        )
    )
    stand_in.state.selected_field.diameter_mm = 10.0
    stand_in.state.selected_field.wavelength_nm = WAVELENGTH_NM
    stand_in.state.image_z = LENS_Z_MM + FOCAL_LENGTH_MM

    def fans(model):
        optic = build_optic_for_beam(model.state, model.state.selected_field, field_angles=[3.0])
        pupil = np.linspace(-1.0, 1.0, 5)
        optic.trace_generic(Hx=0.0, Hy=1.0, Px=np.zeros(5), Py=pupil, wavelength=0.555)
        tangential = np.asarray(optic.surfaces.y[-1], dtype=float).copy()
        optic.trace_generic(Hx=0.0, Hy=1.0, Px=pupil, Py=np.zeros(5), wavelength=0.555)
        sagittal_x = np.asarray(optic.surfaces.x[-1], dtype=float)
        sagittal_y = np.asarray(optic.surfaces.y[-1], dtype=float)
        chief = tangential[2]
        return np.concatenate([tangential - chief, sagittal_x, sagittal_y - chief])

    real_fans, stand_in_fans = fans(real), fans(stand_in)
    assert np.abs(real_fans).max() > 0.04  # mm
    assert np.abs(stand_in_fans - real_fans).max() < 0.03 * np.abs(real_fans).max()


def test_away_from_the_stop_spherical_aberration_brings_the_stop_shift_terms():
    # Welford's stop shift with E = hbar / h and only S1: S2 = E S1, S3 = E^2 S1, S4 = 0,
    # S5 = E^3 S1 (object at infinity, so the lens's own H is the field and adds nothing).
    aberrations = LensAberrations(full_field_deg=FULL_FIELD_DEG, w040_um=0.5)
    semi_aperture_mm, stop_shift = 10.0, 0.3
    s1 = seidel_terms_mm(aberrations, semi_aperture_mm, (10.0, 0.0), (0.0, 0.1))[0]
    shifted = seidel_terms_mm(aberrations, semi_aperture_mm, (10.0, 0.0), (stop_shift * 10.0, 0.1))
    expected = [s1, stop_shift * s1, stop_shift**2 * s1, 0.0, stop_shift**3 * s1]
    assert shifted == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_the_petzval_and_zemax_sums_of_the_lens():
    aberrations = from_waves({"W222": 1.0, "W220": 1.5}, FULL_FIELD_DEG, WAVELENGTH_NM)
    wave_um = WAVELENGTH_NM * 1e-3
    assert petzval_um(aberrations) == pytest.approx(1.0 * wave_um)  # W220 - W222 / 2
    s1, s2, s3, s4, s5 = seidel_sums_mm(aberrations)
    assert (s1, s2, s5) == (0.0, 0.0, 0.0)
    assert s3 == pytest.approx(2.0 * wave_um * 1e-3)
    assert s4 == pytest.approx(4.0 * wave_um * 1e-3)  # 4 x Petzval


def test_the_project_file_keeps_it_and_refuses_a_bad_full_field():
    model = lens_bench({"W040": 0.25, "W311": -1.5})
    data = project_to_dict(model.state)
    element = data["elements"][0]
    assert element["type"] == "aberrated_paraxial"
    assert set(element["aberrations"]) == {
        "full_field_deg", "w040_um", "w131_um", "w222_um", "w220_um", "w311_um"
    }  # fmt: skip
    loaded = project_from_dict(data).elements[0]
    assert loaded == model.state.elements[0]
    assert loaded.aberrations.w311_um == pytest.approx(-1.5 * WAVELENGTH_NM * 1e-3)

    plain = project_to_dict(lens_bench(None).state)["elements"][0]
    assert plain["type"] == "paraxial" and "aberrations" not in plain

    element["aberrations"]["full_field_deg"] = 0.0
    with pytest.raises(ValueError, match="full field"):
        project_from_dict(data)


def test_a_plain_paraxial_lens_can_be_given_aberrations_and_lose_them():
    model = lens_bench(None)
    model.set_lens_aberrations(0, LensAberrations(w131_um=0.3))
    assert model.state.elements[0].part_number == "Aberrated f=+100 mm"
    model.set_paraxial_lens(0, 80.0, 20.0)
    assert model.state.elements[0].part_number == "Aberrated f=+80 mm"
    model.set_lens_aberrations(0, None)
    assert model.state.elements[0].part_number == "Paraxial f=+80 mm"
    with pytest.raises(ValueError, match="full field"):
        model.set_lens_aberrations(0, LensAberrations(full_field_deg=90.0))


def test_the_agent_tools_keep_the_terms_not_given_and_refuse_a_glass_lens():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_aberrated_lens(100.0, w040_waves=1.0, w311_waves=-0.5, wavelength_nm=500.0)
    # Only coma and the full field are given: spherical and distortion stay as they were.
    design = tools.set_lens_aberrations(0, w131_waves=2.0, full_field_deg=8.0, wavelength_nm=500.0)
    shown = design["elements"][0]["aberrations"]
    assert shown["full_field_deg"] == 8.0
    assert shown["terms_um"] == pytest.approx(
        {"W040": 0.5, "W131": 1.0, "W222": 0.0, "W220": 0.0, "W311": -0.25}
    )
    assert shown["seidel_sums_mm"]["S1"] == pytest.approx(8 * 0.5e-3)
    tools.add_lens("LA1509-A")
    with pytest.raises(ValueError, match="not a paraxial lens"):
        tools.set_lens_aberrations(1, w040_waves=1.0)
    design = tools.set_lens_aberrations(0, remove=True)
    assert design["elements"][0]["aberrations"] is None


def test_the_report_judges_the_spot_of_a_design_of_paraxial_lenses_with_aberrations():
    # Only plain ideal lenses have nothing for the report's spot and Strehl ratio to judge.
    assert ideal_lenses_only(lens_bench(None).state)
    assert not ideal_lenses_only(lens_bench({"W040": 1.0}).state)


@pytest.mark.parametrize(
    ("term", "finite_object"), [("W040", False), ("W131", False), ("W040", True)]
)
def test_away_from_the_stop_its_seidel_row_is_the_w_its_rays_are_given(term, finite_object):
    # Behind LA1509-A (the stop), so the terms mix: the lens's Seidel row, put back into
    # W(pupil, field) of the design, is the W the traced rays get at the lens, up to the
    # higher orders the paraxial rays leave out (real rays converge through it).
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    lens_z = model.state.elements[0].back_z + 60.0
    aberrations = from_waves({term: 1.0}, FULL_FIELD_DEG, WAVELENGTH_NM)
    model.insert_element(model.make_paraxial_lens(150.0, lens_z, 25.4, aberrations))
    if finite_object:
        model.state.fields[0] = ObjectPoint(numerical_aperture=0.03, wavelength_nm=WAVELENGTH_NM)
        model.state.fields.append(
            ObjectPoint(height_y_mm=3.0, numerical_aperture=0.03, wavelength_nm=WAVELENGTH_NM)
        )
        model.state.source_z = model.state.elements[0].z - 150.0
    else:
        model.state.selected_field.diameter_mm = 10.0
        model.state.selected_field.wavelength_nm = WAVELENGTH_NM
        model.add_field().angle_deg = 3.0
    model.select_field(0)
    model.state.image_z = lens_z + 200.0

    result = compute_seidel(model.state)
    s1, s2, s3, s4, s5 = result.terms[result.surface_labels.index("Aberrated f=+150 mm")][:5]
    assert abs(s2) > 0.0 if term == "W040" else abs(s1) > 0.0  # the terms did mix
    optic, _ = _paraxial_system(model.state)
    surface = model.state.surface_range(1)[0]
    angles = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    pupil_x, pupil_y = np.r_[0.0, np.cos(angles)], np.r_[0.0, np.sin(angles)]
    for field in (0.5, 1.0):
        optic.trace_generic(Hx=0.0, Hy=field, Px=pupil_x, Py=pupil_y, wavelength=0.555)
        rays = optic.surfaces
        direction_z = np.asarray(rays.N[surface - 1])
        traced = wavefront_mm(
            aberrations,
            12.7,
            np.asarray(rays.x[surface]),
            np.asarray(rays.y[surface]),
            np.asarray(rays.L[surface - 1]) / direction_z,
            np.asarray(rays.M[surface - 1]) / direction_z,
        )
        traced -= traced[0]  # piston, from the chief ray
        p, x, q = pupil_x**2 + pupil_y**2, pupil_y * field, field**2
        design = (
            s1 / 8 * p**2 + s2 / 2 * p * x + s3 / 2 * x**2 + (s3 + s4) / 4 * p * q + s5 / 2 * x * q
        )
        assert np.abs(design - traced).max() < 0.06 * np.abs(traced).max()


def beam_through_lens(beam_diameter_mm: float, largest_field_deg: float = FULL_FIELD_DEG):
    """The bench of ``lens_bench`` with W040, W131 and W222 of one wave, the beam a different
    size and the second field at ``largest_field_deg``."""
    model = lens_bench({"W040": 1.0, "W131": 0.5, "W222": 0.25}, diameter_mm=20.0)
    for light in model.state.fields:
        light.diameter_mm = beam_diameter_mm
    model.state.fields[1].angle_deg = largest_field_deg
    return model


def test_a_beam_that_fills_the_lens_at_its_full_field_needs_no_note():
    result = compute_seidel(beam_through_lens(20.0).state)
    assert result.lens_notes == {} and result.lens_note_lines() == []


def test_a_small_beam_reads_each_term_scaled_by_rho_and_the_card_and_tools_say_so():
    # Rob's check (#323): a 10 mm beam through a 50.8 mm lens reads rho^4, rho^3 and rho^2 of
    # the set values. Here 5 mm of a 20 mm lens: rho = 0.25.
    model = beam_through_lens(5.0)
    result = compute_seidel(model.state)
    rho = 0.25
    assert result.wavefront_coefficients_waves["W040"] == pytest.approx(rho**4, rel=1e-6)
    assert result.wavefront_coefficients_waves["W131"] == pytest.approx(0.5 * rho**3, rel=1e-6)
    assert result.wavefront_coefficients_waves["W222"] == pytest.approx(0.25 * rho**2, rel=1e-6)
    (name, note) = result.lens_notes[0]
    assert name == "Aberrated f=+100 mm"
    assert "fills 25 % of the lens" in note and "W040 × 0.0039" in note
    assert "full field" in note and "largest field" not in note  # the field is the full field
    # The card and the agents' tool carry it.
    from raycrafter.report.aberration_report import seidel_card

    assert "fills 25 % of the lens" in seidel_card(model.state)["body"]
    assert DesignTools(model).get_seidel()["lens_notes"] == result.lens_note_lines()


def test_a_largest_field_short_of_the_full_field_is_said_too():
    result = compute_seidel(beam_through_lens(20.0, largest_field_deg=2.5).state)
    note = result.lens_notes[0][1]
    assert "the largest field is 50 % of its full field (5°)" in note
    assert "beam fills" not in note
    # W222 H^2 (0.25 waves set): H is the field's tangent over the full field's.
    h = math.tan(math.radians(2.5)) / math.tan(math.radians(FULL_FIELD_DEG))
    assert result.wavefront_coefficients_waves["W222"] == pytest.approx(0.25 * h**2, rel=1e-6)


def default_bench_with_a_paraxial_lens() -> DesignTools:
    """The default bench (three 25 mm beams, smaller than a 2-inch lens) with its achromat
    replaced by a plain f = 100 mm paraxial lens."""
    tools = DesignTools(OpticalModel())
    tools.replace_lens(0, paraxial_focal_length_mm=100.0)
    return tools


def test_ticking_aberrations_on_the_default_bench_fits_the_beams_and_reads_back_the_terms():
    # Rob (#323): fit the beam to the lens. A 25 mm beam in a 50.8 mm lens would read rho^4 ...
    tools = default_bench_with_a_paraxial_lens()
    dialled = {"w040_waves": 1.0, "w131_waves": 0.5, "w222_waves": 0.25, "w220_waves": 0.3}
    reply = tools.set_lens_aberrations(0, **dialled, w311_waves=-0.2)
    assert reply["filled"] is True
    state = tools.model.state
    assert state.elements[0].is_stop and state.fields_fill_stop and state.stop_fill_fraction == 1.0
    assert state.elements[0].aberrations.full_field_deg == 10.0  # every field on the axis
    result = compute_seidel(state)
    assert result.lens_notes == {}
    expected = [1.0, 0.5, 0.25, 0.3, -0.2]
    assert list(result.wavefront_coefficients_waves.values()) == pytest.approx(expected, abs=1e-6)


def test_the_full_field_becomes_the_largest_field_angle_of_the_design():
    tools = default_bench_with_a_paraxial_lens()
    tools.set_field(2, angle_deg=3.0)
    tools.set_field(1, angle_deg=1.5)
    tools.set_lens_aberrations(0, w131_waves=1.0)
    assert tools.model.state.elements[0].aberrations.full_field_deg == pytest.approx(3.0)
    # A full field that is given is kept.
    tools.set_lens_aberrations(0, full_field_deg=4.0, fill=True)
    assert tools.model.state.elements[0].aberrations.full_field_deg == 4.0


def test_fill_can_be_declined_asked_again_and_leaves_the_beams_free_afterwards():
    tools = default_bench_with_a_paraxial_lens()
    assert tools.set_lens_aberrations(0, w040_waves=1.0, fill=False)["filled"] is False
    assert not tools.model.state.fields_fill_stop
    # A narrower beam is not stopped from being one: the note says how much of the lens it fills.
    tools.set_lens_aberrations(0, w040_waves=1.0, fill=True)
    tools.set_field(0, diameter_mm=10.0)  # nothing is locked: unfilled by setting a size
    note = compute_seidel(tools.model.state).lens_notes
    assert note == {} or "fills" in note[0][1]
    # Setting terms again does not refit (fill is for a plain lens becoming aberrated) ...
    assert tools.set_lens_aberrations(0, w040_waves=2.0)["filled"] is False
    # ... until asked for.
    assert tools.set_lens_aberrations(0, fill=True)["filled"] is True


def test_adding_an_aberrated_lens_fits_the_beams_unless_asked_not_to():
    tools = DesignTools(OpticalModel(empty=True))
    reply = tools.add_aberrated_lens(100.0, w040_waves=1.0)
    index = reply["new_element_index"]
    assert reply["filled"] and tools.model.state.elements[index].is_stop
    assert tools.model.state.elements[index].aberrations.full_field_deg == 10.0
    other = DesignTools(OpticalModel(empty=True))
    reply = other.add_aberrated_lens(100.0, w040_waves=1.0, fill=False)
    assert not reply["filled"] and not other.model.state.fields_fill_stop
    assert other.model.state.elements[reply["new_element_index"]].aberrations.full_field_deg == 5.0


def test_a_scan_mirror_that_sets_the_beams_stops_them_being_fitted():
    tools = default_bench_with_a_paraxial_lens()
    tools.model.state.scan_mirror.enabled = True
    assert tools.set_lens_aberrations(0, w040_waves=1.0)["filled"] is False
    assert not tools.model.state.elements[0].is_stop


def test_fitting_beams_to_a_lens_behind_another_lens_fills_it_too():
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    lens_z = model.state.elements[0].back_z + 60.0
    model.insert_element(
        model.make_paraxial_lens(150.0, lens_z, 25.4, from_waves({"W040": 1.0}, 5.0, 550.0))
    )
    model.state.selected_field.wavelength_nm = 550.0
    assert model.fit_beams_to_lens(1)
    result = compute_seidel(model.state)
    # The beam fills it, and its full field is the angle the chief ray arrives at after LA1509-A.
    assert result.lens_notes == {}
    assert result.waves_by_surface[-1, 0] == pytest.approx(1.0, abs=1e-6)  # the lens's own row
