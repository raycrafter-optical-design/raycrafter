"""The Seidel terms of an ideal (paraxial) lens (#232), against the traced wavefront and rays.

The ideal lens images every plane perfectly in the trace, so its S1 to S5 are 0 and the sums
are those of the real surfaces, mixed by the stop shift through its paraxial rays. Each check
puts the sums back into the traced wavefront, chief ray or paraxial focus.
"""

import numpy as np
import pytest

from raycrafter.core import OpticalModel, examples
from raycrafter.core.materials import WATER
from raycrafter.core.media import SOURCE_GAP_INDEX
from raycrafter.core.optic_builder import build_optic_for_beam, build_optic_for_object
from raycrafter.core.seidel import compute_seidel
from raycrafter.core.state import ObjectPoint
from raycrafter.core.wavefront_map import compute_opd_fan

WAVELENGTH_NM = 587.6


def to_paraxial_focus(model: OpticalModel, field_angle_deg: float | None = None) -> float:
    """Put the image at the paraxial focus of the first field; return the marginal ray's slope
    arriving there."""
    state = model.state
    light = state.fields[0]
    if isinstance(light, ObjectPoint):
        optic = build_optic_for_object(state, light)
    else:
        angles = None if field_angle_deg is None else [field_angle_deg]
        optic = build_optic_for_beam(state, light, field_angles=angles)
    heights, slopes = (np.ravel(each) for each in optic.paraxial.marginal_ray())
    state.image_z = state.last_back_z() - heights[-2] / slopes[-2]
    return float(slopes[-2])


def traced_coefficients(model: OpticalModel, field_index: int) -> dict[str, float]:
    """W040, W131, W220 and W222 (waves) fitted to the traced OPD fans of a field at the
    paraxial focus: the sagittal fan is W040 rho^4 + W220 rho^2, the tangential one adds
    W131 rho^3 and W222 rho^2. Our OPD has Zemax's sign, which is W's (#505)."""
    model.select_field(field_index)
    fan = compute_opd_fan(model.state)
    model.select_field(0)
    fit = np.polynomial.polynomial.polyfit
    tangential = fit(fan.pupil, fan.tangential_waves[0], 6)
    sagittal = fit(fan.pupil, fan.sagittal_waves[0], 6)
    return {
        "W040": sagittal[4],
        "W131": tangential[3],
        "W220": sagittal[2],
        "W222": tangential[2] - sagittal[2],
    }


def add_beam(model: OpticalModel, diameter_mm: float, field_angle_deg: float) -> None:
    """Give the bench's first lens a collimated beam and a second field at ``field_angle_deg``.
    The fields are added once a lens is placed, so the source plane is on it and they are
    launched centred on it: the lens is the stop (elsewhere the stop shifts, #503)."""
    model.state.selected_field.diameter_mm = diameter_mm
    model.state.selected_field.wavelength_nm = WAVELENGTH_NM
    model.add_field().angle_deg = field_angle_deg
    model.select_field(0)


def singlet_alone(field_angle_deg: float = 3.0) -> OpticalModel:
    """LA1509-A, the stop, with a 12 mm beam."""
    model = OpticalModel(empty=True)
    model.add_lens("LA1509-A")
    add_beam(model, 12.0, field_angle_deg)
    return model


def singlet_then_ideal_lens(field_angle_deg: float = 3.0) -> OpticalModel:
    """LA1509-A (the stop), then an ideal lens of f = 150 mm 60 mm behind it."""
    model = singlet_alone(field_angle_deg)
    lens_z = model.state.elements[0].back_z + 60.0
    model.insert_element(model.make_paraxial_lens(150.0, lens_z, 50.8))
    return model


def ideal_lens_then_singlet(field_angle_deg: float = 3.0) -> OpticalModel:
    """An ideal lens of f = -200 mm (the stop), then LA1509-A 40 mm behind it: the chief ray
    reaches the singlet through the ideal lens."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(-200.0, 10.0, 25.4))
    add_beam(model, 8.0, field_angle_deg)
    model.insert_element(model.make_lens("LA1509-A", 50.0))
    return model


def test_the_microscope_example_of_ideal_lenses_now_has_seidel_terms_all_zero():
    result = compute_seidel(examples.basic_microscope())
    assert result.unavailable_reason == ""
    assert result.surface_labels == ["Paraxial f=+10 mm", "Paraxial f=+200 mm"]
    assert result.terms == pytest.approx(np.zeros((2, 7)), abs=1e-15)


def test_an_ideal_lens_with_a_stop_in_front_and_a_finite_object_traces_perfectly():
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, 200.0, 50.8))
    model.set_stop(model.insert_element(model.make_aperture(160.0, 10.0)))
    model.state.fields[0] = ObjectPoint(numerical_aperture=0.05, wavelength_nm=WAVELENGTH_NM)
    model.state.fields.append(
        ObjectPoint(height_y_mm=8.0, numerical_aperture=0.05, wavelength_nm=WAVELENGTH_NM)
    )
    model.state.source_z = 50.0
    model.set_fields_fill_stop(True)
    to_paraxial_focus(model)

    result = compute_seidel(model.state)
    assert result.surface_labels == ["Paraxial f=+100 mm"]
    assert result.sums == pytest.approx(np.zeros(7), abs=1e-15)
    traced = traced_coefficients(model, 1)
    assert list(traced.values()) == pytest.approx([0.0] * 4, abs=1e-6)


def test_behind_a_singlet_the_sums_are_the_singlets_and_match_the_traced_wavefront():
    # The ideal lens adds nothing: the W of the pair are those of LA1509-A alone (W is the
    # same in every image space), and they are the traced fans' to 5th order (about 3 %).
    model = singlet_then_ideal_lens()
    to_paraxial_focus(model)
    result = compute_seidel(model.state)
    assert result.surface_labels[-1] == "Paraxial f=+150 mm"
    assert result.terms[-1] == pytest.approx(np.zeros(7), abs=1e-15)

    assert result.sums == pytest.approx(compute_seidel(singlet_alone().state).sums, rel=1e-9)

    expected = result.wavefront_coefficients_waves
    traced = traced_coefficients(model, 1)
    for name in ("W040", "W131", "W220", "W222"):
        assert traced[name] == pytest.approx(expected[name], rel=0.04), name
    assert expected["W222"] > 0.5  # enough of each to be a check


def test_through_an_ideal_lens_at_the_stop_the_singlets_stop_shift_matches_the_trace():
    model = ideal_lens_then_singlet()
    to_paraxial_focus(model)
    expected = compute_seidel(model.state).wavefront_coefficients_waves
    traced = traced_coefficients(model, 1)
    for name in ("W040", "W131", "W220", "W222"):
        assert traced[name] == pytest.approx(expected[name], rel=0.04), name
    assert expected["W131"] > 1.0  # the stop shift brings coma


@pytest.mark.parametrize("build", [singlet_then_ideal_lens, ideal_lens_then_singlet])
def test_distortion_is_the_traced_chief_rays_height_less_the_paraxial_one(build):
    # The chief ray's transverse distortion at the paraxial image is S5 / (2 n' u'). Optiland's
    # own row for an ideal lens behind the stop (a flat refracting surface's, 0.5 (ubar'^2 -
    # ubar^2) of distortion) would make it 50 times too large in the first design.
    field_angle_deg = 3.0
    model = build(field_angle_deg)
    image_slope = to_paraxial_focus(model, field_angle_deg)
    optic = build_optic_for_beam(model.state, model.state.fields[0], field_angles=[field_angle_deg])
    paraxial_height = float(np.ravel(optic.paraxial.chief_ray()[0])[-1])
    optic.trace_generic(Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=optic.primary_wavelength)
    traced_height = float(np.ravel(optic.surfaces.y[-1])[0])

    s5 = compute_seidel(model.state).sums[4]
    assert traced_height - paraxial_height == pytest.approx(s5 / (2.0 * image_slope), rel=0.01)


@pytest.mark.parametrize("medium_in_front", ["air", WATER])
def test_an_ideal_lens_into_water_has_the_axial_colour_of_its_moving_focus(medium_in_front):
    # In a medium the lens bends n' u' = n u - y / f, so a collimated beam focuses n' f behind
    # it: the focus moves by f (n'_F - n'_C), which is CL / (n' u'^2) (Zemax's sign). Lateral colour: the
    # chief ray goes through the lens's centre. With water in front too it is not bent, so 0. From
    # air it is, to n' ubar' = ubar, so CT = -h dn' ubar' (``seidel``) = -h ubar dn' / n'_d; the
    # lens is on the source plane, which is then in air, not in the water behind it (#521).
    # In air both are 0.
    focal_length_mm = 100.0
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(focal_length_mm, 10.0, 25.4))
    model.state.selected_field.diameter_mm = 10.0
    model.state.selected_field.wavelength_nm = WAVELENGTH_NM
    for wavelength_nm in (486.13, 656.27):
        model.add_field().wavelength_nm = wavelength_nm
    model.add_field().angle_deg = 3.0
    model.select_field(0)
    assert compute_seidel(model.state).sums == pytest.approx(np.zeros(7), abs=1e-15)

    if medium_in_front != "air":
        model.set_gap_medium(SOURCE_GAP_INDEX, medium_in_front)
    model.set_gap_medium(0, WATER)
    result = compute_seidel(model.state)
    optic = build_optic_for_beam(model.state, model.state.fields[0])
    index_f, index_c, index_d = (
        float(np.ravel(optic.surfaces.n(wavelength_um))[-1])
        for wavelength_um in (0.48613, 0.65627, WAVELENGTH_NM * 1e-3)
    )
    _heights, slopes = (np.ravel(each) for each in optic.paraxial.marginal_ray())
    focus_shift_mm = result.sums[5] / (index_d * slopes[-2] ** 2)
    assert focus_shift_mm == pytest.approx(focal_length_mm * (index_f - index_c), rel=1e-9)
    assert result.sums[5] > 0.0  # blue focuses further: the opposite of a glass lens
    assert result.sums[:5] == pytest.approx(np.zeros(5), abs=1e-15)
    field_slope = np.tan(np.radians(3.0))
    bent_from_air = -5.0 * field_slope * (index_f - index_c) / index_d
    expected = bent_from_air if medium_in_front == "air" else 0.0
    assert result.sums[6] == pytest.approx(expected, rel=1e-9, abs=1e-15)
