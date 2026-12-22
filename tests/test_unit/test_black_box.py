"""A black-box lens (#266): the surrogate in Optiland, and the paraxial workaround."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from optiland.optic import Optic
from optiland.paraxial import Paraxial

from raycrafter.core.black_box import BlackBoxInteraction, Surrogate, read_surrogate
from raycrafter.core.interaction_paraxial import InteractionParaxial, use_interaction_paraxial

FOCAL_LENGTH_MM = 50.0
OUTPUT_PLANE_Z_MM = 30.0  # from the input plane
WAVELENGTH_UM = 0.55


class ThinLensBox(BlackBoxInteraction):
    """A stand-in black box whose on-axis matrix is an ideal thin lens on its input plane."""

    def __init__(self, parent_surface, input_offset_mm: float) -> None:
        stand_in = SimpleNamespace(name="thin lens", output_plane_z_mm=OUTPUT_PLANE_Z_MM)
        super().__init__(parent_surface, stand_in, input_offset_mm)

    def paraxial_matrix(self, wavelength_um: float) -> np.ndarray:
        to_input = np.array([[1.0, -self.input_offset_mm], [0.0, 1.0]])
        from_output = np.array([[1.0, -self.referred_length_mm], [0.0, 1.0]])
        lens = np.array([[1.0, 0.0], [-1.0 / FOCAL_LENGTH_MM, 1.0]])
        # from the input plane to the output plane: the lens, then OUTPUT_PLANE_Z_MM of air
        box = np.array([[1.0, OUTPUT_PLANE_Z_MM], [0.0, 1.0]]) @ lens
        return from_output @ box @ to_input


def finish(optic: Optic) -> Optic:
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=3.0)
    optic.wavelengths.add(WAVELENGTH_UM, is_primary=True)
    return optic


def with_ideal_lens(stop_gap_mm: float, offset_mm: float, image_gap_mm: float) -> Optic:
    """A stop, then an ideal lens on the input plane and plain surfaces where the box's are."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=stop_gap_mm, is_stop=True)
    optic.surfaces.add(index=2, surface_type="paraxial", f=FOCAL_LENGTH_MM, thickness=offset_mm)
    optic.surfaces.add(index=3, thickness=OUTPUT_PLANE_Z_MM - offset_mm)
    optic.surfaces.add(index=4, thickness=image_gap_mm)
    optic.surfaces.add(index=5)
    return finish(optic)


def with_box(stop_gap_mm: float, offset_mm: float, image_gap_mm: float) -> Optic:
    """The same with the stand-in box, its surface ``offset_mm`` behind its input plane."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=stop_gap_mm + offset_mm, is_stop=True)
    optic.surfaces.add(index=2, thickness=OUTPUT_PLANE_Z_MM - offset_mm)
    optic.surfaces.add(index=3, thickness=image_gap_mm)
    optic.surfaces.add(index=4)
    box = optic.surfaces[2]
    box.interaction_model = ThinLensBox(box, offset_mm)
    use_interaction_paraxial(optic)
    return finish(optic)


def first_order(optic: Optic) -> dict[str, float]:
    paraxial = optic.paraxial
    numbers = {
        "f2": paraxial.f2(),
        "f1": paraxial.f1(),
        "back focal point": paraxial.F2(),
        "front focal point": paraxial.F1(),
        "entrance pupil z": paraxial.EPL(),
        "exit pupil z": paraxial.XPL(),
        "exit pupil diameter": paraxial.XPD(),
        "f-number": paraxial.FNO(),
    }
    return {name: float(np.ravel(value)[0]) for name, value in numbers.items()}


@pytest.mark.parametrize("offset_mm", [0.0, 8.0])
@pytest.mark.parametrize("stop_gap_mm", [5.0, 40.0])
def test_first_order_numbers_through_a_box_are_those_of_the_same_ideal_lens(offset_mm, stop_gap_mm):
    # The image surface is placed the same distance behind the output plane in both, so
    # positions measured from it (focal points, pupils) are comparable
    ideal = first_order(with_ideal_lens(stop_gap_mm, offset_mm, 40.0))
    box = first_order(with_box(stop_gap_mm, offset_mm, 40.0))
    for name, value in ideal.items():
        assert box[name] == pytest.approx(value, rel=1e-9, abs=1e-9), name


def test_a_system_without_a_box_keeps_optilands_own_paraxial():
    plain = with_ideal_lens(5.0, 0.0, 40.0)
    use_interaction_paraxial(plain)
    assert not isinstance(plain.paraxial, InteractionParaxial)


def test_optiland_still_needs_the_workaround():
    # Remove interaction_paraxial (and its entry in optiland_fix.md) when this fails
    optic = with_box(5.0, 0.0, 40.0)
    optic.paraxial = Paraxial(optic)  # Optiland's own: it sees no power in the box
    with np.errstate(divide="ignore"):  # Optiland divides by the zero power
        focal_length_mm = float(np.ravel(optic.paraxial.f2())[0])
    assert not np.isfinite(focal_length_mm)


# ------------------------------------------------------------------ a fitted surrogate

SYNTHETIC = Path(__file__).parents[1] / "data" / "black_box" / "synthetic_thin_lens.json"
# The lens it was fitted to: an ideal lens on the input plane, then air to the output plane,
# with an aperture there (its ray map uses direction cosines as slopes, as the fit did)
SYNTHETIC_FOCAL_MM, SYNTHETIC_APERTURE_MM = 50.0, 4.0


def synthetic_on_bench() -> tuple[Optic, Surrogate]:
    """The synthetic box with its body's front 2 mm behind the stop, on its input plane."""
    surrogate = read_surrogate(SYNTHETIC)
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=surrogate.lens_front_z_mm, is_stop=True)
    optic.surfaces.add(index=2, thickness=surrogate.body_length_mm)
    optic.surfaces.add(index=3, thickness=50.0)
    optic.surfaces.add(index=4)
    box = optic.surfaces[2]
    box.interaction_model = BlackBoxInteraction(box, surrogate, surrogate.lens_front_z_mm)
    use_interaction_paraxial(optic)
    optic.set_aperture("EPD", 8.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.8, is_primary=True)
    return optic, surrogate


def test_rays_leave_the_box_where_the_fitted_lens_puts_them():
    optic, surrogate = synthetic_on_bench()
    angle = np.linspace(0, 2 * np.pi, 9)
    px, py = 0.8 * np.cos(angle), 0.8 * np.sin(angle)
    rays = optic.trace_generic(np.zeros_like(px), np.full_like(px, 0.5), px, py, 0.8)
    # where they start, on the input plane (the stop), from Optiland's own trace
    start = np.column_stack(
        [optic.surfaces.x[1], optic.surfaces.y[1], optic.surfaces.L[1], optic.surfaces.M[1]]
    )
    r, d = start[:, :2], start[:, 2:]
    d_out = d - r / SYNTHETIC_FOCAL_MM
    r_out = r + surrogate.output_plane_z_mm * d_out
    at_output = np.column_stack([optic.surfaces.x[3], optic.surfaces.y[3]])
    np.testing.assert_allclose(at_output, r_out, atol=1e-6)
    np.testing.assert_allclose(np.asarray(rays.L), d_out[:, 0], atol=1e-6)


def test_the_box_blocks_rays_beyond_its_aperture_and_leaves_others():
    optic, _ = synthetic_on_bench()
    py = np.linspace(-1.0, 1.0, 41)
    optic.trace_generic(np.zeros_like(py), np.zeros_like(py), np.zeros_like(py), py, 0.8)
    radius = np.abs(optic.surfaces.y[3])
    passed = np.asarray(optic.surfaces.intensity[-1]) > 0
    clear = np.abs(radius - SYNTHETIC_APERTURE_MM) > 0.1  # the fitted edge is not exact
    np.testing.assert_array_equal(passed[clear], radius[clear] < SYNTHETIC_APERTURE_MM)


def test_a_ray_outside_the_fitted_domain_is_not_traced():
    optic, surrogate = synthetic_on_bench()
    optic.fields.add(y=20.0)  # sin 20 deg is 0.34, beyond the fit's 0.25
    assert np.sin(np.radians(20.0)) > surrogate.domain.sine
    optic.trace_generic(0.0, 1.0, 0.0, 0.0, 0.8)
    assert np.isnan(np.asarray(optic.surfaces.y[3])).all()


def test_the_paraxial_focal_length_is_the_fitted_lens():
    optic, _ = synthetic_on_bench()
    assert float(np.ravel(optic.paraxial.f2())[0]) == pytest.approx(SYNTHETIC_FOCAL_MM, rel=1e-6)


def test_a_wavelength_the_box_has_no_data_for_is_refused():
    surrogate = read_surrogate(SYNTHETIC)
    assert surrogate.at(0.633).um == pytest.approx(0.633)  # inside: interpolated
    with pytest.raises(ValueError, match="covers from 400 to 1100 nm"):
        surrogate.at(1.55)


def test_a_file_of_another_format_is_refused(tmp_path):
    path = tmp_path / "lens.json"
    path.write_text('{"format": "something else", "version": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="lens.json: not a blackbox-ray-transfer file"):
        read_surrogate(path)
