"""Zemax's vignetting factors on a beam (#222) and the pivot of swept beams (#224)."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import compute_ray_fan
from raycrafter.core.field_launch import (
    transmitted,
    vignetted_pupil,
)
from raycrafter.core.fields import (
    chief_ray_angle_deg,
    set_field_value,
    swung_to_angle,
    vignetting_at_angle,
)
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.state import BeamField, VignettingFactors, state_from_dict, state_to_dict
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_import_fields import file_vignetting_factors
from tests.act508 import act508_model

WINDOW = VignettingFactors(decenter_x=0.05, decenter_y=-0.2, compress_x=0.25, compress_y=0.4)
PUPIL_X = np.array([0.0, 0.5, -1.0, 0.3, 1.0])
PUPIL_Y = np.array([0.0, -0.5, 0.2, 1.0, -1.0])


def lens_bench() -> OpticalModel:
    model = act508_model()
    model.add_lens("AC254-100-A")
    return model


def image_points(model: OpticalModel, beam: BeamField, pupil_x, pupil_y):
    optic = build_optic(model.state)
    rays = trace_rays(optic, launch_rays(model.state, beam, optic, pupil_x, pupil_y))
    return np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)


# ------------------------------------------------------------------------ the window


def test_without_factors_the_pupil_is_as_it_is():
    x, y = vignetted_pupil(BeamField(), PUPIL_X, PUPIL_Y)
    assert x is PUPIL_X and y is PUPIL_Y


def test_the_factors_compress_then_decentre_the_pupil_as_zemax_defines_them():
    x, y = vignetted_pupil(BeamField(vignetting=WINDOW), PUPIL_X, PUPIL_Y)
    np.testing.assert_allclose(x, 0.05 + 0.75 * PUPIL_X)
    np.testing.assert_allclose(y, -0.2 + 0.6 * PUPIL_Y)


def test_the_tilt_turns_the_compressed_pupil_about_its_centre_before_the_shift():
    factors = VignettingFactors(compress_x=0.5, angle_deg=90.0, decenter_y=0.1)
    x, y = vignetted_pupil(BeamField(vignetting=factors), np.array([1.0]), np.array([0.0]))
    np.testing.assert_allclose([x[0], y[0]], [0.0, 0.1 + 0.5], atol=1e-12)


def test_a_beam_with_factors_launches_the_rays_of_the_window():
    model = lens_bench()
    beam = BeamField(angle_deg=5.0, diameter_mm=8.0, vignetting=WINDOW)
    window_x, window_y = vignetted_pupil(beam, PUPIL_X, PUPIL_Y)
    plain = replace(beam, vignetting=VignettingFactors())
    np.testing.assert_allclose(
        image_points(model, beam, PUPIL_X, PUPIL_Y),
        image_points(model, plain, window_x, window_y),
        atol=1e-12,
    )


def test_aimed_beams_use_the_window_too():
    model = lens_bench()
    model.set_stop(0)
    model.set_fields_fill_stop(True)
    beam = BeamField(angle_deg=5.0, vignetting=WINDOW)
    model.state.fields = [beam]
    plain = replace(beam, vignetting=VignettingFactors())
    window_x, window_y = vignetted_pupil(beam, PUPIL_X, PUPIL_Y)
    ours = image_points(model, beam, PUPIL_X, PUPIL_Y)
    wanted = image_points(model, plain, window_x, window_y)
    np.testing.assert_allclose(ours, wanted, atol=1e-5)
    assert np.abs(np.subtract(ours, image_points(model, plain, PUPIL_X, PUPIL_Y))).max() > 0.1


def test_the_ray_fan_is_drawn_over_the_window_as_zemaxs_is():
    model = lens_bench()
    model.state.fields = [BeamField(angle_deg=3.0, vignetting=WINDOW)]
    fan = compute_ray_fan(model.state)
    assert fan.pupil[0] == pytest.approx(-0.2 - 0.6)
    assert fan.pupil[-1] == pytest.approx(-0.2 + 0.6)
    assert fan.sagittal_pupil[0] == pytest.approx(0.05 - 0.75)
    plain = compute_ray_fan(act508_model().state)
    assert plain.pupil[0] == -1.0 and plain.sagittal_pupil[-1] == 1.0


# ---------------------------------------------------------------- sweeps over the angle


def beams_at(angles, factors):
    return [BeamField(angle_deg=angle, vignetting=one) for angle, one in zip(angles, factors)]


def test_a_swung_beam_gets_the_factors_interpolated_linearly_in_the_square_of_the_angle():
    state = lens_bench().state
    on_axis, off_axis = VignettingFactors(), VignettingFactors(compress_x=0.4, decenter_y=-0.2)
    state.fields = beams_at([0.0, 20.0], [on_axis, off_axis])
    at_10 = vignetting_at_angle(state, 10.0)
    assert at_10.compress_x == pytest.approx(0.4 * 100.0 / 400.0)
    assert at_10.decenter_y == pytest.approx(-0.2 * 100.0 / 400.0)
    assert vignetting_at_angle(state, 30.0).compress_x == pytest.approx(0.4)  # held beyond
    swung = swung_to_angle(state, state.fields[0], 20.0)
    assert swung.vignetting == off_axis


def test_a_swung_beam_at_a_negative_angle_has_the_mirror_image_window():
    state = lens_bench().state
    state.fields = beams_at([0.0, 20.0], [VignettingFactors(), WINDOW])
    plus, minus = vignetting_at_angle(state, 20.0), vignetting_at_angle(state, -20.0)
    assert minus.decenter_y == -plus.decenter_y and minus.decenter_x == plus.decenter_x
    assert minus.compress_y == plus.compress_y


def window(shift_y: float, tilt_deg: float = 0.0, shift_x: float = 0.0) -> VignettingFactors:
    return VignettingFactors(
        decenter_x=shift_x, decenter_y=shift_y, compress_y=0.2, angle_deg=tilt_deg
    )


def test_a_designs_own_fields_get_their_own_factors_at_their_own_angles_of_either_sign():
    """#234: the sweep's factors at a field's own angle are the field's, whichever way it leans."""
    state = lens_bench().state
    state.fields = [
        BeamField(diameter_mm=10.0, angle_deg=0.0),
        BeamField(diameter_mm=10.0, angle_deg=-10.0, vignetting=window(0.3, 5.0)),
        BeamField(diameter_mm=10.0, angle_deg=-20.0, vignetting=window(0.5, 8.0)),
    ]
    for light in state.fields:
        got = vignetting_at_angle(state, chief_ray_angle_deg(state, light))
        for name in ("decenter_x", "decenter_y", "compress_x", "compress_y", "angle_deg"):
            assert getattr(got, name) == pytest.approx(getattr(light.vignetting, name)), name
        swung = swung_to_angle(state, state.fields[1], chief_ray_angle_deg(state, light))
        assert swung.vignetting.decenter_y == pytest.approx(light.vignetting.decenter_y)


def test_fields_on_both_sides_that_are_not_mirror_images_each_keep_their_own():
    state = lens_bench().state
    state.fields = [
        BeamField(diameter_mm=10.0, angle_deg=0.0),
        BeamField(diameter_mm=10.0, angle_deg=10.0, vignetting=window(0.1, 2.0)),
        BeamField(diameter_mm=10.0, angle_deg=-10.0, vignetting=window(0.4, 7.0)),
    ]
    assert vignetting_at_angle(state, 10.0) == state.fields[1].vignetting
    assert vignetting_at_angle(state, -10.0) == state.fields[2].vignetting
    # Between the axis and a field, each side follows its own field.
    assert vignetting_at_angle(state, 5.0).decenter_y == pytest.approx(0.1 * 0.25)
    assert vignetting_at_angle(state, -5.0).decenter_y == pytest.approx(0.4 * 0.25)


def test_a_negative_angle_beyond_fields_that_are_positive_is_their_mirror_image():
    state = lens_bench().state
    state.fields = [
        BeamField(diameter_mm=10.0, angle_deg=10.0, vignetting=window(0.3, 5.0)),
        BeamField(diameter_mm=10.0, angle_deg=20.0, vignetting=window(0.5, 8.0)),
    ]
    assert vignetting_at_angle(state, -20.0) == window(-0.5, -8.0)


def test_a_beam_that_leans_in_x_is_mirrored_in_x_not_y():
    """#234: a beam leaning along x, at the far side, has its x decentre and tilt reversed."""
    state = lens_bench().state
    state.fields = [
        BeamField(
            diameter_mm=10.0, angle_deg=0.0, angle_x_deg=10.0, vignetting=window(0.1, 4.0, 0.3)
        )
    ]
    mirrored = vignetting_at_angle(state, -10.0)
    assert mirrored.decenter_x == pytest.approx(-0.3)
    assert mirrored.decenter_y == pytest.approx(0.1)
    assert mirrored.angle_deg == pytest.approx(-4.0)
    assert vignetting_at_angle(state, 10.0) == state.fields[0].vignetting


def test_a_design_without_factors_swings_as_before():
    state = lens_bench().state
    state.fields = [BeamField(offset_mm=1.0), BeamField(angle_deg=4.0, offset_mm=1.0)]
    swung = swung_to_angle(state, state.fields[0], 7.0)
    assert swung == replace(state.fields[0], angle_deg=7.0)


def test_swung_beams_with_a_pivot_cross_the_axis_there():
    state = lens_bench().state
    pivot_z = state.source_z + 25.0
    on_axis = BeamField(pivot_z_mm=pivot_z)
    swung = swung_to_angle(state, on_axis, 10.0)
    assert swung.offset_mm == pytest.approx(-25.0 * math.tan(math.radians(10.0)))
    tilted_in_x = swung_to_angle(state, BeamField(angle_x_deg=3.0, pivot_z_mm=pivot_z), 10.0)
    assert tilted_in_x.offset_x_mm == pytest.approx(
        -25.0 * math.tan(math.radians(tilted_in_x.angle_x_deg))
    )
    # Without a pivot the offset is kept, as before.
    assert swung_to_angle(state, BeamField(offset_mm=2.0), 10.0).offset_mm == 2.0


def test_editing_the_offset_of_a_beam_ends_its_pivot():
    state = lens_bench().state
    state.fields = [BeamField(pivot_z_mm=state.source_z + 25.0)]
    set_field_value(state, 0, "offset_mm", 1.0)
    assert state.fields[0].pivot_z_mm is None


# --------------------------------------------------------------------------- the files


def test_a_project_keeps_the_factors_and_the_pivot():
    state = lens_bench().state
    state.fields = [BeamField(angle_deg=2.0, vignetting=WINDOW, pivot_z_mm=12.5)]
    assert project_from_dict(project_to_dict(state)).fields == state.fields
    assert state_from_dict(state_to_dict(state)).fields == state.fields


def test_a_zmx_file_gets_and_gives_back_the_factors_of_each_field(tmp_path):
    model = lens_bench()
    model.state.fields = [
        BeamField(),
        BeamField(angle_deg=4.0, vignetting=WINDOW),
        BeamField(angle_deg=2.0, vignetting=VignettingFactors(compress_y=0.1)),
    ]
    path = str(tmp_path / "vignetted.zmx")
    save_zmx(model.state, path)
    text = Path(path).read_text(encoding="utf-8")
    loaded = load_zmx(path, model.catalog)
    by_angle = {light.angle_deg: light.vignetting for light in loaded.state.fields}
    assert by_angle == {
        0.0: VignettingFactors(),
        2.0: VignettingFactors(compress_y=0.1),
        4.0: WINDOW,
    }
    assert len(file_vignetting_factors(text, 3)) == 3
    assert any("takes" in note or "taken from" in note for note in loaded.notes)


def test_a_files_factors_stay_with_their_field_whatever_the_fields_order(tmp_path):
    """Optiland sorts a file's fields by y and drops repeats; Zemax users often write 0, +5, -5."""
    model = lens_bench()
    model.state.fields = [BeamField(), BeamField(angle_deg=4.0, vignetting=WINDOW)]
    path = tmp_path / "ordered.zmx"
    save_zmx(model.state, str(path))
    lines = {
        "FTYP": "FTYP 0 0 4 1 0 0 0",
        "XFLN": "XFLN 0 0 0 0 0 0",
        "YFLN": "YFLN 0 5 5 -5 0 0",
        "FWGN": "FWGN 1 1 1 1 1 1",
        "VDXN": "VDXN 0 0 0 0 0 0",
        "VDYN": "VDYN 0 0.2 0.2 -0.3 0 0",
        "VCXN": "VCXN 0 0 0 0 0 0",
        "VCYN": "VCYN 0 0.1 0.1 0.4 0 0",
        "VANN": "VANN 0 0 0 0 0 0",
    }
    text = path.read_text(encoding="utf-8")
    path.write_text(
        "\n".join(lines.get(line.split(" ")[0], line) for line in text.split("\n")),
        encoding="utf-8",
    )
    loaded = load_zmx(str(path), model.catalog)
    assert {light.angle_deg: light.vignetting for light in loaded.state.fields} == {
        0.0: VignettingFactors(),
        5.0: VignettingFactors(decenter_y=0.2, compress_y=0.1),
        -5.0: VignettingFactors(decenter_y=-0.3, compress_y=0.4),
    }


def test_a_design_with_no_factors_exports_no_nonzero_factor_line(tmp_path):
    model = lens_bench()
    model.state.fields = [BeamField(), BeamField(angle_deg=3.0)]
    path = str(tmp_path / "plain.zmx")
    save_zmx(model.state, path)
    text = Path(path).read_text(encoding="utf-8")
    assert file_vignetting_factors(text, 2) == []
    assert not any("vignetting factors" in note for note in load_zmx(path, model.catalog).notes)


def test_a_window_narrower_than_the_apertures_changes_what_gets_through():
    model = lens_bench()
    wide = BeamField(diameter_mm=40.0, angle_deg=8.0)
    narrow = replace(wide, vignetting=VignettingFactors(compress_x=0.8, compress_y=0.8))
    optic = build_optic(model.state)
    pupil_x, pupil_y = np.array([0.0, 1.0, -1.0]), np.array([0.0, 0.0, 0.0])
    wide_through = transmitted(
        trace_rays(optic, launch_rays(model.state, wide, optic, pupil_x, pupil_y))
    )
    narrow_through = transmitted(
        trace_rays(optic, launch_rays(model.state, narrow, optic, pupil_x, pupil_y))
    )
    assert not wide_through.all() and narrow_through.all()


def test_a_beam_swung_off_the_designs_axis_has_the_window_turned_with_it():
    """A design whose factors are for beams leaning in y, swung to lean in x (the tolerance
    grid's points off the y axis): its window is the y window turned a quarter turn, so a round
    lens vignettes it as it would the same beam in y."""
    state = lens_bench().state
    factors = VignettingFactors(decenter_x=0.05, decenter_y=-0.2, compress_x=0.25, compress_y=0.4)
    state.fields = beams_at([0.0, 20.0], [VignettingFactors(), factors])
    leaning_x = swung_to_angle(state, replace(state.fields[0], angle_x_deg=1.0), 20.0)
    assert leaning_x.angle_x_deg == pytest.approx(20.0) and leaning_x.angle_deg == 0.0
    centre = vignetted_pupil(leaning_x, np.array([0.0]), np.array([0.0]))
    np.testing.assert_allclose(np.ravel(centre), [-0.2, -0.05], atol=1e-12)
    # Along x (the way it leans) the window is 1 - 0.4 across in radius, along y 1 - 0.25.
    x, y = vignetted_pupil(leaning_x, np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(x - centre[0], [0.6, 0.0], atol=1e-12)
    np.testing.assert_allclose(y - centre[1], [0.0, -0.75], atol=1e-12)


def test_a_round_lens_vignettes_a_window_swung_in_x_as_in_y():
    state = lens_bench().state
    factors = VignettingFactors(decenter_y=-0.3, compress_x=0.2, compress_y=0.35)
    state.fields = [
        BeamField(diameter_mm=10.0),
        BeamField(diameter_mm=10.0, angle_deg=5.0, vignetting=factors),
    ]
    along_y = swung_to_angle(state, state.fields[0], 5.0)
    along_x = swung_to_angle(state, replace(state.fields[0], angle_x_deg=1.0), 5.0)
    along_diagonal = swung_to_angle(
        state, replace(state.fields[0], angle_x_deg=1.0, angle_deg=-1.0), 5.0
    )
    pupil_x, pupil_y = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(-1, 1, 9))
    radii = []
    for beam in (along_y, along_x, along_diagonal):
        x, y = image_points(lens_bench_with(state), beam, pupil_x.ravel(), pupil_y.ravel())
        lean = np.array(
            [math.tan(math.radians(beam.angle_x_deg)), math.tan(math.radians(beam.angle_deg))]
        )
        lean /= np.hypot(*lean)
        radial = x * lean[0] + y * lean[1]
        radii.append(np.sort(radial))
    np.testing.assert_allclose(radii[1], radii[0], atol=1e-9)
    np.testing.assert_allclose(radii[2], radii[0], atol=1e-9)


def lens_bench_with(state) -> OpticalModel:
    model = lens_bench()
    model.state.fields = state.fields
    return model
