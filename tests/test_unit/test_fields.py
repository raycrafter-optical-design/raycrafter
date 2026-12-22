"""Tests of fields (beams): editing them, launching their rays and their physics."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.state import AXIS_START_Z, ColourRule
from raycrafter.palette import wavelength_colour
from tests.act508 import act508_model

# Schott N-BK7 refractive indices at the F, d and C lines (486.13, 587.56, 656.27 nm).
N_BK7_INDEX = {486.13: 1.52238, 587.56: 1.51680, 656.27: 1.51432}
LA1509_RADIUS_MM = 51.51  # the curved face of the LA1509 plano-convex lens (N-BK7, f = 100 mm)


@pytest.fixture
def ideal_lens_bench() -> OpticalModel:
    """A paraxial lens of f = 100 mm with its front at z = 100 mm, and one 10 mm beam."""
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(100.0, z=100.0))
    return model


# ------------------------------------------------------------------ editing


def test_a_new_field_copies_the_selected_one_and_is_selected():
    model = act508_model()
    model.state.selected_field.angle_deg = 3.0
    model.state.selected_field.colour = "#123456"
    new_field = model.add_field()
    assert len(model.state.fields) == 2 and model.state.selected_field_index == 1
    assert new_field.angle_deg == 3.0
    assert new_field.colour is None  # back to the colour of its wavelength
    assert model.state.fields[0].colour == "#123456"  # the original is unchanged


def test_removing_fields_always_leaves_one():
    model = act508_model()
    model.add_field()
    model.add_field()
    model.remove_fields([1, 2])
    assert len(model.state.fields) == 1 and model.state.selected_field_index == 0

    model.remove_fields([0])  # the last field cannot be removed
    assert len(model.state.fields) == 1


def test_removing_a_field_that_does_not_exist_changes_nothing():
    model = act508_model()
    model.add_field()
    with pytest.raises(IndexError, match="no field 5"):
        model.remove_fields([1, 5])
    assert len(model.state.fields) == 2


def test_wavelength_colours_follow_the_spectrum():
    def rgb(wavelength_nm: float) -> tuple[int, ...]:
        colour = wavelength_colour(wavelength_nm)
        return tuple(int(colour[index : index + 2], 16) for index in (1, 3, 5))

    red, green, blue = rgb(450)
    assert blue > red and blue > green
    red, green, blue = rgb(530)
    assert green > red and green > blue
    red, green, blue = rgb(650)
    assert red > green and red > blue
    assert wavelength_colour(1064) == wavelength_colour(780)  # infrared: the deep red end


# ------------------------------------------------------------------ ray launching


def test_side_view_rays_start_at_the_axis_start_and_meet_the_lens_at_the_offset(
    ideal_lens_bench,
):
    ideal_lens_bench.state.selected_field.offset_mm = 4.0
    paths = ideal_lens_bench.trace_fast().paths[0]
    assert np.all(paths.z[0] == AXIS_START_Z)
    # Row 1 is the lens. The middle ray of the fan is the centre of the beam.
    assert paths.z[1, 2] == pytest.approx(100.0)
    assert paths.y[1, 2] == pytest.approx(4.0)
    assert paths.y[1].max() - paths.y[1].min() == pytest.approx(10.0)  # the beam's width


def test_an_offset_collimated_beam_still_focuses_on_the_axis(ideal_lens_bench):
    ideal_lens_bench.state.selected_field.offset_mm = 4.0
    ideal_lens_bench.autofocus()
    assert ideal_lens_bench.state.image_z == pytest.approx(200.0, abs=0.01)
    assert ideal_lens_bench.trace_fast().spot.centroid_y == pytest.approx(0.0, abs=1e-6)


def test_a_diverging_beam_is_imaged_by_the_lens_equation(ideal_lens_bench):
    # -5 D is a point source 200 mm before the lens; 1/v = 1/100 - 1/200 puts the image 200 mm
    # behind it.
    ideal_lens_bench.state.selected_field.vergence_dioptres = -5.0
    ideal_lens_bench.autofocus()
    assert ideal_lens_bench.state.image_z == pytest.approx(300.0, abs=0.05)
    assert ideal_lens_bench.compute_mtf().frequency.size > 0


def test_each_field_is_traced_and_reported_separately(ideal_lens_bench):
    model = ideal_lens_bench
    model.add_field().angle_deg = 2.0
    model.state.image_z = 200.0
    fast_trace = model.trace_fast()
    assert len(fast_trace.spots) == len(fast_trace.paths) == 2
    assert fast_trace.spot is fast_trace.spots[1]  # the new field is the selected one
    assert fast_trace.spots[0].centroid_y == pytest.approx(0.0, abs=1e-9)
    assert fast_trace.spots[1].centroid_y == pytest.approx(100.0 * np.tan(np.radians(2.0)))


# ------------------------------------------------------------------ wavelength


def test_focal_length_follows_the_glass_index_at_each_wavelength():
    # For a plano-convex lens, EFL = R / (n - 1) exactly, so N-BK7's dispersion moves the
    # focus about 1.5 mm between blue (F) and red (C) light.
    model = OpticalModel(empty=True)
    model.add_lens("LA1509")
    for wavelength_nm, index in N_BK7_INDEX.items():
        model.state.selected_field.wavelength_nm = wavelength_nm
        expected_efl = LA1509_RADIUS_MM / (index - 1.0)
        assert model.trace_fast().summary.effective_focal_length == pytest.approx(
            expected_efl, rel=2e-4
        )


def test_blue_and_red_fields_focus_apart_by_the_chromatic_shift():
    model = OpticalModel(empty=True)
    model.add_lens("LA1509")
    model.state.selected_field.diameter_mm = 2.0  # thin beam: spherical aberration is negligible
    model.state.selected_field.wavelength_nm = 486.13
    blue_focus_z = model.autofocus()
    model.add_field().wavelength_nm = 656.27
    red_focus_z = model.autofocus()

    shift_mm = LA1509_RADIUS_MM / (N_BK7_INDEX[656.27] - 1) - LA1509_RADIUS_MM / (
        N_BK7_INDEX[486.13] - 1
    )
    assert red_focus_z - blue_focus_z == pytest.approx(shift_mm, abs=0.02)


def test_every_wavelength_is_exported_to_zemax(ideal_lens_bench, tmp_path):
    ideal_lens_bench.add_field().wavelength_nm = 656.0
    zmx_path = tmp_path / "two_wavelengths.zmx"
    ideal_lens_bench.save_zmx(str(zmx_path))
    assert zmx_path.read_text().count("WAVM") == 2


# ------------------------------------------------------------------ rays drawn per field (#84)


@pytest.mark.parametrize("ray_count", [3, 5, 31])
def test_each_field_is_drawn_with_the_chosen_number_of_rays(ray_count):
    model = act508_model()
    model.add_field()
    model.state.fields[1].angle_deg = 2.0
    model.set_rays_per_field(ray_count)
    fast_trace = model.trace_fast()
    assert [paths.y.shape[1] for paths in fast_trace.paths] == [ray_count, ray_count]

    # The middle ray is the chief ray: it still gives the image height of each field.
    for paths, (_x, image_y) in zip(fast_trace.paths, fast_trace.chief_ray_image_points):
        assert paths.y[-1, ray_count // 2] == pytest.approx(image_y)


def test_the_number_of_drawn_rays_does_not_change_the_spot():
    model = act508_model()
    default_spot = model.trace_fast().spot
    model.set_rays_per_field(31)
    spot = model.trace_fast().spot
    assert spot.rms_radius == pytest.approx(default_spot.rms_radius)
    assert spot.x.size == default_spot.x.size


@pytest.mark.parametrize("ray_count", [1, 4, 33, 0, -5, 7.0])
def test_a_ray_count_that_is_not_allowed_is_refused(ray_count):
    model = act508_model()
    with pytest.raises(ValueError, match="odd number from 3 to 31"):
        model.set_rays_per_field(ray_count)
    assert model.state.rays_per_field == 5


@pytest.mark.parametrize("angle_deg", [90.0, -90.0, 93.0, -120.0])
def test_a_beam_angle_of_90_degrees_or_more_is_refused(angle_deg):
    # Beams are launched with slope tan(angle), so 93 degrees would go forward at -87 (#209).
    from raycrafter.api import Bench
    from raycrafter.core.fields import set_field_value

    model = act508_model()
    with pytest.raises(ValueError, match="less than 90 degrees"):
        set_field_value(model.state, 0, "angle_deg", angle_deg)
    assert model.state.fields[0].angle_deg == 0.0
    with pytest.raises(ValueError, match="less than 90 degrees"):
        Bench().set_field(0, angle_deg=angle_deg)


def test_a_beam_angle_just_under_90_degrees_is_allowed():
    from raycrafter.core.fields import set_field_value

    model = act508_model()
    set_field_value(model.state, 0, "angle_deg", -89.5)
    assert model.state.fields[0].angle_deg == -89.5


# ------------------------------------------------------------------ every angle, every wavelength (#137)


def _angle_and_wavelength(model: OpticalModel) -> list[tuple[float, float]]:
    return [(light.angle_deg, light.wavelength_nm) for light in model.state.fields]


def test_wavelengths_cross_every_angle_and_keep_what_stays():
    model = act508_model()
    model.add_field().angle_deg = 4.0
    model.state.fields[1].wavelength_nm = 656.0
    model.state.fields[1].colour = "#123456"
    model.state.fields[0].diameter_mm = 7.0
    model.select_field(1)
    model.set_field_wavelengths([656.0, 486.0])
    assert _angle_and_wavelength(model) == [(0.0, 656.0), (0.0, 486.0), (4.0, 656.0), (4.0, 486.0)]
    assert [light.diameter_mm for light in model.state.fields] == [7.0, 7.0, 10.0, 10.0]
    assert model.state.fields[2].colour == "#123456"  # kept: that field stayed at 656
    assert model.state.fields[3].colour is None
    assert model.state.selected_field_index == 2  # the 4 degree beam, still at 656 nm


def test_wavelengths_of_object_points_and_the_automatic_colour_rule():
    model = act508_model()
    model.set_finite_object(True)
    model.add_field()
    model.set_field_value(1, "height_y_mm", 1.0)
    assert model.state.colour_rule == ColourRule.ANGLE
    model.set_field_wavelengths([500.0, 600.0])
    assert [(f.height_y_mm, f.wavelength_nm) for f in model.state.fields] == [
        (0.0, 500.0),
        (0.0, 600.0),
        (1.0, 500.0),
        (1.0, 600.0),
    ]
    assert model.state.colour_rule == ColourRule.WAVELENGTH
    assert not model.state.colour_rule_automatic


def test_fewer_wavelengths_drop_fields_and_bad_ones_change_nothing():
    model = act508_model()
    model.set_field_wavelengths([500.0, 600.0])
    model.set_field_wavelengths([600.0])
    assert _angle_and_wavelength(model) == [(0.0, 600.0)]
    for bad in ([], [0.0], [500.0, 500.0], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError):
            model.set_field_wavelengths(bad)
    assert _angle_and_wavelength(model) == [(0.0, 600.0)]


def test_several_fields_take_one_value_all_or_none(monkeypatch):
    """#454: the value typed in the table for several selected rows goes to all of them, or,
    if one refuses it, to none."""
    from raycrafter.core import fields

    model = act508_model()
    for _ in range(2):
        model.add_field()
    model.set_fields_value([0, 2], "angle_deg", 2.5)
    assert [light.angle_deg for light in model.state.fields] == [2.5, 0, 2.5]

    original = fields.set_field_value

    def refuse_the_last(state, index, attribute, value):
        if index == 2:
            raise ValueError("refused")
        original(state, index, attribute, value)

    monkeypatch.setattr(fields, "set_field_value", refuse_the_last)
    with pytest.raises(ValueError):
        model.set_fields_value([0, 1, 2], "angle_deg", 4.0)
    assert [light.angle_deg for light in model.state.fields] == [2.5, 0, 2.5]


@pytest.mark.parametrize("locked_beam", [True, False])
def test_switching_to_object_points_and_back_puts_the_source_plane_back(locked_beam):
    """#454: switching to object points moves the source plane; switching back returns it."""
    model = act508_model()
    model.state.source_gap_locked = locked_beam
    model.set_field_value(0, "angle_deg", 5.0)
    model.set_field_value(0, "offset_mm", 2.0)
    before = (model.state.source_z, model.state.source_gap_locked)

    model.set_finite_object(True)
    assert model.state.source_z != before[0]
    model.set_finite_object(False)

    assert (model.state.source_z, model.state.source_gap_locked) == before
    assert model.state.fields[0].offset_mm == 2.0
    assert model.state.fields[0].angle_deg == pytest.approx(5.0)


def test_set_aside_values_stay_with_their_own_field():
    """#454: removing or adding a field between two switches must not hand on its width."""
    model = act508_model()
    model.set_field_value(0, "diameter_mm", 5.0)
    model.add_field()
    model.set_field_value(1, "diameter_mm", 20.0)

    model.set_finite_object(True)
    model.remove_fields([0])
    model.add_field()
    model.set_finite_object(False)

    assert [light.diameter_mm for light in model.state.fields] == [20.0, 20.0]


@pytest.mark.parametrize("wavelength_nm", [5.0, 149.0, 25_001.0, 100_000.0])
@pytest.mark.parametrize(
    "set_wavelength",
    [
        lambda model, value: model.set_field_value(0, "wavelength_nm", value),
        lambda model, value: model.set_field_wavelengths([555.0, value]),
        lambda model, value: model.set_all_fields("wavelength_nm", value),
    ],
)
def test_a_wavelength_outside_the_range_is_refused(set_wavelength, wavelength_nm):
    # 5 nm was once traced, giving a focal length of -30748 mm without a word.
    model = act508_model()
    before = [light.wavelength_nm for light in model.state.fields]
    with pytest.raises(ValueError, match="150 to 25000 nm"):
        set_wavelength(model, wavelength_nm)
    assert [light.wavelength_nm for light in model.state.fields] == before


@pytest.mark.parametrize("field_index", [1.5, 1.0, True, "1"])
def test_a_field_is_selected_only_by_a_whole_number(field_index):
    # 1.5 was once stored, and get_design then raised TypeError.
    model = act508_model()
    model.add_field()
    with pytest.raises(ValueError, match="whole number"):
        model.select_field(field_index)
    assert model.state.selected_field_index == 1
    model.select_field(np.int64(0))
    assert type(model.state.selected_field_index) is int
