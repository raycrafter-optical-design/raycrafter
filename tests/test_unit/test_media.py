"""Tests of immersion media: water, oils and custom media filling a gap (#186)."""

import copy
import warnings

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_fast
from raycrafter.core.element_drawing import MEDIUM_BEYOND_PLANE_MM, medium_regions
from raycrafter.core.field_launch import (
    pupil_points,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX, gap_index_at
from raycrafter.core.glass_catalogues import formula_range_um
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.materials import (
    CARGILLE_FF,
    CARGILLE_LDF,
    GLYCEROL,
    IMMERSION_MEDIA,
    ISO_OIL,
    WATER,
    material_label,
)
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic, glass
from raycrafter.core.project_file import (
    load_project,
    save_project,
)
from raycrafter.core.ray_launch import (
    launch_fields,
)
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.core.transmission import COATED, IMMERSED, compute_transmission

D_LINE_NM, F_LINE_NM, C_LINE_NM = 587.5618, 486.1327, 656.2725
E_LINE_NM = 546.074


def index_at(medium: str, wavelength_nm: float) -> float:
    return medium_index(medium, wavelength_nm)


def abbe_d(medium: str) -> float:
    spread = index_at(medium, F_LINE_NM) - index_at(medium, C_LINE_NM)
    return (index_at(medium, D_LINE_NM) - 1.0) / spread


def lens_then_interface(interface_z: float = 60.0) -> OpticalModel:
    """A 100 mm ideal lens at z = 10 mm and a wide set aperture at ``interface_z``, which is
    only a flat surface between the gap in front of it and the gap behind it."""
    model = OpticalModel()
    model.state = OpticalState(
        elements=[
            model.make_paraxial_lens(100.0, z=10.0),
            model.make_aperture(interface_z, 40.0),
        ],
        fields=[BeamField(diameter_mm=2.0)],
        image_z=200.0,
    )
    return model


# ---------------------------------------------------------------------------- media data


@pytest.mark.parametrize(
    ("medium", "index_d", "expected_abbe"),
    [
        (WATER, 1.3334, 55.8),  # Daimon and Masumura, 20 °C
        (GLYCEROL, 1.4713, 64.4),
        (CARGILLE_LDF, 1.5150, None),
        (CARGILLE_FF, 1.4790, 57.0),  # Cargille's own data sheet
    ],
)
def test_media_have_their_published_index(medium, index_d, expected_abbe):
    assert index_at(medium, 589.3) == pytest.approx(index_d, abs=3e-4)
    if expected_abbe is not None:
        assert abbe_d(medium) == pytest.approx(expected_abbe, abs=0.3)


def test_iso_immersion_oil_has_the_numbers_of_the_standard():
    assert index_at(ISO_OIL, E_LINE_NM) == pytest.approx(1.518, abs=1e-6)
    spread = index_at(ISO_OIL, 479.9914) - index_at(ISO_OIL, 643.8469)
    assert (index_at(ISO_OIL, E_LINE_NM) - 1.0) / spread == pytest.approx(44.0, abs=1e-3)


def test_every_medium_loads():
    assert material_label("SEAWATER") == "Sea water"  # of the glass catalogues, in no list
    for medium in IMMERSION_MEDIA:
        assert 1.0 <= index_at(medium.name, 555.0) < 1.6


def test_cargille_formula_files_ship_with_the_package():
    for medium in (CARGILLE_LDF, CARGILLE_FF):
        assert formula_range_um(glass(medium)) == (0.4861, 0.6563)


# ------------------------------------------------------------------------------- physics


def test_an_image_in_water_lies_n_times_further_behind_the_interface():
    model = lens_then_interface()
    model.autofocus()
    assert model.state.image_z == pytest.approx(110.0, abs=0.01)  # in air, f behind the lens

    model.set_gap_medium(1, WATER)
    model.autofocus()
    index = index_at(WATER, model.state.selected_field.wavelength_nm)
    # 50 mm of the 100 mm to the focus are left at the interface; in water they become 50 n.
    assert model.state.image_z == pytest.approx(60.0 + 50.0 * index, abs=0.01)
    assert model.state.image_medium() == WATER


def test_an_object_in_water_looks_n_times_nearer():
    """A point 40 mm deep in water, then 70 mm of air to a 50 mm lens: it is imaged as if it
    were 40/n + 70 mm in front of the lens."""
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_aperture(40.0, 40.0), model.make_paraxial_lens(50.0, z=110.0)],
        fields=[ObjectPoint(numerical_aperture=0.01)],
        source_z=0.0,
        source_gap_locked=False,
        image_z=300.0,
    )
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    model.autofocus()

    index = index_at(WATER, model.state.selected_field.wavelength_nm)
    object_distance_mm = 40.0 / index + 70.0
    image_distance_mm = 1.0 / (1.0 / 50.0 - 1.0 / object_distance_mm)
    assert model.state.image_z == pytest.approx(110.0 + image_distance_mm, abs=0.05)


def test_an_ideal_lens_in_water_focuses_n_times_its_focal_length_behind_it():
    """Optiland's ideal lens has the power of a lens of focal length f in air (#186)."""
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(100.0, z=10.0)],
        fields=[BeamField(diameter_mm=20.0)],
        image_z=200.0,
    )
    model.set_gap_medium(0, WATER)
    model.autofocus()
    index = index_at(WATER, model.state.selected_field.wavelength_nm)
    assert model.state.image_z == pytest.approx(10.0 + 100.0 * index, abs=0.01)
    assert model.trace_fast().spot.rms_radius < 1e-6  # and still perfectly


def test_object_point_rays_fill_a_cone_of_na_over_n_in_water():
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(20.0, z=30.0)],
        fields=[ObjectPoint(numerical_aperture=1.0)],
        source_z=0.0,
        source_gap_locked=False,
        source_medium=WATER,
        image_z=200.0,
    )
    pupil_x, pupil_y = pupil_points("hexapolar", 6)
    optic = build_optic(model.state)
    rays = launch_fields(model.state, model.state.fields, optic, pupil_x, pupil_y)[0]
    sines = np.hypot(rays.L, rays.M)
    index = index_at(WATER, model.state.selected_field.wavelength_nm)
    assert sines.max() == pytest.approx(1.0 / index, rel=1e-3)


# ------------------------------------------------------------------------- numerical aperture


def test_an_na_above_one_is_allowed_in_water_but_not_above_its_index():
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(20.0, z=30.0)],
        fields=[ObjectPoint(numerical_aperture=0.5)],
        source_gap_locked=False,
        image_z=200.0,
    )
    model.set_gap_medium(SOURCE_GAP_INDEX, WATER)
    model.set_field_value(0, "numerical_aperture", 1.2)
    with pytest.raises(ValueError, match="less than the index"):
        model.set_field_value(0, "numerical_aperture", 1.4)
    assert model.state.fields[0].numerical_aperture == 1.2
    with pytest.raises(ValueError, match="less than the index"):
        model.set_gap_medium(SOURCE_GAP_INDEX, "air")
    assert model.state.source_medium == WATER


# ------------------------------------------------------------------------------ edit rules


def three_lenses() -> OpticalModel:
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(100.0, z=z) for z in (10.0, 50.0, 90.0)],
        image_z=200.0,
    )
    return model


def media_of(state: OpticalState) -> list[str]:
    return [state.source_medium] + [element.medium_after for element in state.elements]


def test_an_element_put_into_a_filled_gap_fills_it_on_both_sides():
    model = three_lenses()
    model.set_gap_medium(0, WATER)
    model.insert_element(model.make_paraxial_lens(50.0, z=30.0))
    assert media_of(model.state) == ["air", WATER, WATER, "air", "air"]


def test_deleting_an_element_keeps_the_medium_in_front_of_it():
    model = three_lenses()
    model.set_gap_medium(0, WATER)
    model.delete_element(1)
    assert media_of(model.state) == ["air", WATER, "air"]


def test_swapping_blocks_keeps_each_gap_s_medium():
    model = three_lenses()
    model.set_gap_medium(0, WATER)
    model.set_gap_medium(1, ISO_OIL)
    first, second = model.state.elements[0], model.state.elements[1]
    model.move_element(0, 75.0)  # dragged past the middle lens: they swap
    assert model.state.elements[:2] == [second, first]
    assert media_of(model.state) == ["air", WATER, ISO_OIL, "air"]


def test_turning_an_assembly_round_reverses_its_inner_media():
    model = three_lenses()
    model.set_gap_locked(0, True)
    model.set_gap_locked(1, True)
    model.make_assembly(0, 2)
    model.set_gap_medium(0, WATER)
    model.set_gap_medium(2, GLYCEROL)
    model.flip_assembly(0)
    assert media_of(model.state) == ["air", "air", WATER, GLYCEROL]


def test_replacing_a_lens_keeps_the_medium_behind_it():
    model = three_lenses()
    model.set_gap_medium(1, WATER)
    model.replace_lens(1, model.make_paraxial_lens(80.0))
    assert media_of(model.state) == ["air", "air", WATER, "air"]


def test_an_open_aperture_holds_one_medium_on_both_sides():
    model = three_lenses()
    model.insert_element(model.make_aperture(30.0, None))  # open, between lenses 0 and 1
    model.set_gap_medium(1, WATER)
    assert media_of(model.state) == ["air", WATER, WATER, "air", "air"]

    model.set_aperture_diameter(1, 10.0)
    model.set_gap_medium(1, "air")  # now a surface: the gap behind it alone
    assert media_of(model.state) == ["air", WATER, "air", "air", "air"]
    with pytest.raises(ValueError, match="cannot be opened"):
        model.set_aperture_diameter(1, None)


def test_unknown_media_are_refused():
    with pytest.raises(ValueError, match="not a medium"):
        three_lenses().set_gap_medium(0, "mercury")
    with pytest.raises(ValueError, match="no gap"):
        three_lenses().set_gap_medium(3, WATER)


# ---------------------------------------------------------------------------------- files


def test_media_are_saved_and_opened(tmp_path):
    model = three_lenses()
    model.set_gap_medium(SOURCE_GAP_INDEX, CARGILLE_LDF)
    model.set_gap_medium(2, WATER)
    path = tmp_path / "immersed.raycrafter"
    save_project(model.state, path)
    assert media_of(load_project(path)) == [CARGILLE_LDF, "air", "air", WATER]


# --------------------------------------------------------------------------- transmission


def test_a_lens_face_in_water_reflects_as_glass_against_water():
    """The lens meets the water directly, with no air between (Rob, #186)."""
    model = OpticalModel()  # an ACT508-200-A, coated for 350 to 700 nm
    model.set_gap_medium(0, WATER)
    result = compute_transmission(model.state)

    wavelength = np.array([result.wavelength_nm])
    back_glass = model.state.elements[0].surfaces_in_use()[-2].material_after
    glass_index = refractive_index(back_glass, wavelength)[0]
    water_index = index_at(WATER, result.wavelength_nm)
    expected = ((glass_index - water_index) / (glass_index + water_index)) ** 2
    front, cemented, back = result.surfaces
    assert front.kind == COATED  # still in air
    assert back.kind == IMMERSED
    assert back.reflectance == pytest.approx(expected)
    against_air = ((glass_index - 1.0) / (glass_index + 1.0)) ** 2
    assert back.reflectance < against_air / 4  # 1.1% for N-SF2, against 6% in air
    assert any("designed for air" in note for note in result.notes)


# ------------------------------------------------------------------------------- drawing


def test_a_point_on_the_axis_is_in_the_gap_between_vertices():
    state = three_lenses().state  # ideal lenses at 10, 50 and 90 mm
    assert gap_index_at(state, 5.0) == SOURCE_GAP_INDEX
    assert gap_index_at(state, 30.0) == 0
    assert gap_index_at(state, 150.0) == 2
    assert gap_index_at(OpticalState(), 30.0) is None


def test_no_gap_inside_a_lens():
    model = OpticalModel()  # an ACT508-200-A
    lens = model.state.elements[0]
    assert gap_index_at(model.state, (lens.z + lens.back_z) / 2.0) is None


def test_a_medium_is_drawn_against_the_curved_face_of_the_lens():
    model = OpticalModel()
    model.set_gap_medium(0, WATER)
    (region,) = medium_regions(model.state)
    lens = model.state.elements[0]
    assert region.gap_index == 0 and region.medium == WATER
    # The back face is convex: the water reaches its vertex on the axis, and further
    # forward at the rim.
    front_edge_z = region.z[: len(region.z) // 2]
    assert front_edge_z.max() == pytest.approx(lens.back_z, abs=0.05)
    assert front_edge_z.min() < lens.back_z - 0.5  # 0.8 mm of sag at its rim
    assert region.z.max() == pytest.approx(model.state.image_z + MEDIUM_BEYOND_PLANE_MM)


def test_air_is_not_drawn():
    assert medium_regions(three_lenses().state) == []


def _mirror_bench(medium: str) -> OpticalModel:
    """A lens, a flat fold mirror at 45 degrees behind it and the image, all in ``medium``."""
    model = OpticalModel()
    model.add_mirror(incidence_deg=45.0)
    model.set_gap_medium(0, medium)
    return model


def test_a_fold_mirror_holds_one_medium(tmp_path):
    """#432: filling one side of a flat mirror fills the other, so nothing refracts at it."""
    model = _mirror_bench("WATER")
    state = model.state
    assert [element.medium_after for element in state.elements] == ["WATER", "WATER"]

    straight = copy.deepcopy(state)
    del straight.elements[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        folded_spot = trace_fast(state, build_optic(state)).spot
        straight_spot = trace_fast(straight, build_optic(straight)).spot
    assert folded_spot.rms_radius == pytest.approx(straight_spot.rms_radius, rel=1e-6)


def test_a_file_with_a_fold_mirror_between_two_media_is_joined(tmp_path):
    model = _mirror_bench("WATER")
    model.state.elements[1].medium_after = "air"  # as an earlier version could leave it
    model.save_project(tmp_path / "old.raycrafter")
    reopened = OpticalModel(empty=True)
    notes = reopened.load_project(tmp_path / "old.raycrafter")
    assert reopened.state.elements[1].medium_after == "WATER"
    assert any("one medium" in note for note in notes)


@pytest.mark.parametrize("kind", ["newtonian"])
def test_an_instrument_mirror_is_never_between_two_media(kind):
    """#432: an instrument's inside is air, so its end mirror cannot border a medium."""
    model = OpticalModel(empty=True)
    model.set_gap_medium(SOURCE_GAP_INDEX, "WATER")
    with pytest.raises(ValueError, match="mirror"):
        model.add_instrument(kind)
    assert not model.state.elements

    model.set_gap_medium(SOURCE_GAP_INDEX, "air")
    model.add_instrument(kind)
    last = len(model.state.elements) - 1
    with pytest.raises(ValueError, match="mirror"):
        model.set_gap_medium(last, "WATER")
    assert model.state.elements[last].medium_after == "air"
