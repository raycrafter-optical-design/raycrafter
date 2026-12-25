"""Tests of windows: flat glass plates with a material and coating (#185), and the materials
and custom (model) glasses they may be made of."""

import json
import warnings

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.glass_path import refractive_index, substitution_notes
from raycrafter.core.materials import DIAMOND, material_label
from raycrafter.core.optic_builder import glass
from raycrafter.core.prescription import E_LINE, model_glass_line, model_glass_name
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.user_parts import UserPart, load_part, save_part
from raycrafter.core.windows import WINDOW_COATINGS, make_window
from raycrafter.core.zmx_export import save_zmx
from raycrafter.lenscatalog.catalog import UNCOATED

D_LINE_UM, F_LINE_UM, C_LINE_UM = 0.5875618, 0.4861327, 0.6562725
E_LINE_UM, F_PRIME_LINE_UM, C_PRIME_LINE_UM = 0.546074, 0.4799914, 0.6438469


def index_at(material, wavelength_um: float) -> float:
    return float(np.ravel(material.n(wavelength_um))[0])


def d_line_numbers(material) -> tuple[float, float]:
    """n_d and V_d of an Optiland material."""
    index_d = index_at(material, D_LINE_UM)
    return index_d, (index_d - 1) / (index_at(material, F_LINE_UM) - index_at(material, C_LINE_UM))


def e_line_numbers(material) -> tuple[float, float]:
    """n_e and V_e of an Optiland material."""
    index_e = index_at(material, E_LINE_UM)
    spread = index_at(material, F_PRIME_LINE_UM) - index_at(material, C_PRIME_LINE_UM)
    return index_e, (index_e - 1) / spread


def bench_with_paraxial_lens(beam_diameter_mm: float = 2.0) -> OpticalModel:
    """A 100 mm ideal lens with a narrow beam, so that a plate adds hardly any aberration."""
    model = OpticalModel()
    model.state = OpticalState(
        elements=[model.make_paraxial_lens(100.0, z=10.0)],
        fields=[BeamField(diameter_mm=beam_diameter_mm)],
        image_z=200.0,
    )
    return model


# ------------------------------------------------------------------------- materials


@pytest.mark.parametrize(
    ("name", "index_d", "abbe_d"),
    [
        ("N-BK7", 1.5168, 64.17),
        ("SILICA", 1.4585, 67.8),
        ("B270", 1.5230, 58.8),
        ("BOROFLOAT33", 1.4714, 65.8),
        ("SAPPHIRE", 1.7682, 72.3),  # ordinary ray
        ("CAF2", 1.4338, 95.0),
        (DIAMOND, 2.4175, 55.3),
    ],
)
def test_window_materials_have_their_published_index_and_abbe_number(name, index_d, abbe_d):
    found_index, found_abbe = d_line_numbers(glass(name))
    assert found_index == pytest.approx(index_d, abs=2e-4)
    assert found_abbe == pytest.approx(abbe_d, abs=0.3)


def test_diamond_uses_its_dispersion_formula_and_says_nothing_about_its_file():
    # Optiland's own "diamond" is a table from which the Abbe number comes out as 65.6.
    assert d_line_numbers(glass(DIAMOND))[1] == pytest.approx(55.3, abs=0.2)
    assert substitution_notes([DIAMOND]) == []


def test_a_model_glass_may_be_given_at_the_e_line():
    name = model_glass_name(1.518, 41.0, E_LINE)  # immersion oil type F, ISO 8036
    assert name == "MODEL ne=1.518 Ve=41"
    assert model_glass_line(name) == E_LINE
    index_e, abbe_e = e_line_numbers(glass(name))
    assert index_e == pytest.approx(1.518, abs=1e-6)
    assert abbe_e == pytest.approx(41.0, abs=1e-3)
    # The same oil at the d line, as Cargille's Type LDF data sheet gives it.
    assert index_at(glass(name), D_LINE_UM) == pytest.approx(1.5150, abs=3e-4)
    assert material_label(name) == "Custom (ne 1.518, Ve 41)"


def test_e_line_model_glass_of_n_bk7_has_the_index_of_n_bk7():
    name = model_glass_name(1.51872, 63.96, E_LINE)  # N-BK7's numbers at the e line
    assert index_at(glass(name), D_LINE_UM) == pytest.approx(1.5168, abs=2e-4)
    assert index_at(glass(name), 1.064) == pytest.approx(index_at(glass("N-BK7"), 1.064), abs=2e-3)


# --------------------------------------------------------------------------- windows


def test_a_window_is_two_flat_faces_of_its_thickness():
    window = make_window(diameter_mm=10.0, thickness_mm=3.0, material="SILICA", z=20.0)
    assert window.thickness == pytest.approx(3.0)
    assert all(surface.is_flat for surface in window.surfaces)
    assert window.semi_aperture == 5.0
    assert window.name == "Window UV fused silica Ø10 × 3 mm"


@pytest.mark.parametrize(
    "settings",
    [
        {"diameter_mm": 0.0},
        {"thickness_mm": -1.0},
        {"material": "unobtainium"},
        {"coating": "gold paint"},
    ],
)
def test_impossible_windows_are_refused(settings):
    with pytest.raises(ValueError):
        make_window(**settings)


@pytest.mark.parametrize("material", ["N-BK7", DIAMOND])
def test_a_plate_moves_the_focus_back_by_t_times_one_minus_one_over_n(material):
    model = bench_with_paraxial_lens()
    model.autofocus()
    focus_without_mm = model.state.image_z

    thickness_mm = 5.0
    model.insert_element(model.make_window(thickness_mm=thickness_mm, material=material, z=50.0))
    model.autofocus()

    index = refractive_index(material, np.array([model.state.selected_field.wavelength_nm]))[0]
    expected_shift_mm = thickness_mm * (1.0 - 1.0 / index)
    assert model.state.image_z - focus_without_mm == pytest.approx(expected_shift_mm, abs=0.01)


def test_a_thicker_window_stays_centred_where_it_was():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(thickness_mm=2.0, z=50.0))
    model.set_window(1, 30.0, 6.0, "SILICA", "Thorlabs A")

    window = model.state.elements[1]
    assert (window.z, window.back_z) == pytest.approx((48.0, 54.0))
    assert window.window.material == "SILICA"
    assert window.semi_aperture == 15.0


def test_a_window_locked_to_the_lens_in_front_keeps_its_front_face():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(thickness_mm=2.0, z=50.0))
    model.set_gap_locked(0, True)
    model.set_window(1, 25.4, 6.0, "N-BK7", UNCOATED)
    assert model.state.elements[1].z == pytest.approx(50.0)


def test_a_window_too_thick_for_its_gap_pushes_back_the_image_plane():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(thickness_mm=2.0, z=50.0))
    model.set_window(1, 25.4, 90.0, "N-BK7", UNCOATED)
    window = model.state.elements[1]
    assert window.thickness == pytest.approx(90.0)
    assert model.state.image_z >= window.back_z + 1.0 - 1e-9


def test_only_a_window_is_edited_as_one():
    model = bench_with_paraxial_lens()
    with pytest.raises(ValueError, match="not a window"):
        model.set_window(0, 25.4, 2.0, "N-BK7", UNCOATED)


# ---------------------------------------------------------------------- transmission


def test_an_uncoated_window_reflects_as_bare_glass_at_both_faces():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(material="N-BK7", z=50.0))
    result = compute_transmission(model.state)

    index = refractive_index("N-BK7", np.array([result.wavelength_nm]))[0]
    bare = ((index - 1) / (index + 1)) ** 2
    window_faces = [loss for loss in result.surfaces if loss.element_index == 1]
    assert [loss.reflectance for loss in window_faces] == pytest.approx([bare, bare])
    assert result.notes == [] or all("Window" not in note for note in result.notes)


def test_a_coated_window_reflects_what_its_vendor_publishes():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(coating="Thorlabs A", z=50.0))
    result = compute_transmission(model.state)  # 555 nm, inside 350 to 700 nm
    window_faces = [loss for loss in result.surfaces if loss.element_index == 1]
    assert [loss.reflectance for loss in window_faces] == pytest.approx([0.005, 0.005])
    assert window_faces[0].coating == WINDOW_COATINGS["Thorlabs A"].coating


# ------------------------------------------------------------------------------ files


def test_a_window_is_saved_and_opened_with_its_spec(tmp_path):
    model = bench_with_paraxial_lens()
    custom = model_glass_name(1.5, 60.0, E_LINE)
    model.insert_element(model.make_window(18.0, 0.17, custom, "Edmund VIS 0", z=50.0))
    path = tmp_path / "window.raycrafter"
    save_project(model.state, path)

    opened = load_project(path)
    assert opened.elements == model.state.elements
    assert opened.elements[1].window.material == custom


def test_a_window_is_kept_in_a_user_part(tmp_path):
    window = make_window(thickness_mm=1.0, material=DIAMOND, coating="Thorlabs B")
    saved = save_part(UserPart(name="Diamond window", elements=[window]), tmp_path)
    assert load_part(saved).elements[0].window == window.window


def test_a_design_with_a_window_is_written_as_zmx(tmp_path):
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(material="N-BK7", z=50.0))
    path = tmp_path / "window.zmx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        save_zmx(model.state, str(path))
    assert "GLAS N-BK7" in path.read_text(encoding="utf-8")


# ----------------------------------------------------------------- rectangular ones (#23)


def test_a_rectangular_window_is_a_rectangular_lens_of_two_flat_faces():
    window = make_window(width_mm=20.0, height_mm=10.0, thickness_mm=3.0, z=20.0)
    assert (window.rectangle_mm, window.semi_aperture) == ((20.0, 10.0), 5.0)
    assert window.name == "Window N-BK7 20 × 10 × 3 mm"
    assert make_window().rectangle_mm is None  # round unless asked for


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"width_mm": 5.0}, "both a width and a height"),
        ({"width_mm": 5.0, "height_mm": 0.0}, "greater than 0 mm"),
        ({"width_mm": 5.0, "height_mm": 5.0, "diameter_mm": 5.0}, "not both"),
    ],
)
def test_impossible_rectangular_windows_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        make_window(**settings)


def test_a_window_is_made_rectangular_and_round_again_in_its_place():
    model = bench_with_paraxial_lens()
    window = model.make_window(20.0, 4.0, "SILICA", "Thorlabs A", z=50.0)
    window.tilt_x_deg = 10.0
    model.insert_element(window)

    model.set_window(1, width_mm=30.0, height_mm=12.0)
    changed = model.state.elements[1]
    assert changed.rectangle_mm == (30.0, 12.0) and changed.window == window.window
    assert (changed.z, changed.tilt_x_deg, changed.element_id) == (50.0, 10.0, window.element_id)
    model.set_window(1, height_mm=14.0, thickness_mm=2.0)  # the width is kept
    assert model.state.elements[1].rectangle_mm == (30.0, 14.0)
    model.set_window(1, coating="Thorlabs B")  # and both are
    assert model.state.elements[1].rectangle_mm == (30.0, 14.0)
    model.set_window(1, diameter_mm=25.0)
    assert model.state.elements[1].rectangle_mm is None
    assert model.state.elements[1].semi_aperture == 12.5
    with pytest.raises(ValueError, match="both a width and a height"):
        model.set_window(1, width_mm=5.0)


def test_a_rectangular_window_is_not_turned_but_resized():
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(width_mm=20.0, height_mm=10.0, z=50.0))
    with pytest.raises(ValueError, match="swap its width and height"):
        model.set_lens_rotation(1, 90.0)
    assert model.state.elements[1].rotation_deg == 0.0


def test_a_rectangular_window_is_kept_in_files(tmp_path):
    model = bench_with_paraxial_lens()
    window = model.make_window(width_mm=20.0, height_mm=10.0, z=50.0)
    model.insert_element(window)
    path = tmp_path / "plate.raycrafter"
    save_project(model.state, path)
    assert load_project(path).elements == model.state.elements
    saved = save_part(UserPart(name="Plate", elements=[window]), tmp_path)
    assert load_part(saved).elements[0].rectangle_mm == (20.0, 10.0)


def test_a_round_window_loads_with_and_without_the_rectangle_key(tmp_path):
    """A round window is saved without ``rectangle_mm``, as before there were rectangles (0.1.7
    refuses the key); development versions wrote it as null."""
    model = bench_with_paraxial_lens()
    model.insert_element(model.make_window(18.0, z=50.0))
    path = tmp_path / "round.raycrafter"
    save_project(model.state, path)
    text = path.read_text(encoding="utf-8")
    assert "rectangle_mm" not in text
    assert load_project(path).elements == model.state.elements

    with_null = json.loads(text)
    with_null["elements"][-1]["rectangle_mm"] = None
    path.write_text(json.dumps(with_null), encoding="utf-8")
    assert load_project(path).elements == model.state.elements
