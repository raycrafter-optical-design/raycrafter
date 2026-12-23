"""The coating the user gives a lens the catalogue does not know (#316)."""

import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.instruments import edit_problem
from raycrafter.core.lens_coating import (
    FIXED_REFLECTANCE,
    MGF2,
    UNKNOWN,
    coating_problem,
    coating_text,
    make_coating,
    mgf2_index,
    quarter_wave_thickness_nm,
    thin_film_reflectance,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.project_elements import element_from_dict, element_to_dict
from raycrafter.core.state import PlacedLens, state_from_dict, state_to_dict
from raycrafter.core.transmission import (
    CEMENTED,
    COATED,
    IMMERSED,
    UNCOATED_SURFACE,
    fresnel_reflectance,
)
from raycrafter.core.zmx_left_out import left_out_of_zmx
from raycrafter.lenscatalog.catalog import UNCOATED
from raycrafter.report.glass_report import coating_text as report_text

OBJECTIVE = "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"  # the 20x 0.94 W of US 6,501,603
WAVELENGTH_NM = 550.0


def doublet(z: float = 50.0) -> PlacedLens:
    """An imported cemented doublet, which no catalogue has."""
    surfaces = [
        LensSurface(60.0, 6.0, "N-BK7"),
        LensSurface(-50.0, 3.0, "N-SF11"),
        LensSurface(-200.0, 0.0, "air"),
    ]
    return PlacedLens("Imported lens 1", surfaces, 10.0, z)


def singlet(z: float = 80.0) -> PlacedLens:
    surfaces = [LensSurface(80.0, 4.0, "N-BK7"), LensSurface(-80.0, 0.0, "air")]
    return PlacedLens("Imported lens 2", surfaces, 10.0, z)


@pytest.fixture
def model() -> OpticalModel:
    """An imported doublet and singlet in one narrow beam at 550 nm."""
    model = OpticalModel(empty=True)
    model.append_element(doublet())
    model.append_element(singlet())
    model.set_field_value(0, "diameter_mm", 2.0)
    model.set_field_value(0, "wavelength_nm", WAVELENGTH_NM)
    return model


def film(glass_index: float, wavelength_nm: float, thickness_nm: float) -> float:
    return float(thin_film_reflectance(1.0, 1.38, glass_index, wavelength_nm, thickness_nm))


# ------------------------------------------------------------------ the single layer


def test_a_quarter_wave_layer_reflects_as_its_known_formula_says():
    """R = ((n0 ns - n1^2) / (n0 ns + n1^2))^2 at the design wavelength: 1.3 % on N-BK7, and
    almost nothing on glass whose index is the square of the film's."""
    thickness_nm = 550.0 / (4.0 * 1.38)
    bk7 = float(refractive_index("N-BK7", 550.0)[0])
    expected = ((bk7 - 1.38**2) / (bk7 + 1.38**2)) ** 2
    assert film(bk7, 550.0, thickness_nm) == pytest.approx(expected)
    assert expected == pytest.approx(0.0126, abs=2e-4)
    assert film(1.38**2, 550.0, thickness_nm) == pytest.approx(0.0, abs=1e-12)
    assert film(1.9, 550.0, thickness_nm) < 1e-5


def test_a_half_wave_layer_reflects_as_bare_glass():
    thickness_nm = 550.0 / (4.0 * 1.38)  # a half wave at 275 nm
    assert film(1.52, 275.0, thickness_nm) == pytest.approx(fresnel_reflectance(1.0, 1.52))


def test_a_layer_agrees_with_its_characteristic_matrix_and_from_either_side():
    glass_index, wavelength_nm, thickness_nm = 1.7, 800.0, 100.0
    phase = 2.0 * np.pi * 1.38 * thickness_nm / wavelength_nm
    matrix = np.array(
        [
            [np.cos(phase), 1j * np.sin(phase) / 1.38],
            [1j * 1.38 * np.sin(phase), np.cos(phase)],
        ]
    )
    field, admittance = matrix @ np.array([1.0, glass_index])
    expected = abs((field - admittance) / (field + admittance)) ** 2
    assert film(glass_index, wavelength_nm, thickness_nm) == pytest.approx(expected)
    turned = thin_film_reflectance(glass_index, 1.38, 1.0, wavelength_nm, thickness_nm)
    assert turned == pytest.approx(expected)


def test_the_films_index_is_magnesium_fluorides():
    assert mgf2_index(np.array([550.0]))[0] == pytest.approx(1.3785, abs=2e-4)
    assert quarter_wave_thickness_nm(550.0) == pytest.approx(99.7, abs=0.1)
    # Beyond the data, the index at the nearer end
    assert mgf2_index(np.array([100.0, 9000.0])) == pytest.approx(
        mgf2_index(np.array([200.0, 7000.0]))
    )


# ------------------------------------------------------------------ the transmission


@pytest.mark.parametrize(
    ("coating", "expected"),
    [(None, 0.452), (make_coating(UNCOATED), 0.452), (make_coating(MGF2, 520.0), 0.79)],
)
def test_the_patent_objective_passes_what_the_issue_says(coating, expected):
    """The figures of #316 at 520 nm, with the objective's front in water."""
    model = OpticalModel(empty=True)
    model.add_lens(OBJECTIVE)
    model.set_field_value(0, "wavelength_nm", 520.0)
    model.set_field_value(0, "diameter_mm", 1.0)
    model.set_gap_medium(SOURCE_GAP_INDEX, "WATER")  # as listed, its front faces the source
    model.set_lens_coating(0, coating)
    assert model.compute_transmission().total == pytest.approx(expected, abs=0.002)


def test_only_the_faces_in_air_are_coated(model):
    model.set_gap_medium(0, "WATER")  # between the doublet and the singlet
    model.set_lens_coating(0, make_coating(FIXED_REFLECTANCE, reflectance_percent=1.5))
    result = model.compute_transmission()
    faces = [each for each in result.surfaces if each.element_index == 0]
    assert [face.kind for face in faces] == [COATED, CEMENTED, IMMERSED]
    assert faces[0].reflectance == pytest.approx(0.015)
    glass, water = (refractive_index(name, WAVELENGTH_NM)[0] for name in ("N-SF11", "WATER"))
    assert faces[2].reflectance == pytest.approx(fresnel_reflectance(glass, water))
    assert any("a face in a medium is taken to be uncoated" in note for note in result.notes)


@pytest.mark.parametrize(
    ("coating", "kind", "text"),
    [
        (None, UNCOATED_SURFACE, "Assumed uncoated (coating unknown)"),
        (make_coating(UNCOATED), UNCOATED_SURFACE, "Uncoated"),
        (make_coating("thorlabs a"), COATED, "Thorlabs A: 350-700 nm"),
        (make_coating("Thorlabs C"), UNCOATED_SURFACE, "taken as uncoated"),  # out of its range
        (make_coating(MGF2), COATED, "MgF2, quarter wave at 550 nm"),
        (
            make_coating(FIXED_REFLECTANCE, reflectance_percent=0.25),
            COATED,
            "0.25% reflected per face",
        ),
    ],
)
def test_the_coating_is_named_and_counted(model, coating, kind, text):
    model.set_lens_coating(1, coating)
    result = model.compute_transmission()
    faces = [each for each in result.surfaces if each.element_index == 1]
    assert {face.kind for face in faces} == {kind}
    assert text in report_text(faces)
    # The vendor's limit is an assumption only a vendor's coating makes.
    has_limit_note = any("published limit" in note for note in result.notes)
    assert has_limit_note == (text == "Thorlabs A: 350-700 nm")


def test_the_spectrum_agrees_with_the_transmission_at_each_wavelength(model):
    model.set_lens_coating(0, make_coating(MGF2))
    spectrum = model.compute_transmission_spectrum()
    for wavelength_nm in (420.0, 550.0, 900.0):
        at_design = float(np.interp(wavelength_nm, spectrum.wavelengths_nm, spectrum.surfaces))
        model.set_field_value(0, "wavelength_nm", wavelength_nm)
        surfaces = model.compute_transmission().surfaces
        assert at_design == pytest.approx(np.prod([1 - each.reflectance for each in surfaces]))


def test_turning_a_coated_lens_round_changes_nothing(model):
    model.set_lens_coating(0, make_coating(MGF2))
    before = model.compute_transmission().total
    model.flip_lens(0)
    assert model.compute_transmission().total == pytest.approx(before, rel=1e-6)


# ------------------------------------------------------------------ which lenses


def test_a_catalogue_lens_keeps_its_own_coating():
    model = OpticalModel(empty=True)
    model.add_lens("ACT508-200-A")
    assert "gives the coating" in coating_problem(model.state.elements[0], model.catalog)
    before = model.compute_transmission().total
    with pytest.raises(ValueError, match="The catalogue gives the coating"):
        model.set_lens_coating(0, make_coating(MGF2))
    # Nor does one from a file count
    model.state.elements[0].coating = make_coating(FIXED_REFLECTANCE, reflectance_percent=50.0)
    assert model.compute_transmission().total == before
    assert coating_text(model.state.elements[0], model.catalog) == "A: 350-700 nm"


def test_what_is_not_a_lens_of_real_glass_has_none_to_set():
    model = OpticalModel(empty=True)
    model.append_element(model.make_paraxial_lens(50.0))
    model.append_element(model.make_window())
    model.append_element(model.make_aperture(0.0))
    model.append_element(model.make_mirror(0.0))
    for index, reason in enumerate(("real glass", "is a window", "real glass", "real glass")):
        with pytest.raises(ValueError, match=reason):
            model.set_lens_coating(index, make_coating(UNCOATED))
        assert coating_text(model.state.elements[index], model.catalog) is None


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("Magic",), "not a lens coating"),
        ((FIXED_REFLECTANCE,), "from 0 to 100 %"),
        ((FIXED_REFLECTANCE, None, 101.0), "from 0 to 100 %"),
        ((FIXED_REFLECTANCE, None, float("nan")), "from 0 to 100 %"),
        ((MGF2, 20.0), "design wavelength from"),
        ((UNCOATED, 550.0), "goes only with"),
        ((MGF2, 550.0, 1.0), "goes only with"),
        ((UNKNOWN, 550.0), "goes only with"),
    ],
)
def test_a_coating_that_makes_no_sense_is_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        make_coating(*arguments)


def test_a_whole_assembly_gets_the_coating_where_it_can():
    model = OpticalModel(empty=True)
    model.append_element(doublet())
    model.append_element(singlet())
    model.add_lens("LA1509-A")
    model.append_element(model.make_window())
    model.make_assembly(0, 3)
    coating = make_coating(MGF2, 600.0)
    model.set_lens_coating(2, coating, whole_assembly=True)  # asked of the catalogue lens
    assert [lens.coating for lens in model.state.lenses] == [coating, coating, None, None]
    model.split_assembly(0)
    assert [lens.coating for lens in model.state.lenses] == [coating, coating, None, None]
    model.set_lens_coating(0, None)
    assert model.state.elements[0].coating is None


# ------------------------------------------------------------------ keeping it

ALL_KINDS = [
    None,
    make_coating(UNCOATED),
    make_coating("Edmund VIS 0"),
    make_coating(MGF2, 532.5),
    make_coating(FIXED_REFLECTANCE, reflectance_percent=0.3),
]


@pytest.mark.parametrize("coating", ALL_KINDS)
def test_it_survives_files_parts_and_other_processes(model, coating, tmp_path):
    model.set_lens_coating(0, coating)
    model.save_project(tmp_path / "design.raycrafter")
    opened = OpticalModel(empty=True)
    opened.load_project(tmp_path / "design.raycrafter")
    assert opened.state.elements[0].coating == coating
    assert opened.state.elements[1].coating is None

    copied = state_from_dict(json.loads(json.dumps(state_to_dict(model.state))))
    assert copied.elements[0].coating == coating

    model.parts_folder = tmp_path / "parts"
    model.save_user_part(0, "My doublet")
    assert model.user_part("My doublet").elements[0].coating == coating


def test_a_file_from_before_the_coatings_opens(model):
    data = element_to_dict(model.state.elements[0])
    del data["coating"]
    assert element_from_dict(data, "element 0").coating is None


@pytest.mark.parametrize(
    "bad",
    [
        "Uncoated",
        {"kind": "Magic", "design_wavelength_nm": None, "reflectance_percent": None},
        {"kind": MGF2, "design_wavelength_nm": None, "reflectance_percent": None},
        {"kind": MGF2},
    ],
)
def test_a_file_with_a_coating_that_makes_no_sense_is_refused(model, bad):
    data = {**element_to_dict(model.state.elements[0]), "coating": bad}
    with pytest.raises(ValueError, match="element 0"):
        element_from_dict(data, "element 0")


def test_undo_plossl_and_named_designs_keep_it_and_a_replacement_brings_its_own(model):
    coating = make_coating(MGF2)
    model.record_undo_step()
    model.set_lens_coating(0, coating)
    model.record_undo_step()
    model.undo()
    assert model.state.elements[0].coating is None
    model.redo()
    assert model.state.elements[0].coating == coating

    model.add_named_design("Coated")
    model.set_lens_coating(0, None)
    assert model.design_is_edited()
    model.add_named_design("Bare")
    model.choose_named_design("Coated")
    assert model.state.elements[0].coating == coating

    model.replace_lens(0, model.make_lens("ACT508-200-A"))
    assert model.state.elements[0].coating is None

    model.set_lens_coating(1, coating)
    model.make_plossl(1)
    assert [lens.coating for lens in model.state.lenses[1:]] == [coating, coating]


def test_an_instruments_lens_keeps_its_coating_when_rebuilt(tmp_path):
    model = OpticalModel(empty=True)
    model.add_instrument("refractor", {})
    index = next(
        index
        for index, element in enumerate(model.state.elements)
        if coating_problem(element, model.catalog) is None
    )
    coating = make_coating(MGF2)
    uncoated = state_from_dict(state_to_dict(model.state))
    model.set_lens_coating(index, coating)  # not refused, as an edit of its glass would be
    assert edit_problem(uncoated, model.state) is None
    model.set_instrument_inputs(index, {"aperture_in": 3.5})
    assert model.state.elements[index].coating == coating

    model.parts_folder = tmp_path
    model.save_user_part(index, "My telescope")
    assert model.user_part("My telescope").elements[index].coating == coating


def test_a_zmx_file_leaves_it_out_and_says_so(model, tmp_path):
    before = left_out_of_zmx(model.state)
    model.set_lens_coating(0, make_coating(UNCOATED))
    assert left_out_of_zmx(model.state) == before  # nothing the file would show differently
    model.set_lens_coating(0, make_coating("Thorlabs A"))
    assert left_out_of_zmx(model.state) == [*before, "the coatings given to lenses"]
    model.save_zmx(tmp_path / "design.zmx")
    imported = OpticalModel(empty=True)
    imported.load_zmx(tmp_path / "design.zmx")
    assert all(lens.coating is None for lens in imported.state.lenses)
    # It changes no rays, so the imported design still counts as the file's.
    imported.set_lens_coating(0, make_coating(MGF2))
    assert imported.state.modified_since_import() is False


# ------------------------------------------------------------------ scripts and agents


def test_scripts_and_agents_set_and_see_it():
    bench = Bench(empty=True)
    lens = bench.add_lens(OBJECTIVE)
    assert (lens.coating, lens.can_set_coating) == ("Unknown", True)
    bench.set_lens_coating(lens.id, "mgf2", design_wavelength_nm=520)
    assert bench.elements[0].coating == "MgF2, quarter wave at 520 nm"
    bench.set_lens_coating(0, "Unknown")
    assert bench.elements[0].coating == "Unknown"
    catalogue_lens = bench.add_lens("LA1509")
    assert (catalogue_lens.coating, catalogue_lens.can_set_coating) == ("Uncoated", False)

    model = OpticalModel(empty=True)
    model.append_element(doublet())
    model.append_element(model.make_window(coating="Thorlabs A"))
    design = DesignTools(model).set_lens_coating(0, FIXED_REFLECTANCE, reflectance_percent=1.0)
    assert design["elements"][0]["coating"] == "1% reflected per face"
    window = design["elements"][1]
    assert window["coating"] is None and window["can_set_coating"] is False
