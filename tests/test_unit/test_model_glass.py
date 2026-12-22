"""Tests of model glasses: glasses known only by their index and Abbe number (#177)."""

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.dispersion import compute_dispersion
from raycrafter.core.glass_path import (
    absorption_range_nm,
    has_dispersion_formula,
    refractive_index,
    substitution_notes,
)
from raycrafter.core.model_glass import (
    ZemaxModelGlass,
    d_line_numbers_of_e_line_glass,
    model_glass_index,
)
from raycrafter.core.optic_builder import glass
from raycrafter.core.prescription import (
    model_glass_name,
    model_glass_numbers,
    model_glass_offset,
    prescription_from_zmx_text,
)
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_optiland_text import raycrafter_glasses

# A biconvex singlet of a model glass, written as Zemax writes one.
SINGLET_ZMX = """VERS 101210 50 29036
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 10
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.5875618 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ INFINITY
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.02
  DISZ 5
  GLAS ___BLANK 1 0 1.56 6.4167336E+1 -9.E-4 0 0 0 0 0
  DIAM 12.7 1 0 0 1 ""
  FLAP 0 12.7 0
SURF 2
  TYPE STANDARD
  CURV -0.02
  DISZ 45
  DIAM 12.7 1 0 0 1 ""
  FLAP 0 12.7 0
SURF 3
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""


# Indices of model glasses as OpticStudio 24.1.3 reports them (``glass_indices.csv`` in each
# design's ``Zemax_reference_output`` in the ``evaluation`` repo): (nd, Vd, dPgF) and the index
# at wavelengths in um.
ZEMAX_MODEL_GLASSES = {
    # immersion_achromat_into_water, surface 4
    "water": (
        (1.333403336198941, 55.760037997626846, 0.0),
        {
            0.4861327: 1.3375690412605024,
            0.55: 1.3346798139595282,
            0.5875618: 1.3334045215033992,
            0.92: 1.3277289830212105,
        },
    ),
    # immersion_diamond_window, surface 4
    "custom 1.45, 60": (
        (1.45, 60.0, 0.0),
        {
            0.4861327: 1.4552094675668334,
            0.55: 1.451603476151897,
            0.5875618: 1.450001492397667,
            0.92: 1.4427787086516926,
        },
    ),
    # immersion_diamond_window, surface 5
    "diamond": (
        (2.417485874034979, 55.300646596668535, 0.0),
        {
            0.4861327: 2.435349590615458,
            0.55: 2.422957117743892,
            0.5875618: 2.4174909532134885,
            0.92: 2.3931989983696305,
        },
    ),
}
# paraxial_excitation_chamber, surface 3 (nd 1.56, Vd 64.167336): with its dPgF of -9e-4, and
# with it set to 0 (Zemax's own run, ``glass_indices_without_dpgf.csv``), at seven wavelengths.
PARAXIAL_CHAMBER_WAVELENGTHS_UM = (0.4861327, 0.488, 0.5461, 0.5875618, 0.633, 0.6562725, 0.92)
PARAXIAL_CHAMBER_INDICES = {
    -9e-4: (
        1.566041559588726,
        1.565896188775997,
        1.562083682290152,
        1.5600017438505505,
        1.5581399891459196,
        1.5573178477966623,
        1.5514632526978165,
    ),
    0.0: (
        1.5660438698310664,
        1.5658983327423235,
        1.5620833624177337,
        1.5600017430243975,
        1.558141357348648,
        1.5573201598568092,
        1.5514784863530453,
    ),
}
# US005899585_Example01P: (nd, Vd) of its model glasses and the index at the d line (own_fields/
# system.json), which is not exactly nd.
US005899585_D_LINE_INDICES = (
    (1.51633, 64.1, 1.5163316086918923),
    (1.70154, 41.2, 1.7015433316392223),
    (1.62299, 58.2, 1.622992126599965),
    (1.76182, 26.5, 1.7618255500636921),
    (1.63854, 55.4, 1.638542284135227),
    (1.66672, 48.3, 1.6667227181805124),
    (1.78472, 25.7, 1.7847258905326473),
    (1.58144, 40.8, 1.581442787342786),
)


def write_singlet(tmp_path, text: str = SINGLET_ZMX) -> str:
    path = tmp_path / "model_glass.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("name", list(ZEMAX_MODEL_GLASSES))
def test_a_model_glass_has_the_index_zemax_gives_it_at_every_wavelength(name):
    (index_d, abbe_d, offset), zemax_indices = ZEMAX_MODEL_GLASSES[name]
    for wavelength_um, zemax_index in zemax_indices.items():
        assert model_glass_index(index_d, abbe_d, offset, wavelength_um) == pytest.approx(
            zemax_index, abs=1e-9
        )


@pytest.mark.parametrize("offset", [-9e-4, 0.0])
def test_a_model_glass_with_a_partial_dispersion_offset_has_zemaxs_index(offset):
    zemax_indices = PARAXIAL_CHAMBER_INDICES[offset]
    ours = model_glass_index(1.56, 64.167336, offset, np.array(PARAXIAL_CHAMBER_WAVELENGTHS_UM))
    assert np.abs(ours - np.array(zemax_indices)).max() < 1e-9


def test_the_index_at_the_d_line_is_not_quite_nd_as_in_zemax():
    for index_d, abbe_d, zemax_index in US005899585_D_LINE_INDICES:
        assert model_glass_index(index_d, abbe_d, 0.0, 0.5875618) == pytest.approx(
            zemax_index, abs=1e-9
        )


def test_the_built_glass_gives_the_same_index_as_the_formula():
    material = glass(model_glass_name(1.56, 64.167336, partial_offset=-9e-4))
    assert isinstance(material, ZemaxModelGlass)
    wavelengths_um = np.array(PARAXIAL_CHAMBER_WAVELENGTHS_UM)
    ours = np.ravel(material.n(wavelengths_um))
    assert np.abs(ours - np.array(PARAXIAL_CHAMBER_INDICES[-9e-4])).max() < 1e-8  # name: 8 digits
    assert np.all(np.ravel(material.k(wavelengths_um)) == 0.0)
    assert ZemaxModelGlass.from_dict(material.to_dict()).n(0.55) == material.n(0.55)


def test_an_e_line_model_glass_has_its_index_and_abbe_number_at_the_e_line():
    index_d, abbe_d = d_line_numbers_of_e_line_glass(1.518, 44.0)
    n_e, n_f, n_c = (
        model_glass_index(index_d, abbe_d, 0.0, wavelength_um)
        for wavelength_um in (0.546074, 0.4799914, 0.6438469)
    )
    assert n_e == pytest.approx(1.518, abs=1e-9)
    assert (n_e - 1.0) / (n_f - n_c) == pytest.approx(44.0, abs=1e-6)


def test_a_model_glass_name_gives_back_its_numbers():
    name = model_glass_name(1.56, 64.167336)
    assert name == "MODEL nd=1.56 Vd=64.167336"
    assert model_glass_numbers(name) == (1.56, 64.167336)
    assert model_glass_numbers("N-BK7") is None
    assert model_glass_offset(name) == 0.0

    with_offset = model_glass_name(1.56, 64.167336, partial_offset=-9e-4)
    assert with_offset == "MODEL nd=1.56 Vd=64.167336 dPgF=-0.0009"
    assert model_glass_numbers(with_offset) == (1.56, 64.167336)
    assert model_glass_offset(with_offset) == -9e-4
    with pytest.raises(ValueError, match="index above 1"):
        model_glass_name(1.0, 64.0)


def test_a_model_glass_has_the_index_and_abbe_number_it_is_named_by():
    name = model_glass_name(1.56, 64.167336)
    index_d, index_f, index_c = refractive_index(name, [587.5618, 486.1327, 656.2725])
    assert index_d == pytest.approx(1.56, abs=1e-5)
    assert (index_d - 1.0) / (index_f - index_c) == pytest.approx(64.167336, rel=1e-3)
    assert absorption_range_nm(name) is None
    assert has_dispersion_formula(name)
    assert "estimated" in substitution_notes([name])[0]


def test_a_file_with_a_model_glass_is_imported(tmp_path):
    model = OpticalModel()
    loaded = load_zmx(write_singlet(tmp_path), model.catalog)
    lens = loaded.state.elements[0]
    assert lens.surfaces[0].material_after == "MODEL nd=1.56 Vd=64.167336 dPgF=-0.0009"
    notes = "\n".join(loaded.notes)
    assert "model glass (index 1.56" in notes and "-0.0009" in notes

    # The thick lens formula, with R = +-50 mm, t = 5 mm, n = 1.56.
    power = 0.56 * (2 / 50.0 - 0.56 * 5.0 / (1.56 * 50.0 * 50.0))
    model.state = loaded.state
    assert model.trace_fast().summary.effective_focal_length == pytest.approx(1 / power, rel=1e-5)
    transmission = compute_transmission(model.state)
    assert 0.8 < transmission.total <= 1.0  # two surfaces reflect, and nothing is known to absorb
    assert np.isfinite(compute_dispersion(model.state).gdd_fs2)


def test_a_model_glass_survives_a_project_file_and_zmx(tmp_path):
    model = OpticalModel()
    model.state = load_zmx(write_singlet(tmp_path), model.catalog).state
    project_path = tmp_path / "design.raycrafter"
    model.save_project(str(project_path))
    other = OpticalModel()
    other.load_project(str(project_path))
    assert other.state.elements[0].surfaces == model.state.elements[0].surfaces

    zmx_path = tmp_path / "again.zmx"
    model.save_zmx(str(zmx_path))
    assert "GLAS ___BLANK 1 0 1.56 64.167336 -0.0009 0" in zmx_path.read_text()
    again = load_zmx(str(zmx_path), model.catalog)
    assert (
        again.state.elements[0].surfaces[0].material_after
        == "MODEL nd=1.56 Vd=64.167336 dPgF=-0.0009"
    )


def test_a_model_glass_with_no_index_is_refused(tmp_path):
    text = SINGLET_ZMX.replace("1 0 1.56 6.4167336E+1", "1 0 0 0")
    with pytest.raises(ZmxImportError, match="after surface 1"):
        load_zmx(write_singlet(tmp_path, text), OpticalModel().catalog)


def test_fitting_a_model_glass_to_a_model_glass_gives_its_numbers_back():
    from raycrafter.core.model_glass import fit_model_glass, model_glass_index

    numbers = (1.52, 44.0, -0.01)
    found = fit_model_glass(
        lambda wavelength: model_glass_index(*numbers, wavelength),
        [0.5, 0.6, 0.9],
        (0.4861327, 0.6562725),
    )
    assert found == pytest.approx(numbers, abs=1e-6)


def test_a_lens_file_that_names_vacuum_is_read():
    """Zemax's VACUUM has an index just below 1, which Optiland 0.7.0 refuses (#528)."""
    text = "\n".join(
        [
            *("VERS 190513 80 123457", "MODE SEQ", "UNIT MM", "ENPD 10", "GCAT SCHOTT MISC"),
            *("FTYP 0 0 1 1 0 0 0", "XFLN 0", "YFLN 0", "WAVM 1 0.5876 1", "PWAV 1"),
            *("SURF 0", "  CURV 0.0", "  DISZ INFINITY", "  GLAS VACUUM"),
            *("SURF 1", "  STOP", "  CURV 0.02", "  DISZ 4", "  GLAS N-BK7"),
            *("SURF 2", "  CURV 0.0", "  DISZ 90", "  GLAS VACUUM"),
            *("SURF 3", "  CURV 0.0", "  DISZ 0", ""),
        ]
    )
    front, back = prescription_from_zmx_text(text)
    assert (front.radius, front.thickness_after) == pytest.approx((50.0, 4.0))
    assert (front.material_after, back.material_after) == ("N-BK7", "VACUUM")
    # The surface is traced with RayCrafter's own vacuum, not the index written for Optiland.
    vacuum = raycrafter_glasses(text)[2]
    assert float(np.ravel(vacuum.n(0.5876))[0]) == pytest.approx(0.999728, abs=1e-6)
