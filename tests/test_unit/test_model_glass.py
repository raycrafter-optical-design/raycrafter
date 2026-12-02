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
from raycrafter.core.prescription import model_glass_name, model_glass_numbers
from raycrafter.core.transmission import compute_transmission
from raycrafter.core.zmx_import import ZmxImportError, load_zmx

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


def write_singlet(tmp_path, text: str = SINGLET_ZMX) -> str:
    path = tmp_path / "model_glass.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_a_model_glass_name_gives_back_its_numbers():
    name = model_glass_name(1.56, 64.167336)
    assert name == "MODEL nd=1.56 Vd=64.167336"
    assert model_glass_numbers(name) == (1.56, 64.167336)
    assert model_glass_numbers("N-BK7") is None
    with pytest.raises(ValueError, match="index above 1"):
        model_glass_name(1.0, 64.0)


def test_a_model_glass_has_the_index_and_abbe_number_it_is_named_by():
    name = model_glass_name(1.56, 64.167336)
    index_d, index_f, index_c = refractive_index(name, [587.5618, 486.1327, 656.2725])
    assert index_d == pytest.approx(1.56, abs=1e-5)
    assert (index_d - 1.0) / (index_f - index_c) == pytest.approx(64.167336, rel=0.01)
    assert absorption_range_nm(name) is None
    assert has_dispersion_formula(name)
    assert "estimated" in substitution_notes([name])[0]


def test_a_file_with_a_model_glass_is_imported(tmp_path):
    model = OpticalModel()
    loaded = load_zmx(write_singlet(tmp_path), model.catalog)
    lens = loaded.state.elements[0]
    assert lens.surfaces[0].material_after == "MODEL nd=1.56 Vd=64.167336"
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
    assert "GLAS ___BLANK 1 0 1.56 64.167336 0" in zmx_path.read_text()
    again = load_zmx(str(zmx_path), model.catalog)
    assert again.state.elements[0].surfaces[0].material_after == "MODEL nd=1.56 Vd=64.167336"


def test_a_model_glass_with_no_index_is_refused(tmp_path):
    text = SINGLET_ZMX.replace("1 0 1.56 6.4167336E+1", "1 0 0 0")
    with pytest.raises(ZmxImportError, match="after surface 1"):
        load_zmx(write_singlet(tmp_path, text), OpticalModel().catalog)
