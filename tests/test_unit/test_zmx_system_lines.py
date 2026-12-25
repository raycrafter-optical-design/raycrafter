"""Tests of the system settings of a ZMX file that change every number of the design
(``raycrafter.core.zmx_system_lines``): refused, or named in a warning."""

import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_import import load_zmx
from raycrafter.core.zmx_system_lines import refuse_other_units

CATALOG = OpticalModel(empty=True).catalog

# A biconvex lens of N-BK7, stopped on its front, with an object 200 mm in front of it.
LENS_FILE = """VERS 190513 80 123457 L123457
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 10
GCAT SCHOTT
RAIM 0 0 1 1 0 0 0 0 0 1
FTYP 1 0 1 1 0 0 0
XFLN 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0 0 0 0 0
  DISZ 200
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.01 0 0 0 0
  DISZ 4
  GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
  DIAM 12.7 1 0 0 1 ""
SURF 2
  TYPE STANDARD
  CURV -0.01 0 0 0 0
  DISZ 190
  DIAM 12.7 1 0 0 1 ""
SURF 3
  TYPE STANDARD
  CURV 0 0 0 0 0
  DISZ 0
  DIAM 5 0 0 0 1 ""
"""


def _notes(tmp_path, text: str) -> str:
    path = tmp_path / "lens.zmx"
    path.write_text(text)
    return "\n".join(load_zmx(str(path), CATALOG).notes)


@pytest.mark.parametrize("unit, name", [("IN", "inches"), ("CM", "centimetres")])
def test_a_file_whose_lengths_are_not_mm_is_refused(tmp_path, unit, name):
    """Read as mm, a lens in inches would be 25.4 times too small, with no sign of it."""
    path = tmp_path / "lens.zmx"
    path.write_text(LENS_FILE.replace("UNIT MM", f"UNIT {unit}"))
    with pytest.raises(ZmxImportError, match=name):
        load_zmx(str(path), CATALOG)


def test_a_file_without_a_unit_is_in_mm():
    refuse_other_units(LENS_FILE.replace("UNIT MM X W X CM MR CPMM\n", ""))


def test_a_paraxial_working_f_number_of_a_near_object_is_warned_of(tmp_path):
    working = LENS_FILE.replace("ENPD 10", "FNUM 10 1")
    assert "paraxial working F/# (10)" in _notes(tmp_path, working)

    assert "working F/#" not in _notes(tmp_path, LENS_FILE.replace("ENPD 10", "FNUM 10 0"))
    # For an object at infinity the two F-numbers are the same.
    far = working.replace("DISZ 200", "DISZ INFINITY").replace("FTYP 1", "FTYP 0")
    assert "working F/#" not in _notes(tmp_path, far)


def test_a_telecentric_object_space_is_warned_of(tmp_path):
    assert "telecentric" not in _notes(tmp_path, LENS_FILE)
    assert "telecentric" in _notes(tmp_path, LENS_FILE.replace("FTYP 1 0", "FTYP 1 1"))
