"""Tests of importing one configuration of a multi-configuration Zemax file (#524,
``raycrafter.core.zmx_configurations``)."""

from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.project_file import load_project, save_project
from raycrafter.core.state import PlacedAperture, PlacedLens
from raycrafter.core.zmx_configurations import (
    read_configurations,
    with_configuration,
)
from raycrafter.core.zmx_errors import read_zmx_text, without_air_pickups
from raycrafter.core.zmx_import import ZmxImportError, load_zmx
from raycrafter.core.zmx_reimport import reimport_original_zmx

DATA = Path(__file__).parents[1] / "data" / "zemax"

# US 5,899,585 example 1, a 28-80 mm zoom lens (Canon EF 28-80 mm): three configurations, the
# wide, middle and long ends, which move two groups (THIC 8 and 17) and resize the stop (SDIA 11).
ZOOM = DATA / "US05899585-1_zoom_lens.zmx"

# The zoom's focal length at each configuration, as the patent designs it (paraxial, mm).
ZOOM_FOCAL_LENGTHS_MM = {1: 28.97, 2: 49.96, 3: 76.96}

CATALOG = OpticalModel(empty=True).catalog

# A small file of two configurations, with a row of each operand written, one that cannot be
# written (a vignetting factor) and an unused row. Surface 5 picks up surface 4's thickness,
# surface 6 surface 3's curvature, and break 7 break 2's decentre, times -1.
SMALL_FILE = """VERS 190513 80 123457 L123457
MODE SEQ
ENPD 10
XFLN 0 0 0
YFLN 0 5 10
WAVM 1 0.55 1
WAVM 2 0.65 1
SURF 0
  TYPE STANDARD
  CURV 0.0 0 0 0 0 ""
  DISZ INFINITY
SURF 1
  TYPE STANDARD
  CURV 0.01 0 0 0 0
  DISZ  5
  GLAS  ___BLANK 1 0 1.5 60 0 0 0 0 0 0
  DIAM  12 1 0 0 1 ""
SURF 2
  TYPE COORDBRK
  CURV 0 0 0 0 0
  PARM 1 0
  PARM 3 0
  DISZ  0
SURF 3
  TYPE STANDARD
  CURV -0.01 0 0 0 0
  DISZ  20
  GLAS  N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
SURF 4
  TYPE STANDARD
  CURV 0 0 0 0 0
  DISZ  50
SURF 5
  TYPE STANDARD
  CURV 0 0 0 0 0
  DISZ  50
  PZUP 4 1 0 0
SURF 6
  TYPE STANDARD
  CURV -0.01 4 3 1 0 ""
  DISZ  1
SURF 7
  TYPE COORDBRK
  CURV 0 0 0 0 0
  PARM 1 0
  PPAR 1 2 -1.000000000000E+00 0.000000000000E+00 0
  DISZ  0
SURF 8
  TYPE STANDARD
  CURV 0 0 0 0 0
  DISZ  0
MNUM 2 1
MOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0
MOFF   0   2 "" 0 0 0 1 1 0 0.0 "" 0
THIC   4   1 5.000000000000E+01 0 0 0 1 1 0 0.0 "" 0
THIC   4   2 4.000000000000E+01 0 0 0 1 1 0 0.0 "" 0
CRVT   3   1 -1.000000000000E-02 0 0 0 1 1 0 0.0 "" 0
CRVT   3   2 -2.000000000000E-02 0 0 0 1 1 0 0.0 "" 0
CONN   3   1 0.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
CONN   3   2 -1.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
GLSS   3   1 N-BK7 0 0 0 1 1 0 0.0 "" 0
GLSS   3   2 N-SF5 0 0 0 1 1 0 0.0 "" 0
MIND   1   1 1.500000000000E+00 0 0 0 1 1 0 0.0 "" 0
MIND   1   2 1.600000000000E+00 0 0 0 1 1 0 0.0 "" 0
SDIA   1   1 1.200000000000E+01 0 0 0 1 1 0 0.0 "" 0
SDIA   1   2 9.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
PRAM   2   1 0.000000000000E+00 0 1 0 1 1 0 0.0 "" 0
PRAM   2   2 2.500000000000E-01 0 1 0 1 1 0 0.0 "" 0
APER   0   1 1.000000000000E+01 0 0 0 1 1 0 0.0 "" 0
APER   0   2 8.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
YFIE   3   1 1.000000000000E+01 0 0 0 1 1 0 0.0 "" 0
YFIE   3   2 7.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
WAVE   2   1 6.500000000000E-01 0 0 0 1 1 0 0.0 "" 0
WAVE   2   2 7.000000000000E-01 0 0 0 1 1 0 0.0 "" 0
FVCX   2   1 0.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
FVCX   2   2 2.000000000000E-01 0 0 0 1 1 0 0.0 "" 0
FVCY   2   1 0.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
FVCY   2   2 0.000000000000E+00 0 0 0 1 1 0 0.0 "" 0
"""


def _surface_line(text: str, surface: int, keyword: str, second: str | None = None) -> list[str]:
    """The words of a surface's line (the one whose second word is ``second``, if given)."""
    in_surface = False
    for line in text.splitlines():
        words = line.split()
        if not line[:1].isspace():
            in_surface = words[:2] == ["SURF", str(surface)]
        elif in_surface and words[:1] == [keyword] and (second is None or words[1] == second):
            return words
    raise AssertionError(f"surface {surface} has no {keyword} line")


def _system_line(text: str, keyword: str) -> list[str]:
    """The words of the first line of the text that starts with ``keyword``."""
    return next(line.split() for line in text.splitlines() if line.split()[:1] == [keyword])


def test_the_editor_is_read_with_its_active_configuration():
    configurations = read_configurations(read_zmx_text(ZOOM))
    assert configurations.count == 3
    assert configurations.active == 1
    assert configurations.can_choose
    assert {row.operand for row in configurations.rows} == {"SDIA", "THIC"}


def test_the_active_configuration_leaves_the_text_as_it_is():
    """The surfaces are saved in the active configuration, so importing it (the default)
    changes nothing, but for the note naming it."""
    text = read_zmx_text(ZOOM)
    for configuration in (None, 1):
        same_text, notes = with_configuration(text, configuration)
        assert same_text == text
        assert notes == [
            "The file has 3 configurations. Only configuration 1, the one its surfaces are "
            "saved in, was imported."
        ]


def test_each_operand_is_written_into_the_text():
    text, notes = with_configuration(SMALL_FILE, 2)
    assert _surface_line(text, 4, "DISZ")[1] == "40.0"
    assert _surface_line(text, 5, "DISZ")[1] == "40.0"  # it picks up surface 4's thickness
    assert _surface_line(text, 3, "CURV")[1] == "-2.000000000000E-02"
    assert _surface_line(text, 3, "CONI")[1] == "-1.000000000000E+00"  # a line added
    assert _surface_line(text, 3, "GLAS")[1] == "N-SF5"
    assert _surface_line(text, 1, "GLAS")[4] == "1.600000000000E+00"  # the model glass's index
    assert _surface_line(text, 1, "DIAM")[1] == "9.000000000000E+00"
    assert _surface_line(text, 2, "PARM", "1")[2] == "2.500000000000E-01"
    assert _surface_line(text, 7, "PARM", "1")[2] == "-0.25"  # it picks up break 2's, times -1
    assert _surface_line(text, 6, "CURV")[1] == "-0.02"  # it picks up surface 3's curvature
    assert _system_line(text, "ENPD")[1] == "8.000000000000E+00"
    assert _system_line(text, "YFLN")[3] == "7.000000000000E+00"
    assert [line for line in text.splitlines() if line.startswith("WAVM 2")] == [
        "WAVM 2 7.000000000000E-01 1"
    ]
    assert _system_line(text, "MNUM") == ["MNUM", "2", "2"]
    # Only the vignetting factor that differs from the saved configuration is named.
    assert notes == [
        "The file has 2 configurations. Only configuration 2 was imported (its surfaces are "
        "saved in configuration 1).",
        "Configuration 2 also changes FVCX 2, which RayCrafter cannot set; these are as in "
        "configuration 1.",
    ]


# Surfaces 1 and 2 are a lens; 3 to 7 pick up its values: 3 surface 1's (the curvature turned
# over), 4 surface 3's, 5 surface 2's glass (air), 6 surface 1's curvature from another column of
# the editor, 7 surface 1's, but its curvature has a row of its own. Surface 1's conic is on a line
# in the file; surface 2 has none.
PICKUP_FILE = """MODE SEQ
ENPD 10
SURF 0
  CURV 0 0 0 0 0
SURF 1
  CURV 0.02 0 0 0 0
  CONI -0.5
  GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0
  DIAM 12 1 0 0 1 ""
SURF 2
  CURV -0.01 0 0 0 0
SURF 3
  CURV -0.02 4 1 -1 0 ""
  CONI -0.5
  PKUP 1 1 0
  GLAS N-BK7 2 1 1.5168 64.17 0 0 0 0 0 0
  DIAM 12 2 1 0 1 ""
SURF 4
  CURV -0.04 4 3 2 0 ""
  CONI -0.5
  PKUP 3 1 0
  GLAS N-BK7 2 3 1.5168 64.17 0 0 0 0 0 0
  DIAM 12 2 3 0 1 ""
SURF 5
  CURV 0 0 0 0 0
  GLAS ___BLANK 2 2 1.5 40 0 0 0 0 0 0
SURF 6
  CURV 0.02 4 1 1 2 ""
SURF 7
  CURV 0.02 4 1 1 0 ""
MNUM 2 1
CRVT 1 1 0.02 0 0 0 1 1 0 0.0 "" 0
CRVT 1 2 -0.03 0 0 0 1 1 0 0.0 "" 0
CRVT 7 1 0.02 0 0 0 1 1 0 0.0 "" 0
CRVT 7 2 0.05 0 0 0 1 1 0 0.0 "" 0
CONN 1 1 -0.5 0 0 0 1 1 0 0.0 "" 0
CONN 1 2 -1 0 0 0 1 1 0 0.0 "" 0
GLSS 1 1 "N-BK7" 0 0 0 1 1 0 0.0 "" 0
GLSS 1 2 "" 0 0 0 1 1 0 0.0 "" 0
GLSS 2 1 "" 0 0 0 1 1 0 0.0 "" 0
GLSS 2 2 "N-SF5" 0 0 0 1 1 0 0.0 "" 0
SDIA 1 1 12 0 0 0 1 1 0 0.0 "" 0
SDIA 1 2 9 0 0 0 1 1 0 0.0 "" 0
"""


def test_pickups_follow_the_surface_a_configuration_changes():
    """Curvature, conic constant, glass and semi-diameter, and the pickup of a pickup (#585)."""
    text, notes = with_configuration(PICKUP_FILE, 2)
    text = without_air_pickups(text)

    for surface, curvature in ((3, 0.03), (4, 0.06), (7, 0.05)):
        assert float(_surface_line(text, surface, "CURV")[1]) == pytest.approx(curvature)
    for surface in (3, 4):
        assert float(_surface_line(text, surface, "CONI")[1]) == -1.0
        assert float(_surface_line(text, surface, "DIAM")[1]) == 9.0
        with pytest.raises(AssertionError):
            _surface_line(text, surface, "GLAS")  # now air
    assert _surface_line(text, 5, "GLAS")[1] == "N-SF5"  # was air
    # A pickup of another form is left alone, and the user is warned.
    assert _surface_line(text, 6, "CURV")[1] == "0.02"
    assert notes[1:] == [
        "The result may be wrong: configuration 2 changes surfaces that others pick up values "
        "from, and RayCrafter could not follow the curvature of surface 6. These are as in "
        "configuration 1; compare them with Zemax."
    ]


def test_a_pickup_the_saved_values_do_not_obey_is_not_followed():
    """Its line is then of a form that is not known, and a guess could be wrong."""
    text, notes = with_configuration(PICKUP_FILE.replace("CURV -0.04 4 3", "CURV -0.05 4 3"), 2)
    assert _surface_line(text, 4, "CURV")[1] == "-0.05"
    assert "the curvature of surface 4" in notes[1]


def _double_pass(tmp_path, configuration: int) -> Bench:
    """A lens whose curvatures the configurations turn over, a flat mirror behind it, and the
    lens again as pickups for the light on its way back."""
    front, back = 0.02, -0.01
    rows = "".join(
        f'CRVT {surface} {number} {sign * value} 0 0 0 1 1 0 0.0 "" 0\n'
        for surface, value in ((2, front), (3, back))
        for number, sign in ((1, 1), (2, -1))
    )
    lens = "GLAS N-BK7 {} 1.5168 64.17 0 0 0 0 0 0"
    path = tmp_path / "double_pass.zmx"
    path.write_text(
        "VERS 190513 80 123457 L123457\nMODE SEQ\nUNIT MM X W X CM MR CPMM\nENPD 4\n"
        "GCAT SCHOTT\nFTYP 0 0 1 1 0 0 0\nXFLN 0\nYFLN 0\nWAVM 1 0.55 1\nPWAV 1\n"
        "SURF 0\n  TYPE STANDARD\n  CURV 0 0 0 0 0\n  DISZ INFINITY\n"
        "SURF 1\n  STOP\n  TYPE STANDARD\n  CURV 0 0 0 0 0\n  DISZ 5\n  DIAM 2 1 0 0 1\n"
        f"SURF 2\n  TYPE STANDARD\n  CURV {front} 0 0 0 0\n  DISZ 4\n  {lens.format('0 0')}\n"
        "  DIAM 12 1 0 0 1\n"
        f"SURF 3\n  TYPE STANDARD\n  CURV {back} 0 0 0 0\n  DISZ 30\n  DIAM 12 1 0 0 1\n"
        "SURF 4\n  TYPE STANDARD\n  CURV 0 0 0 0 0\n  DISZ -30\n  GLAS MIRROR 0 0 1.5 40\n"
        "  DIAM 12 1 0 0 1\n"
        f"SURF 5\n  TYPE STANDARD\n  CURV {back} 4 3 1 0\n  DISZ -4\n  {lens.format('2 2')}\n"
        "  DIAM 12 1 0 0 1\n"
        f"SURF 6\n  TYPE STANDARD\n  CURV {front} 4 2 1 0\n  DISZ -20\n  DIAM 12 1 0 0 1\n"
        "SURF 7\n  TYPE STANDARD\n  CURV 0 0 0 0 0\n  DISZ 0\n  DIAM 12 1 0 0 1\n"
        f"MNUM 2 1\n{rows}",
        encoding="utf-16",
    )
    bench = Bench(empty=True)
    bench.load_zmx(str(path), configuration=configuration)
    return bench


@pytest.mark.parametrize("configuration, sign", [(1, 1), (2, -1)])
def test_a_double_pass_lens_is_the_same_lens_on_the_way_back(tmp_path, configuration, sign):
    """Physics check: the light meets the lens's curvatures in reverse order and turned over."""
    outward, returning = [
        element
        for element in _double_pass(tmp_path, configuration).state().elements
        if isinstance(element, PlacedLens)
    ]
    assert outward.surfaces[0].radius == pytest.approx(sign * 50.0)
    assert [surface.radius for surface in returning.surfaces] == pytest.approx(
        [-surface.radius for surface in reversed(outward.surfaces)]
    )


def test_unused_rows_do_not_stop_a_scan_being_one():
    text = read_zmx_text(DATA / "twinkle_scan_lens.zmx").replace(
        "MNUM 18 1", 'MNUM 18 1\nMOFF   0   1 "" 0 0 0 1 1 0 0.0 "" 0'
    )
    configurations = read_configurations(text)
    assert configurations.rows[0].operand == "MOFF"
    assert configurations.is_scan


def _row(operand: str, number: int, configuration: int, value: str, parameter: int = 0) -> str:
    """A row of the multi-configuration editor."""
    return f'{operand} {number} {configuration} {value} 0 {parameter} 0 1 1 1.0 0.0 0 "" 0\n'


@pytest.mark.parametrize("surface, what", [(1, "TYPE EVENASPH"), (2, "TYPE COORDBRK")])
def test_a_changed_asphere_or_a_turned_plate_is_not_a_scan(surface, what):
    """``PRAM 3`` is an asphere's r^6 coefficient, or a break's tilt; only a break beside a
    mirror is a scan. Taken for one, the user could not choose the other configurations."""
    text = (
        "SURF 0\n  TYPE STANDARD\n  DISZ INFINITY\n"
        "SURF 1\n  TYPE EVENASPH\n  PARM 3 1e-7\n  DISZ 4\n  GLAS N-BK7 0 0 1.5 64\n"
        "SURF 2\n  TYPE COORDBRK\n  PARM 3 10\n  DISZ 0\n"
        "SURF 3\n  TYPE STANDARD\n  DISZ 5\n  GLAS N-BK7 0 0 1.5 64\n"
        "SURF 4\n  TYPE STANDARD\n  DISZ 0\n"
        "MNUM 2 1\n" + _row("PRAM", surface, 1, "10", 3) + _row("PRAM", surface, 2, "25", 3)
    )
    assert f"SURF {surface}\n  {what}" in text
    assert read_configurations(text).can_choose
    changed, _notes = with_configuration(text, 2)
    assert _surface_line(changed, surface, "PARM")[2] == "25"

    # The same break in front of a mirror is a scan.
    folded = text.replace("GLAS N-BK7", "GLAS MIRROR")
    assert read_configurations(folded).is_scan == (surface == 2)


def test_a_pickup_of_another_column_is_named_not_passed_over():
    """A thickness, or a break's parameter, that picks up another column of a changed surface."""
    text = SMALL_FILE.replace("PZUP 4 1 0 0", "PZUP 4 1 0 2")
    _changed, notes = with_configuration(text, 2)
    assert any("could not follow the thickness after surface 5" in note for note in notes)
    _changed, notes = with_configuration(SMALL_FILE, 2)
    assert not any("could not follow" in note for note in notes)


def test_a_configuration_the_file_does_not_have_is_refused():
    with pytest.raises(ZmxImportError, match="no configuration 4"):
        with_configuration(read_zmx_text(ZOOM), 4)
    with pytest.raises(ZmxImportError, match="no configuration 2"):
        with_configuration(read_zmx_text(DATA / "achromat.zmx"), 2)


def test_a_scan_is_imported_whole_and_no_configuration_can_be_chosen():
    """The galvo's 22 angles become fields; choosing one of them is refused."""
    text = read_zmx_text(DATA / "twinkle_excitation.zmx")
    configurations = read_configurations(text)
    assert configurations.is_scan
    assert not configurations.can_choose
    assert with_configuration(text, 1)[0] == text
    with pytest.raises(ZmxImportError, match="scanning mirror"):
        with_configuration(text, 2)


def test_two_configurations_of_a_zoom_lens_import_with_their_own_spacings():
    """The long end moves the second group forward (THIC 8: 32.88 -> 1.31 mm), the third back
    (THIC 17: 3.01 -> 37.21 mm), and opens the stop (SDIA 11: 8.7625 -> 8.8805 mm)."""
    wide = load_zmx(str(ZOOM), CATALOG).state
    long_end = load_zmx(str(ZOOM), CATALOG, configuration=3)
    assert long_end.notes[0] == (
        "The file has 3 configurations. Only configuration 3 was imported (its surfaces are "
        "saved in configuration 1)."
    )
    zoomed = long_end.state
    # Element 4 is the fifth lens, just behind surface 8's gap.
    assert zoomed.elements[4].z - wide.elements[4].z == pytest.approx(1.31 - 32.88, abs=1e-6)
    assert zoomed.image_z - wide.image_z == pytest.approx((1.31 - 32.88) + (37.21 - 3.01), abs=1e-6)
    stops = [
        element.diameter_mm
        for element in (wide.elements[5], zoomed.elements[5])
        if isinstance(element, PlacedAperture)
    ]
    assert stops == pytest.approx([2 * 8.7625, 2 * 8.8805])
    assert zoomed.imported_from is not None and zoomed.imported_from.configuration == 3
    assert wide.imported_from is not None and wide.imported_from.configuration is None


@pytest.mark.parametrize("configuration", [1, 2, 3])
def test_each_zoom_position_has_its_focal_length_and_stays_in_focus(configuration):
    """Physics check: a zoom keeps its image in focus as it zooms. Each configuration of the
    imported bench has the patent's focal length (28.97, 49.96 and 76.96 mm, from 28 to 80 mm),
    and its paraxial marginal ray meets the axis at the file's image plane."""
    state = load_zmx(str(ZOOM), CATALOG, configuration=configuration).state
    optic = build_optic(state)
    assert float(optic.paraxial.f2()) == pytest.approx(
        ZOOM_FOCAL_LENGTHS_MM[configuration], abs=0.01
    )
    heights, _slopes = (np.ravel(each) for each in optic.paraxial.marginal_ray())
    assert abs(heights[-1]) < 0.01 * abs(heights[1])


def test_the_configuration_is_saved_and_re_imported(tmp_path):
    imported = load_zmx(str(ZOOM), CATALOG, configuration=2).state
    path = tmp_path / "zoom.raycrafter"
    save_project(imported, path)
    loaded = load_project(path)
    assert loaded.imported_from is not None and loaded.imported_from.configuration == 2
    again = reimport_original_zmx(loaded, CATALOG).state
    assert again.image_z == pytest.approx(imported.image_z)
    assert again.imported_from is not None and again.imported_from.configuration == 2


def test_a_note_names_the_values_picked_up_from_other_surfaces(tmp_path):
    """Pickups are imported with the values the file holds, without the link (#524): a note
    says so."""
    from raycrafter.core.zmx_import import _pickup_notes

    assert _pickup_notes(SMALL_FILE) == [
        "The file picks up some values from other surfaces (the thickness after surface 5, the "
        "curvature of surface 6). They were imported with their values but without the link: "
        "changing one in RayCrafter does not change the other."
    ]
    notes = load_zmx(str(DATA / "twinkle_collection.zmx"), CATALOG).notes
    assert any("the curvature of surface 8" in note for note in notes)
    assert not _pickup_notes(read_zmx_text(ZOOM))


def test_bench_and_agent_tools_take_the_configuration():
    """``Bench.from_zmx`` and the ``load_zmx`` tool import the configuration asked for, and
    refuse one the file does not have; the saved one is recorded as no choice."""
    from raycrafter.api import Bench
    from raycrafter.control.tools import DesignTools

    long_end = Bench.from_zmx(ZOOM, configuration=3)
    assert long_end._state().imported_from.configuration == 3
    assert any("Only configuration 3" in note for note in long_end._state().imported_from.notes)
    with pytest.raises(ValueError, match="no configuration 5"):
        Bench.from_zmx(ZOOM, configuration=5)

    tools = DesignTools(OpticalModel(empty=True))
    design = tools.load_zmx(str(ZOOM), configuration=2)
    assert any("Only configuration 2" in note for note in design["notes"])
    assert tools.model.state.imported_from.configuration == 2
    tools.load_zmx(str(ZOOM), discard_unsaved=True, configuration=1)  # the saved one
    assert tools.model.state.imported_from.configuration is None
    with pytest.raises(ValueError, match="no configuration 0"):
        tools.load_zmx(str(ZOOM), discard_unsaved=True, configuration=0)


def test_a_project_of_an_ordinary_import_has_no_configuration_key(tmp_path):
    """So that RayCrafter 0.1.7 still opens it."""
    import json

    path = tmp_path / "achromat.raycrafter"
    save_project(load_zmx(str(DATA / "achromat.zmx"), CATALOG).state, path)
    assert "configuration" not in json.loads(path.read_text())["imported_from"]
    assert load_project(path).imported_from.configuration is None


def test_a_galvo_held_at_a_chosen_configurations_angle_says_which(tmp_path):
    """Configurations that also change something else are not a scan: one is imported, and the
    galvo's angle is that configuration's, its return break following it (PPAR)."""
    text = read_zmx_text(DATA / "twinkle_scan_lens.zmx").replace(
        "MNUM 18 1",
        "MNUM 18 1\n"
        + "\n".join(f'FVCX   1 {number:3d} 0.1 0 0 0 1 1 0 0.0 "" 0' for number in range(1, 19)),
    )
    path = tmp_path / "galvo.zmx"
    path.write_text(text, encoding="utf-8")
    notes = load_zmx(str(path), CATALOG, configuration=2).notes
    assert any("Only configuration 2 was imported" in note for note in notes)
    assert any(
        "only the scanning mirror's angle in configuration 2 (-8 degrees)" in note for note in notes
    )
