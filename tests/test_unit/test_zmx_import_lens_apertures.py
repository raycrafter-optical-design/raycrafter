"""Tests that an imported lens keeps each surface's own clear aperture (#148).

The files are SCANNER_ZMX of ``test_zmx_import`` with the lens changed: a 4 mm beam enters a
thick N-BK7 lens (front R = 10 mm, 15 mm thick) whose glass is in no catalogue lens. The beam
is half as high at the back as at the front, since the front surface converges it strongly.
"""

import warnings
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_spot
from raycrafter.core.state import PlacedLens
from raycrafter.core.zmx_import import floating_aperture, load_zmx
from raycrafter.core.zmx_import_surfaces import SurfaceExtras
from tests.test_unit.test_zmx_import import SCANNER_ZMX

FRONT_AND_BACK = """SURF 2
  TYPE STANDARD
  CURV 0.1
  DISZ 15
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
{front}SURF 3
  TYPE STANDARD
  CURV -0.02
  DISZ 30
{back}"""


def write_lens_zmx(tmp_path, front: str = "", back: str = "") -> str:
    """The scanner file with the thick lens, with these lines (CLAP, DIAM ...) on its faces."""
    start = SCANNER_ZMX.index("SURF 2")
    end = SCANNER_ZMX.index("SURFACES_AFTER_LENS")
    lens = FRONT_AND_BACK.format(
        front="".join(f"  {line}\n" for line in front.splitlines()),
        back="".join(f"  {line}\n" for line in back.splitlines()),
    )
    text = SCANNER_ZMX[:start] + lens + SCANNER_ZMX[end:]
    text = text.replace("SURFACES_AFTER_LENS\n", "").replace("IMAGE_NUMBER", "4")
    zmx_path = tmp_path / "thick_lens.zmx"
    zmx_path.write_text(text, encoding="utf-8")
    return str(zmx_path)


def load_lens(tmp_path, front: str = "", back: str = ""):
    loaded = load_zmx(write_lens_zmx(tmp_path, front, back), OpticalModel().catalog)
    return loaded, loaded.state.elements[0]


def share_through_in_raycrafter(state) -> float:
    """The share of the on-axis beam's rays that reach the image, of those an open lens passes."""
    lens = state.elements[0]
    open_lens = replace(
        lens,
        surfaces=[replace(surface, semi_aperture_mm=None) for surface in lens.surfaces],
        semi_aperture=100.0,
    )
    open_state = replace(state, elements=[open_lens])
    return (
        trace_spot(state, state.fields[0]).pattern_rays_through
        / trace_spot(open_state, state.fields[0]).pattern_rays_through
    )


def share_through_in_optiland(zmx_path: str) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(zmx_path)
    optic.trace(0.0, 0.0, 0.55, 20, "hexapolar")
    return float((np.asarray(optic.surfaces.intensity)[-1] > 0).mean())


def test_each_surface_keeps_its_own_aperture_and_clips_the_beam_as_zemax_does(tmp_path):
    # Front 3 mm (the 2 mm radius beam passes), back 0.7 mm: it blocks rays that are higher
    # than 1.4 mm at the front, about half of the beam by area.
    zmx_path = write_lens_zmx(tmp_path, front="FLAP 0 3 0", back="FLAP 0 0.7 0")
    loaded = load_zmx(zmx_path, OpticalModel().catalog)
    lens = loaded.state.elements[0]
    assert lens.part_number == "Imported lens 1"
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [3.0, 0.7]
    assert lens.semi_aperture == 3.0  # the widest of its surfaces
    assert lens.surface_semi_apertures_mm() == [3.0, 0.7]

    expected = share_through_in_optiland(zmx_path)
    assert 0.3 < expected < 0.7
    assert share_through_in_raycrafter(loaded.state) == pytest.approx(expected, abs=0.08)

    # The old rule, one size for the lens (the smallest aperture), would also have blocked
    # the beam at the front face, where it is 2 mm high: a quarter of the share Zemax gets.
    one_size = replace(
        lens,
        surfaces=[replace(surface, semi_aperture_mm=None) for surface in lens.surfaces],
        semi_aperture=0.7,
    )
    old_share = share_through_in_raycrafter(replace(loaded.state, elements=[one_size]))
    assert old_share < 0.6 * expected


def test_a_surface_without_an_aperture_has_the_lens_size_which_is_the_widest(tmp_path):
    # An aperture on the front only: the back is as wide as the front, or as wide as the file
    # draws it (DIAM) if that is wider.
    _, lens = load_lens(tmp_path, front="CLAP 0 5 0")
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [5.0, None]
    assert lens.semi_aperture == 5.0

    _, lens = load_lens(tmp_path, front="CLAP 0 5 0", back='DIAM 7 0 0 0 1 ""')
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [5.0, None]
    assert lens.semi_aperture == 7.0

    # A drawn size narrower than the file's aperture does not narrow the lens.
    _, lens = load_lens(tmp_path, front="CLAP 0 5 0", back='DIAM 3 0 0 0 1 ""')
    assert lens.semi_aperture == 5.0


def test_a_lens_with_no_aperture_has_one_size_as_before(tmp_path):
    _, lens = load_lens(tmp_path, front='DIAM 6 0 0 0 1 ""', back='DIAM 4 0 0 0 1 ""')
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [None, None]
    assert lens.semi_aperture == 6.0


def test_the_note_names_the_surface_without_an_aperture_where_rays_are_blocked(tmp_path):
    # The back has no aperture and is drawn 0.5 mm wide; the beam is 1 mm high there.
    loaded, _ = load_lens(tmp_path, front="CLAP 0 0.5 0", back='DIAM 0.5 0 0 0 1 ""')
    assert not any("Surface 3 of Imported lens 1" in note for note in loaded.notes)  # size 0.5

    loaded, lens = load_lens(tmp_path, front="CLAP 0 3 0", back="")
    assert lens.semi_aperture == 3.0
    # Rays reach 1 mm at the back: inside the 3 mm size, so nothing to report.
    assert not any("no aperture in the file" in note for note in loaded.notes)

    loaded, lens = load_lens(tmp_path, front="CLAP 0 0.8 0", back="")
    note = next(note for note in loaded.notes if "no aperture in the file" in note)
    assert note.startswith("Surface 3 of Imported lens 1 has no aperture in the file")


def test_an_annular_aperture_on_a_lens_surface_is_reported_not_silently_opened(tmp_path):
    loaded, lens = load_lens(tmp_path, front="CLAP 1 3 0")
    assert lens.surfaces[0].semi_aperture_mm == 3.0
    assert any(
        "Surface 2 of Imported lens 1 has an annular aperture" in note
        and "the middle 2 mm the file blocks is open" in note
        for note in loaded.notes
    )


def test_an_obscuration_on_a_lens_surface_is_reported_as_left_out(tmp_path):
    loaded, lens = load_lens(tmp_path, front="CLAP 0 3 0\nOBSC 0 1 0")
    assert any(
        "has a circular obscuration, which RayCrafter cannot import" in n for n in loaded.notes
    )
    assert isinstance(lens, PlacedLens)


# ------------------------------------------------- floating apertures from a fixed DIAM (#223)


def test_a_fixed_diam_on_a_lens_face_is_a_floating_aperture_that_clips_like_a_flap(tmp_path):
    # Zemax holds a floating aperture of radius DIAM on a face whose DIAM line has 1 as its
    # second word and that has no aperture line (US005899585, whose prescription says so).
    floating, lens = load_lens(tmp_path, front='DIAM 3 1 0 0 1 ""', back='DIAM 0.7 1 0 0 1 ""')
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [3.0, 0.7]
    assert lens.semi_aperture == 3.0
    assert not any("no aperture in the file" in note for note in floating.notes)

    flap, _ = load_lens(tmp_path, front="FLAP 0 3 0", back="FLAP 0 0.7 0")
    expected = share_through_in_raycrafter(flap.state)
    assert 0.3 < expected < 0.7
    assert share_through_in_raycrafter(floating.state) == pytest.approx(expected, abs=1e-9)


def test_an_automatic_diam_or_an_aperture_line_wins_over_a_floating_aperture(tmp_path):
    # A second word of 0 (automatic semi-diameter) holds no aperture; a CLAP is the aperture.
    _, lens = load_lens(tmp_path, front='DIAM 3 0 0 0 1 ""', back='DIAM 0.7 1 0 0 1 ""')
    assert [surface.semi_aperture_mm for surface in lens.surfaces] == [None, 0.7]
    assert lens.semi_aperture == 3.0

    _, lens = load_lens(tmp_path, front='CLAP 0 5 0\nDIAM 7 1 0 0 1 ""')
    assert lens.surfaces[0].semi_aperture_mm == 5.0


def test_a_stop_is_given_no_floating_aperture():
    extras = SurfaceExtras(semi_diameter_mm=8.76, fixed_semi_diameter=True)
    assert floating_aperture(SimpleNamespace(is_stop=False), extras).semi_aperture_mm == 8.76
    assert floating_aperture(SimpleNamespace(is_stop=True), extras) is None
    assert floating_aperture(SimpleNamespace(), SurfaceExtras(semi_diameter_mm=8.76)) is None
