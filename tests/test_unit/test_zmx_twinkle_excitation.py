"""The TWINKLE excitation path, imported from Zemax and compared with Zemax's own numbers.

The file is ``tests/data/zemax/twinkle_excitation.zmx``, from the evaluation repo
(``designs/from_zemax/twinkle_excitation/excitation_twinkle.ZMX``): a 4.39 mm beam through a
2 mm aperture, a galvo (22 configurations, -10 to 10 degrees) on a fold, a 2x relay, a stop on
a second fold, a 1.1 mm dichroic tilted 45 degrees by SCBD, and an ideal objective (f 7.2 mm).
It needs #205 (stop on a fold), #206 (the tilted plate) and #207 (the 2 mm aperture).

Zemax's numbers are from that design's ``Zemax_reference_output/as_authored``: the chief ray
(``configurations.csv``) and, for the RMS spot and wavefront, each angle's own ``spot.txt`` and
``wavefront_map.txt``. Not the RMS columns of ``configurations.csv``: they are over all 331 rays
of the 4.39 mm beam, while Zemax's analyses clip the beam at the 2 mm aperture.
"""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from raycrafter.core import OpticalModel
from raycrafter.core.analysis import trace_spot
from raycrafter.core.state import BeamField
from raycrafter.core.wavefront import trace_wavefronts
from raycrafter.core.zmx_import import load_zmx

EXCITATION = Path(__file__).parents[1] / "data" / "zemax" / "twinkle_excitation.zmx"

# Zemax: galvo tilt (degrees) -> ((chief ray x, y on the image, mm), RMS spot radius (um) and
# RMS wavefront (waves) over the 2 mm beam, both from the angle's own analysis windows).
ZEMAX_EXCITATION = {
    -10.0: ((0.0570, 0.4560), 0.1244, 0.0129),
    -8.0: ((0.0366, 0.3672), 0.0840, 0.0076),
    -6.0: ((0.0206, 0.2767), 0.0360, 0.0035),
    -4.0: ((0.0092, 0.1849), 0.0244, 0.0029),
    -2.0: ((0.0023, 0.0923), 0.0394, 0.0040),
    0.0: ((0.0000, -0.0008), 0.0460, 0.0045),
    2.0: ((0.0023, -0.0938), 0.0394, 0.0042),
    4.0: ((0.0092, -0.1864), 0.0243, 0.0033),
    6.0: ((0.0206, -0.2782), 0.0360, 0.0045),
    8.0: ((0.0366, -0.3687), 0.0840, 0.0084),
    10.0: ((0.0570, -0.4576), 0.1244, 0.0149),
}


def angle_to_axis_deg(tilt_deg: float) -> float:
    """The beam's angle to the axis for a galvo across a 45 degree fold (as in test_zmx_galvo)."""
    return math.degrees(math.acos(math.cos(math.radians(tilt_deg)) ** 2))


@pytest.fixture(scope="module")
def excitation():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_zmx(str(EXCITATION), OpticalModel().catalog)


def field_of_tilt(loaded, tilt_deg: float) -> BeamField:
    angle = math.copysign(angle_to_axis_deg(tilt_deg), tilt_deg)
    primary = [light for light in loaded.state.fields if light.wavelength_nm == 920.0]
    return min(primary, key=lambda beam: abs(beam.angle_deg - angle))


def test_the_excitation_file_imports_with_a_note_for_each_thing_it_changed(excitation):
    assert len([f for f in excitation.state.fields if f.wavelength_nm == 920.0]) == 20
    assert {light.diameter_mm for light in excitation.state.fields} == {2.0}  # #207
    notes = "\n".join(excitation.notes)
    assert "so the beams were made 2 mm wide" in notes
    assert "The file's stop is on this fold mirror (surface 21)" in notes  # #205
    assert 'Surfaces 34 and 35 ("dichroic")' in notes and "imported untilted" in notes  # #206
    assert "0.78 mm off the axis" in notes


@pytest.mark.parametrize("tilt_deg", sorted(ZEMAX_EXCITATION))
def test_the_excitation_spot_lands_where_zemax_puts_the_chief_ray(excitation, tilt_deg):
    spot = trace_spot(excitation.state, field_of_tilt(excitation, tilt_deg))
    weight = spot.weight / spot.weight.sum()
    centroid_x, centroid_y = np.sum(weight * spot.position_x), np.sum(weight * spot.position_y)
    (zemax_x, zemax_y), _, _ = ZEMAX_EXCITATION[tilt_deg]
    # The beam is turned into y: its spot is on y at Zemax's distance from the axis, on the same
    # side (the chief ray, not the centroid, differs from it by coma: well under 1 um here).
    # The 1.5 um allows Zemax's own 0.8 um at 0 degrees: its beam leaves the plate 0.78 mm off
    # the axis (the note), so its chief ray crosses the image plane, 7 um behind the focal plane
    # of the f = 7.2 mm objective, 0.78 / 7.2 x 7 um = 0.8 um from the axis.
    assert centroid_x == pytest.approx(0.0, abs=1e-9)
    assert math.copysign(1.0, centroid_y) == math.copysign(1.0, zemax_y) or abs(zemax_y) < 1e-3
    assert abs(centroid_y) == pytest.approx(math.hypot(zemax_x, zemax_y), abs=1.5e-3)


@pytest.mark.parametrize("tilt_deg", sorted(ZEMAX_EXCITATION))
def test_the_excitation_rms_spot_matches_zemax(excitation, tilt_deg):
    light = field_of_tilt(excitation, tilt_deg)
    _, zemax_rms_um, _ = ZEMAX_EXCITATION[tilt_deg]
    # The import's beams are round across themselves (``round_across_beam``, #208). Measured
    # differences are 1.0% at most for galvo tilts up to 8 degrees. At +-10 degrees (14 degrees to
    # the axis) RayCrafter is 4.7% high; it was 1.8% low before the beams were round across
    # themselves. There the beam is heavily vignetted in both: Zemax keeps 147 of the ~620
    # wavefront samples it keeps at other angles, RayCrafter 36 of 70 spot rays, and Zemax's
    # spot is one-sided (RMS 0.123 um in x, 0.016 in y). What cuts it is not round, so turning
    # the beam's sideways tilt into y (as the import does) changes what is cut: at 10 degrees
    # this compares vignetting, not the beam's width.
    tolerance = 0.05 if abs(tilt_deg) == 10.0 else 0.01
    spot_um = 1000.0 * trace_spot(excitation.state, light).rms_radius
    assert spot_um == pytest.approx(zemax_rms_um, rel=tolerance)


@pytest.mark.parametrize("tilt_deg", sorted(ZEMAX_EXCITATION))
def test_the_excitation_rms_wavefront_matches_zemax_to_a_few_thousandths_of_a_wave(
    excitation, tilt_deg
):
    light = field_of_tilt(excitation, tilt_deg)
    _, _, zemax_waves = ZEMAX_EXCITATION[tilt_deg]
    (wave,) = trace_wavefronts(excitation.state, [light], 64)
    # Absolute, as the values are only 0.003 to 0.015 waves. Measured differences are at most
    # 0.0038 (at -8 degrees). Zemax's is not symmetric in the angle (0.0129 at -10 degrees,
    # 0.0149 at +10) but RayCrafter's is: at +-10 degrees Zemax's wavefront grid covers only the
    # patch of the pupil that gets through (143 of 3000 points, on opposite sides), and the
    # beam's sideways (x) tilt, probably the same sign for both angles, is turned into y here
    # (a note of the import). 0.0045 waves is far under
    # the 0.07 waves of the diffraction limit. Why RayCrafter overshoots at +-6 and +-8 degrees
    # (0.0057, 0.0114 against Zemax's pair means 0.0040, 0.0080) is unexplained: not the grid
    # (32 to 256), the beam width (cos widening: +0.0004) nor the focus (no single shift fits).
    assert wave.rms_waves == pytest.approx(zemax_waves, abs=0.0045)


def test_tube_lens_rims_are_noted_for_the_galvo_beams_where_the_file_gives_them_no_aperture(
    excitation, tmp_path
):
    # The file's tube lens (surfaces 23 to 29) has floating apertures (FLAP, 25.4 mm), at which
    # Zemax vignettes the beams at +-10 degrees as RayCrafter does (its chief ray there has
    # vignette code 1 in rays_at_image.csv, and 47 of the 61 rays that pass the 2 mm aperture
    # are cut at surface 23): no note. Without them the rims are only drawn, and the galvo's
    # beams past 8 degrees reach 30 mm from the axis: the note says at which tilts (#214).
    text = EXCITATION.read_bytes().decode("utf-16").replace("\r\n", "\n")
    surfaces = re.split(r"(?=^SURF )", text, flags=re.MULTILINE)
    tube_lens = {f"SURF {number}\n" for number in range(23, 31)}
    without_apertures = "".join(
        re.sub(r"^\s*FLAP .*\n", "", block, flags=re.MULTILINE)
        if block[: block.find("\n") + 1] in tube_lens
        else block
        for block in surfaces
    )
    path = tmp_path / "no_rims.zmx"
    path.write_bytes(without_apertures.encode("utf-16"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = load_zmx(str(path), OpticalModel().catalog)
    rim_notes = [note for note in loaded.notes if "no aperture in the file" in note]
    assert len(rim_notes) == 2  # the two doublets of the tube lens
    assert all("scanning mirror tilts of -10, -9, -8, 8, 9, 10 degrees" in n for n in rim_notes)
    assert not [note for note in excitation.notes if "no aperture in the file" in note]
