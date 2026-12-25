"""A stop on the front of the first element, with real ray aiming and an entrance pupil, an F/# or
an object-space NA (#572).

The object is at infinity or at a finite distance: Zemax's run of ``US02158507-1`` with its object
at 300 mm fills the stop in both, and its run of ``front_stop_curved_object_na`` does for an
object-space NA (tests with both files are below).

Evaluation #235, ``US02158507-1``: the stop is the curved front of the first lens, the aperture
an entrance pupil diameter (ENPD 2.032), the aiming real. Zemax aims each ray at its place on the
curved stop surface, so at 10 degrees the rim rays land at plus and minus the pupil's radius on
it. Launched over the plane of the surface's vertex (what the import did, as the file does not
float the stop), they land at -0.999 and +1.034 mm: the surface's sag moves them.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from optiland.fileio import load_zemax_file

from raycrafter.core import OpticalModel
from raycrafter.core.field_launch import pupil_points
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.stop import stop_index, stop_surface_number
from raycrafter.core.zmx_import import load_zmx

ZEMAX_FILES = Path(__file__).parents[1] / "data" / "zemax"

# A thick meniscus-like singlet, its curved front (R 5.283 mm, sag 0.22 mm at its 1.5 mm rim)
# the stop. APERTURE_LINE, OBJECT_DISTANCE and RAIM_MODE are filled in per test. Fields: 0, 7 and
# 10 degrees.
FRONT_STOP_ZMX = """VERS 260127 957 1055371 01055371
MODE SEQ
UNIT MM X W X CM MR CPMM LU
APERTURE_LINE
GCAT SCHOTT
RAIM 0 RAIM_MODE 1 1 0 1 0 0 0
FTYP 0 0 3 3 0 0 0
XFLN 0 0 0
YFLN 0 7 10
WAVM 1 0.55 1
PWAV 1
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ OBJECT_DISTANCE
SURF 1
  STOP
  TYPE STANDARD
  CURV 0.18929
  DISZ 2.5
  GLAS N-BK7 0 0 1.5 40 0 0 0 0 0 0
  DIAM 1.5 0 0 0 1 ""
  FLAP 0 1.5 0
SURF 2
  TYPE STANDARD
  CURV -0.05
  DISZ 6
  FLAP 0 1.5 0
SURF 3
  TYPE STANDARD
  CURV 0.0
  DISZ 0
"""

RIM_RADIUS_MM = 1.5
PUPIL_RADIUS_MM = 1.016  # half the entrance pupil diameter: the real marginal ray's height


def write_front_stop_file(
    tmp_path: Path,
    aperture_line: str = "ENPD 2.032",
    object_distance: str = "INFINITY",
    raim_mode: int = 2,
) -> str:
    """Write ``FRONT_STOP_ZMX`` with the aperture, the object's distance and the aiming given."""
    text = (
        FRONT_STOP_ZMX.replace("APERTURE_LINE", aperture_line)
        .replace("OBJECT_DISTANCE", object_distance)
        .replace("RAIM_MODE", str(raim_mode))
    )
    path = tmp_path / "front_stop.zmx"
    path.write_text(text, encoding="utf-8")
    return str(path)


def load_state(zmx_path: str):
    """The bench imported from a file, with its import notes."""
    loaded = load_zmx(zmx_path, OpticalModel(empty=True).catalog)
    return loaded.state, loaded.notes


def rim_rays_on_the_stop(state, field_index: int):
    """The y (mm) on the stop surface of the bottom and top rim rays (pupil y = -1 and 1) of a
    field, and the y (mm) of the same rays at the image."""
    light = state.fields[field_index]
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("line_y", 3)  # bottom, chief, top
    rays = trace_rays(optic, launch_rays(state, light, optic, pupil_x, pupil_y))
    index = stop_index(state)
    surface = state.surface_range(index)[0] + stop_surface_number(state.elements[index])
    on_stop = np.asarray(optic.surfaces.y)[surface]
    return (on_stop[0], on_stop[2]), (float(np.asarray(rays.y)[0]), float(np.asarray(rays.y)[2]))


def test_a_curved_front_stop_with_real_aiming_and_an_entrance_pupil_is_filled(tmp_path):
    # #572: the import left it unfilled, so the beams were launched over the vertex plane
    # (rim rays at -0.999188 and +1.034016 mm on the stop at 10 degrees), which is Zemax with
    # its aiming off.
    state, notes = load_state(write_front_stop_file(tmp_path))

    assert state.fields_fill_stop and state.elements[0].is_stop
    assert state.stop_fill_fraction == pytest.approx(PUPIL_RADIUS_MM / RIM_RADIUS_MM)
    assert any("real ray aiming is reproduced" in note for note in notes)
    assert not any("makes no difference" in note for note in notes)
    for field_index, angle_deg in enumerate((0.0, 7.0, 10.0)):
        assert state.fields[field_index].angle_to_axis_deg == pytest.approx(angle_deg)
        (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, field_index)
        assert bottom_mm == pytest.approx(-PUPIL_RADIUS_MM, abs=1e-6)
        assert top_mm == pytest.approx(PUPIL_RADIUS_MM, abs=1e-6)


def test_a_curved_front_stops_rays_are_those_of_optilands_real_aiming(tmp_path):
    # The same rays at the image as Optiland's, which reads the file's real aiming and aims each
    # ray at its place on the stop surface.
    path = write_front_stop_file(tmp_path)
    state, _ = load_state(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
    max_field = float(optic.fields.max_field)
    for field_index, field in enumerate(optic.fields.fields):
        _, (bottom_mm, top_mm) = rim_rays_on_the_stop(state, field_index)
        for pupil_y, got_mm in ((-1.0, bottom_mm), (1.0, top_mm)):
            optic.trace_generic(0.0, float(field.y) / max_field, 0.0, pupil_y, 0.55)
            expected_mm = float(np.asarray(optic.surfaces.y)[-1][0])
            assert got_mm == pytest.approx(expected_mm, abs=1e-5)


def test_a_curved_front_stop_with_an_f_number_is_filled_to_the_real_marginal_height(tmp_path):
    # An F/# aperture at infinity: the pupil is the real on-axis marginal ray's height at the
    # stop, which is also the radius of the rays on it.
    state, _ = load_state(write_front_stop_file(tmp_path, aperture_line="FNUM 5 0 0"))

    assert state.fields_fill_stop
    (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, 2)
    assert top_mm == pytest.approx(-bottom_mm, abs=1e-6)
    assert top_mm == pytest.approx(state.stop_fill_fraction * RIM_RADIUS_MM, rel=1e-6)
    assert 0.0 < state.stop_fill_fraction < 1.0


@pytest.mark.parametrize("raim_mode", [0, 1])
def test_a_curved_front_stop_with_paraxial_aiming_or_none_is_left_as_it_was(tmp_path, raim_mode):
    state, notes = load_state(write_front_stop_file(tmp_path, raim_mode=raim_mode))

    assert not state.fields_fill_stop
    assert state.stop_fill_fraction == 1.0


@pytest.mark.parametrize("object_distance", ["300", "-300", "20"])
def test_a_curved_front_stop_with_a_finite_object_is_filled_like_an_infinite_one(
    tmp_path, object_distance
):
    # #572, Zemax run of evaluation ``US02158507-1`` with its object at 300 mm: real aiming
    # fills the curved front stop for a finite object too. The object points (a real object) or
    # beams (a virtual one, -300) land at plus and minus the pupil's radius on the stop surface,
    # and the rays at the image are Optiland's real aiming (no Zemax run for -300).
    path = write_front_stop_file(tmp_path, object_distance=object_distance)
    state, notes = load_state(path)

    assert state.fields_fill_stop and state.elements[0].is_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    assert not any("makes no difference" in note for note in notes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        optic = load_zemax_file(path)
    max_field = float(optic.fields.max_field)
    pupil_radius_mm = state.stop_fill_fraction * RIM_RADIUS_MM
    for field_index, field in enumerate(optic.fields.fields):
        (bottom_mm, top_mm), (bottom_image_mm, top_image_mm) = rim_rays_on_the_stop(
            state, field_index
        )
        assert bottom_mm == pytest.approx(-pupil_radius_mm, abs=1e-6)
        assert top_mm == pytest.approx(pupil_radius_mm, abs=1e-6)
        for pupil_y, got_mm in ((-1.0, bottom_image_mm), (1.0, top_image_mm)):
            optic.trace_generic(0.0, float(field.y) / max_field, 0.0, pupil_y, 0.55)
            expected_mm = float(np.asarray(optic.surfaces.y)[-1][0])
            assert got_mm == pytest.approx(expected_mm, abs=1e-5)


def test_a_curved_front_stop_with_a_finite_object_and_an_f_number_is_filled(tmp_path):
    state, _ = load_state(write_front_stop_file(tmp_path, "FNUM 5 0 0", object_distance="300"))

    assert state.fields_fill_stop
    (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, 2)
    assert top_mm == pytest.approx(-bottom_mm, abs=1e-6)
    assert top_mm == pytest.approx(state.stop_fill_fraction * RIM_RADIUS_MM, rel=1e-6)
    assert 0.0 < state.stop_fill_fraction < 1.0


@pytest.mark.parametrize(
    ("medium_line", "numerical_aperture", "object_distance_mm"),
    [("", 0.05, 20.0), ("  GLAS ___BLANK 1 0 1.333 55.8 0 0 0 0 0 0\n", 0.3, 3.0)],
    ids=["air", "water"],
)
def test_a_curved_front_stop_with_an_object_space_na_is_filled_to_the_real_marginal_height(
    tmp_path, medium_line, numerical_aperture, object_distance_mm
):
    # The NA is n sin(theta) in the object's medium. The height is worked out here: where the ray
    # from the axial object point meets the sphere of the stop.
    path = write_front_stop_file(
        tmp_path, f"OBNA {numerical_aperture} 0", object_distance=f"{object_distance_mm:g}"
    )
    text = Path(path).read_text(encoding="utf-8")
    Path(path).write_text(text.replace("SURF 1\n", medium_line + "SURF 1\n"), encoding="utf-8")
    state, notes = load_state(path)

    index = medium_index(state.medium_at_source(), 550.0)
    assert (index > 1.3) == bool(medium_line)
    sine = numerical_aperture / index
    cosine = np.sqrt(1.0 - sine**2)
    sphere_radius_mm = 1.0 / 0.18929
    to_centre_mm = object_distance_mm + sphere_radius_mm
    along_ray_mm = to_centre_mm * cosine - np.sqrt(sphere_radius_mm**2 - (to_centre_mm * sine) ** 2)
    marginal_height_mm = along_ray_mm * sine

    assert state.fields_fill_stop and state.elements[0].is_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    assert state.fields[0].numerical_aperture == pytest.approx(numerical_aperture)
    for field_index in range(3):
        (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, field_index)
        assert bottom_mm == pytest.approx(-marginal_height_mm, abs=1e-5)
        assert top_mm == pytest.approx(marginal_height_mm, abs=1e-5)


@pytest.mark.parametrize("raim_mode", [0, 1])
def test_an_object_space_na_with_paraxial_aiming_or_none_is_not_filled(tmp_path, raim_mode):
    state, _ = load_state(write_front_stop_file(tmp_path, "OBNA 0.05 0", "20", raim_mode))

    assert not state.fields_fill_stop
    assert state.fields[0].numerical_aperture == pytest.approx(0.05)


def test_an_object_space_na_with_the_object_at_infinity_is_not_filled(tmp_path):
    # There is no cone of light, so no pupil can be worked out: the notes say so.
    state, notes = load_state(write_front_stop_file(tmp_path, "OBNA 0.0034 0"))

    assert not state.fields_fill_stop
    assert state.stop_fill_fraction == 1.0
    assert any("vertex" in note and "could not be worked out" in note for note in notes)


# Zemax's rays for evaluation ``front_stop_curved_object_na`` (NA 0.3, R 30 mm, the object 40 mm
# away, object points 0, 2 and 4 mm high, real aiming; run of 2026-12-25): the stop's rim rays
# from ``surfaces.csv`` (the same at all three fields), and the rays at pupil y = -1 and 1 from
# ``rays_at_image.csv``.
ZEMAX_OBJECT_NA_PUPIL_RADIUS_MM = 13.605438
ZEMAX_OBJECT_NA_RIM_RAYS_AT_THE_IMAGE_MM = [
    (12.612836690, -12.612836687),
    (8.827217640, -16.785686578),
    (5.385786605, -21.401157434),
]


def test_a_curved_front_stop_with_an_object_space_na_of_0_3_matches_zemax():
    # Unfilled, the rim rays of the 4 mm point were at -14.0210 and +13.2400 mm on the stop; the
    # paraxial marginal height is 12.5794 mm.
    state, notes = load_state(str(ZEMAX_FILES / "front_stop_curved_object_na.zmx"))

    assert state.has_finite_object and state.fields_fill_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    for field_index, (zemax_bottom_mm, zemax_top_mm) in enumerate(
        ZEMAX_OBJECT_NA_RIM_RAYS_AT_THE_IMAGE_MM
    ):
        (bottom_mm, top_mm), (bottom_image_mm, top_image_mm) = rim_rays_on_the_stop(
            state, field_index
        )
        assert bottom_mm == pytest.approx(-ZEMAX_OBJECT_NA_PUPIL_RADIUS_MM, abs=1e-5)
        assert top_mm == pytest.approx(ZEMAX_OBJECT_NA_PUPIL_RADIUS_MM, abs=1e-5)
        assert bottom_image_mm == pytest.approx(zemax_bottom_mm, abs=1e-5)
        assert top_image_mm == pytest.approx(zemax_top_mm, abs=1e-5)


# Zemax's rays for ``US02158507-1`` with its object at 300 mm and real aiming (evaluation
# ``finite_object/object_300mm_aiming_real``, OpticStudio 24.1.3, run of 2026-12-24): the files
# are the ``system.zmx`` of each run, the fields 0, 7 and 10 degrees. Values read from that run's
# ``surfaces.csv`` (the stop surface's rim rays, y min and y max) and ``rays_at_image.csv`` (the
# rays at pupil y = -1 and 1).
OBJECT_300_REAL_FILE = ZEMAX_FILES / "US02158507-1_object_300mm_real_aiming.zmx"
OBJECT_300_OFF_FILE = ZEMAX_FILES / "US02158507-1_object_300mm_aiming_off.zmx"
ZEMAX_REAL_PUPIL_RADIUS_MM = 1.016334190468
ZEMAX_OFF_RIM_RAYS_ON_THE_STOP_MM = [  # (bottom, top) for 0, 7 and 10 degrees, aiming off
    (-1.016334190468, 1.016334190468),
    (-1.004493486768, 1.028759639658),
    (-0.999500341505, 1.034375280128),
]
ZEMAX_REAL_RIM_RAYS_AT_THE_IMAGE_MM = {  # (bottom, top), aiming real
    1: (3.3201551194787595, 3.343131251037426),
    2: (4.813762232053476, 4.877621249401611),
}


def test_us02158507_with_its_object_at_300_mm_and_real_aiming_matches_zemax():
    state, notes = load_state(str(OBJECT_300_REAL_FILE))

    assert state.has_finite_object
    assert state.fields_fill_stop and state.elements[0].is_stop
    assert any("real ray aiming is reproduced" in note for note in notes)
    assert not any("makes no difference" in note for note in notes)
    for field_index in range(3):  # the first three fields are 0, 7 and 10 degrees
        (bottom_mm, top_mm), (bottom_image_mm, top_image_mm) = rim_rays_on_the_stop(
            state, field_index
        )
        assert bottom_mm == pytest.approx(-ZEMAX_REAL_PUPIL_RADIUS_MM, abs=1e-5)
        assert top_mm == pytest.approx(ZEMAX_REAL_PUPIL_RADIUS_MM, abs=1e-5)
        if field_index in ZEMAX_REAL_RIM_RAYS_AT_THE_IMAGE_MM:
            zemax_bottom_mm, zemax_top_mm = ZEMAX_REAL_RIM_RAYS_AT_THE_IMAGE_MM[field_index]
            assert bottom_image_mm == pytest.approx(zemax_bottom_mm, abs=1e-5)
            assert top_image_mm == pytest.approx(zemax_top_mm, abs=1e-5)


def test_us02158507_with_its_object_at_300_mm_and_aiming_off_is_not_filled_and_matches_zemax():
    state, _ = load_state(str(OBJECT_300_OFF_FILE))

    assert not state.fields_fill_stop
    assert state.stop_fill_fraction == 1.0
    for field_index, (zemax_bottom_mm, zemax_top_mm) in enumerate(
        ZEMAX_OFF_RIM_RAYS_ON_THE_STOP_MM
    ):
        (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, field_index)
        assert bottom_mm == pytest.approx(zemax_bottom_mm, abs=1e-6)
        assert top_mm == pytest.approx(zemax_top_mm, abs=1e-6)


def oap_file_with_real_aiming(tmp_path: Path, entrance_pupil_mm: float | None = None) -> str:
    """Thorlabs' MPD129-G01 (stop on the off-axis parabola, ENPD 22.86 mm, object at infinity)
    with the real aiming of evaluation ``oap_MPD129_real_ray_aiming`` (#463), and optionally
    another entrance pupil diameter."""
    text = (ZEMAX_FILES / "thorlabs_MPD129-G01.zmx").read_text(encoding="utf-16")
    assert "RAIM 0 0 1 1 0 0 0 0 0 1" in text
    text = text.replace("RAIM 0 0 1 1 0 0 0 0 0 1", "RAIM 0 2 1 1 0 0 0 0 0 1")
    if entrance_pupil_mm is not None:
        text = re.sub(r"ENPD \S+", f"ENPD {entrance_pupil_mm}", text, count=1)
    path = tmp_path / "oap_real_aiming.zmx"
    path.write_text(text, encoding="utf-16")
    return str(path)


@pytest.mark.parametrize("entrance_pupil_mm", [None, 20.0])
def test_an_off_axis_parabolas_real_aiming_is_still_not_reproduced(tmp_path, entrance_pupil_mm):
    # #463, Zemax run of evaluation ``oap_MPD129_real_ray_aiming``: real aiming sends each beam
    # to the parent paraboloid's vertex, off the mirror. That is not copied, whatever the
    # pupil. With the file's own pupil the real marginal height (12.716 mm) only just exceeds
    # the mirror's 12.7 mm rim, which alone keeps it unfilled; at 20 mm it is well inside, so
    # only the explicit exclusion does.
    state, notes = load_state(oap_file_with_real_aiming(tmp_path, entrance_pupil_mm))

    assert not state.fields_fill_stop
    assert state.stop_fill_fraction == 1.0
    assert any("parent paraboloid's vertex" in note for note in notes)
    assert not any("real ray aiming is reproduced" in note for note in notes)


def test_a_flat_based_asphere_front_stop_is_curved_and_filled(tmp_path):
    # A plane with aspheric terms (a Schmidt corrector's face, say) has a sag, so the vertex
    # plane is not the stop: it is filled like a curved front.
    path = write_front_stop_file(tmp_path)
    text = Path(path).read_text(encoding="utf-8")
    text = text.replace(
        "  TYPE STANDARD\n  CURV 0.18929", "  TYPE EVENASPH\n  CURV 0.0\n  PARM 2 0.01"
    )
    Path(path).write_text(text, encoding="utf-8")
    state, notes = load_state(path)

    assert state.fields_fill_stop
    assert not any("makes no difference" in note for note in notes)
    (bottom_mm, top_mm), _ = rim_rays_on_the_stop(state, 2)
    assert bottom_mm == pytest.approx(-PUPIL_RADIUS_MM, abs=1e-6)
    assert top_mm == pytest.approx(PUPIL_RADIUS_MM, abs=1e-6)


@pytest.mark.parametrize("entrance_pupil_mm", [3.2, 0.1])
def test_a_curved_front_stop_is_not_filled_to_a_pupil_the_rim_cannot_hold(
    tmp_path, entrance_pupil_mm
):
    # A pupil wider than the rim (3.2 mm against 3 mm) cannot be filled; one under the least
    # fraction RayCrafter fills (0.1 mm, 0.033 of the rim) would be widened to that. Both keep
    # the file's pupil, and the note says the aiming is not reproduced.
    state, notes = load_state(write_front_stop_file(tmp_path, f"ENPD {entrance_pupil_mm}"))

    assert not state.fields_fill_stop
    assert state.fields[0].diameter_mm == pytest.approx(entrance_pupil_mm)
    assert any("vertex" in note and "sag" in note for note in notes)
