"""The Ross-type coma corrector of the Other catalogue (#397), and lens-vault's numbers for it.

lens-vault stores the corrector with the 200 mm f/4 paraboloid it was designed for, as one
folded Zemax file; the catalogue ships its two lenses alone, unfolded
(``other.corrector_lenses_record``). Put back behind that paraboloid on the bench, at the
spacing the record gives, they must reproduce lens-vault's checks: the system's focal length,
the coma at 0.5 degrees with and without the corrector, and the spherical aberration the
paraboloid leaves on the axis at best focus.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from raycrafter.api import Bench
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields_reporting, trace_reference_rays
from raycrafter.core.state import BeamField
from raycrafter.lenscatalog import other
from raycrafter.lenscatalog.catalog import (
    COMA_CORRECTORS,
    PROVENANCE_MEANINGS,
    read_packaged_catalog,
)

PART_NUMBER = "ROSS-CC-F4"
D_LINE_NM = 587.5618
MIRROR_Z_MM = 100.0
EDGE_OF_FIELD_DEG = 0.5
# Words no published text about the corrector may hold (Rob, 2026-12-16): it has no licence,
# and one word is never used at all. Joined from pieces so that this file does not spell it.
FORBIDDEN_WORDS = ("licence", "license", "text" + "book")


@pytest.fixture(scope="module")
def record() -> dict:
    """The packaged record of the corrector."""
    return read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"][PART_NUMBER]


def paraboloid_bench(record: dict) -> Bench:
    """The record's paraboloid (the stop, filled) on an empty bench, light at the d line."""
    stated = record["coma_corrector"]
    bench = Bench(empty=True)
    mirror = bench.add_mirror(
        z_mm=MIRROR_Z_MM,
        radius_mm=2.0 * stated["mirror_focal_length_mm"],  # concave
        conic=stated["mirror_conic"],
        diameter_mm=stated["mirror_diameter_mm"],
    )
    bench.set_stop(mirror.index)
    bench.set_field_wavelengths([D_LINE_NM])
    bench.set_fields_fill_stop(True)
    return bench


def corrected_bench(record: dict) -> Bench:
    """The paraboloid with the corrector in front of its focus, at the record's spacing, and
    the image where the design puts it."""
    stated = record["coma_corrector"]
    bench = paraboloid_bench(record)
    focus_z_mm = MIRROR_Z_MM + stated["mirror_focal_length_mm"]
    corrector = bench.add_lens(
        PART_NUMBER, front_z_mm=focus_z_mm - stated["corrector_to_mirror_focus_mm"], vendor="Other"
    )
    bench.set_image_z(corrector.back_z_mm + stated["back_focus_mm"])
    return bench


def tangential_coma_um(bench: Bench, angle_deg: float) -> float:
    """The mean image height of the upper and lower marginal rays less the chief ray's (um),
    for a beam filling the stop at ``angle_deg``: lens-vault's measure. Defocus and spherical
    aberration move the two marginal rays equally and oppositely, so it is coma alone."""
    state = bench._state()
    optic = build_optic(state)
    pupil_x = np.zeros(3)
    pupil_y = np.array([0.0, 1.0, -1.0])  # chief, upper and lower marginal rays
    beam = BeamField(diameter_mm=10.0, angle_deg=angle_deg, wavelength_nm=D_LINE_NM)
    launched, _ = launch_fields_reporting(state, [beam], optic, pupil_x, pupil_y)
    image_y_mm = np.asarray(trace_reference_rays(optic, join_rays(launched)).y, dtype=float)
    return 1e3 * (image_y_mm[1:].mean() - image_y_mm[0])


# ------------------------------------------------------------------ the catalogue part


def test_it_is_listed_as_a_coma_corrector_with_no_licence_or_source(record):
    entry = other.load_lenses()[PART_NUMBER]

    assert (entry.category, entry.family, entry.vendor) == (
        COMA_CORRECTORS,
        "Coma corrector",
        "Other",
    )
    assert entry.short_name == "Ross-type coma corrector f/4"
    assert entry.provenance == "published-design"
    assert entry.provenance_meaning == PROVENANCE_MEANINGS["published-design"]
    assert entry.apertures_derived
    assert (entry.numerical_aperture, entry.working_distance_mm, entry.immersion) == (
        None,
        None,
        "",
    )
    assert other.licence_notice(record) == ""
    assert "licence" not in record["coma_corrector"]
    for text in (json.dumps(record).lower(), entry.notes.lower()):
        for word in FORBIDDEN_WORDS:
            assert word not in text, word
    assert "source" not in entry.notes.lower()


def test_its_notes_say_which_mirror_it_needs_and_where_it_goes():
    notes = other.load_lenses()[PART_NUMBER].notes
    placing = notes.splitlines()[0]

    assert "200 mm f/4 paraboloid (focal length 800 mm, conic -1)" in placing
    assert "52.5 mm in front of the mirror's focus (747.5 mm from the mirror)" in placing
    assert "the image 46.2 mm behind the last surface" in placing
    assert "Design f-ratio f/4" in placing and "792.74 mm" in placing
    assert "Not a commercial product." in notes  # the caveats follow


def test_the_part_is_the_two_lenses_unfolded_with_no_mirror_or_stop():
    """A negative meniscus then a biconvex lens, N-BK7, convex towards the mirror; the
    apertures are lens-vault's."""
    entry = other.load_lenses()[PART_NUMBER]
    bench = Bench(empty=True)
    bench.add_lens(PART_NUMBER, vendor="Other")
    bench.set_field_wavelengths([D_LINE_NM])  # the file's own, as for its focal length
    lens = bench._state().elements[0]

    assert [surface.radius for surface in lens.surfaces] == pytest.approx(
        [86.7, 40.3, 146.7, -146.7], abs=0.01
    )
    assert [surface.thickness_after for surface in lens.surfaces[:-1]] == pytest.approx(
        [3.0, 1.6, 4.0]
    )
    assert [surface.material_after for surface in lens.surfaces] == ["N-BK7", "air", "N-BK7", "air"]
    assert lens.surface_semi_apertures_mm() == pytest.approx([13.4, 12.8, 12.8, 12.7])
    assert "MIRROR" not in entry.zmx_text and "STOP" not in entry.zmx_text
    # A corrector works behind its telescope's stop: alone on a bench it does not become one.
    assert not any(surface.is_own_stop for surface in lens.surfaces)
    assert bench.stop_index is None
    assert entry.focal_length == pytest.approx(bench.summary().effective_focal_length_mm, rel=1e-6)


def test_a_folded_record_is_unfolded_sign_by_sign():
    """Behind the mirror every curvature and thickness changes sign, a conic does not; the
    mirror and its stop go, and the aperture is the paraboloid's cone at the corrector."""
    folded = """\
UNIT MM X W X CM MR CPMM
ENPD 100
WAVM 1 0.5875618 1
PWAV 1
SURF 0
  CURV 0
  DISZ INFINITY
SURF 1
  STOP
  CURV -1.0E-03
  CONI -1
  DISZ -480
  GLAS MIRROR 0 0
  DIAM 50
SURF 2
  CURV -2.0E-02
  CONI 0.5
  DISZ -3
  GLAS N-BK7 0 0
  DIAM 6
SURF 3
  CURV 1.0E-02
  DISZ -15
  DIAM 6
SURF 4
  CURV 0
  DISZ 0
"""
    stated = {
        "mirror_diameter_mm": 100.0,
        "mirror_focal_length_mm": 500.0,
        "corrector_to_mirror_focus_mm": 20.0,
        "design_f_ratio": 5.0,
    }
    lens_record = {
        "part_number": "TEST",
        "zmx": folded,
        "tags": ["coma corrector", "mirror"],
        "coma_corrector": stated,
    }
    unfolded = other.packaged_record(lens_record)
    text = unfolded["zmx"]

    assert "ENPD 4\n" in text  # 100 mm x 20 / 500
    assert "MIRROR" not in text and "STOP" not in text
    surfaces = [line for line in text.splitlines() if line.startswith("SURF")]
    assert surfaces == ["SURF 0", "SURF 1", "SURF 2", "SURF 3"]
    curvatures = [float(line.split()[1]) for line in text.splitlines() if "CURV" in line]
    assert curvatures == [0.0, 0.02, -0.01, 0.0]  # object, the lens, image
    assert "CONI 0.5" in text
    disz = [line.split()[1] for line in text.splitlines() if "DISZ" in line]
    assert disz[0] == "INFINITY" and [float(value) for value in disz[1:]] == [3.0, 15.0, 0.0]
    assert (unfolded["materials"], unfolded["max_clear_diameter_mm"]) == (["N-BK7"], 12.0)
    assert unfolded["tags"] == ["coma corrector"]
    assert not other.needs_own_stop(unfolded)
    plain = {"zmx": "", "tags": []}
    assert other.packaged_record(plain) is plain and other.needs_own_stop(plain)


# ------------------------------------------------------------------ lens-vault's numbers


def test_with_its_paraboloid_it_has_the_systems_focal_length(record):
    summary = corrected_bench(record).summary()
    assert summary.effective_focal_length_mm == pytest.approx(792.74, abs=0.01)
    assert summary.effective_focal_length_mm == pytest.approx(
        record["coma_corrector"]["stated_efl_mm"], abs=0.01
    )


def test_it_takes_the_paraboloids_coma_at_half_a_degree_from_82_to_4_um(record):
    """lens-vault: 82.3 um bare (at the mirror's focus) and 4.3 um corrected (at the design's
    image), tangential, at the d line."""
    bare = paraboloid_bench(record)
    bare.set_image_z(MIRROR_Z_MM + record["coma_corrector"]["mirror_focal_length_mm"])

    assert tangential_coma_um(bare, EDGE_OF_FIELD_DEG) == pytest.approx(82.3, abs=0.05)
    assert tangential_coma_um(corrected_bench(record), EDGE_OF_FIELD_DEG) == pytest.approx(
        4.3, abs=0.05
    )


def test_on_axis_the_paraboloid_leaves_a_fifth_of_a_wave_at_best_focus(record):
    """lens-vault: 0.20 wave RMS, best focus 45.98 mm behind the last lens, 0.2 mm nearer
    than the design's image. Its figure comes from Optiland's wavefront on a coarse grid (24
    rings); Optiland's own value falls to 0.196 on 128 rings, close to the bench's 0.193."""
    bench = corrected_bench(record)
    last_surface_z_mm = bench.elements[-1].back_z_mm

    image_z_mm = bench.autofocus(criterion="wavefront")

    assert image_z_mm - last_surface_z_mm == pytest.approx(45.98, abs=0.02)
    assert bench.psf().rms_wavefront_waves == pytest.approx(0.20, abs=0.01)


def test_it_goes_into_a_newtonian_at_its_spacing():
    """The 200 mm f/4 Newtonian: the corrector fits between the diagonal and the focus, and
    the primary stays the stop."""
    bench = Bench(empty=True)
    bench.add_instrument("newtonian", primary_diameter_mm=200.0, focal_ratio=4.0)
    bench.set_field_wavelengths([D_LINE_NM])
    primary = bench.elements[1]

    corrector = bench.add_lens(PART_NUMBER, front_z_mm=primary.front_z_mm + 747.5, vendor="Other")

    assert corrector.front_z_mm == pytest.approx(primary.front_z_mm + 747.5)
    assert bench.stop_index == primary.index
    assert bench.summary().effective_focal_length_mm == pytest.approx(792.74, abs=0.01)
