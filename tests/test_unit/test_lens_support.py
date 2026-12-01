"""Which catalogue lenses RayCrafter can model, and so which are packaged."""

import dataclasses
import re
import sys
from pathlib import Path

import pytest

from raycrafter.core.lens_support import (
    mechanical_diameter_mm,
    unsupported_feature,
    unsupported_reason,
)
from raycrafter.lenscatalog import thorlabs

sys.path.append(str(Path(__file__).parents[2] / "scripts"))
from make_catalogs import make_packaged_catalog  # noqa: E402

PART = "ACT508-200-A"


@pytest.fixture(scope="module")
def entry():
    """A lens RayCrafter models well."""
    return thorlabs.load_lenses()[PART]


def with_line_after_first_surface(zmx_text: str, line: str) -> str:
    """The lens file with one more line in its first lens surface."""
    return zmx_text.replace("SURF 1\n", f"SURF 1\n  {line}\n", 1)


@pytest.mark.parametrize(
    "line, feature",
    [
        ("TYPE EVENASPH", "EVENASPH surface"),
        ("TYPE TOROIDAL", "TOROIDAL surface"),
        ("CONI -0.6", "conic surface"),
        ("GLAS MIRROR 0 0", "mirror"),
        ("TYPE STANDARD", None),
        ("CONI 0", None),
    ],
)
def test_shapes_a_lens_surface_cannot_hold_are_found(entry, line, feature):
    assert unsupported_feature(with_line_after_first_surface(entry.zmx_text, line)) == feature


def test_a_model_glass_is_not_supported():
    # It would be read as air.
    assert unsupported_feature("SURF 1\n  GLAS ___BLANK 1 0 1.5168 64.2\n") == "model glass"


def test_a_glass_name_that_means_another_glass_to_the_bench_is_not_supported(entry):
    # With Schott's catalogue listed, and a glass line as the designs write it, "F2" is
    # Schott's; by name alone it is CDGM's (#144).
    text = re.sub(r"^GCAT .*$", "GCAT SCHOTT", entry.zmx_text, flags=re.MULTILINE)
    text = re.sub(r"GLAS .*", "GLAS F2 0 0 1.5 40 0 0 0 0 0 0", text, count=1)

    reason = unsupported_reason(text, entry.focal_length, entry.semi_aperture)

    assert reason == "a glass name means another glass to RayCrafter"


def test_a_spherical_lens_with_the_vendors_focal_length_is_supported(entry):
    assert unsupported_reason(entry.zmx_text, entry.focal_length, entry.semi_aperture) is None


def test_a_wrong_focal_length_is_not_supported(entry):
    reason = unsupported_reason(entry.zmx_text, 1.02 * entry.focal_length, entry.semi_aperture)

    assert reason == "focal length disagrees with the vendor's"


def test_an_aperture_wider_than_a_sphere_is_not_supported(entry):
    reason = unsupported_reason(entry.zmx_text, entry.focal_length, 1000.0)

    assert reason == "clear aperture wider than a surface's sphere"


def test_the_mechanical_diameter_comes_from_the_lens_surfaces():
    surfaces = ["0 0", "12.2 12.7", "12.2 12.5", "0 40"]  # clear and mechanical semi-diameters
    zmx_text = "".join(
        f"SURF {number}\n  DIAM {pair.split()[0]}\n  MEMA {pair.split()[1]} 0 0 0 1\n"
        for number, pair in enumerate(surfaces)
    )

    assert mechanical_diameter_mm(zmx_text) == 25.4  # not the image surface's 80
    assert mechanical_diameter_mm("SURF 0\nSURF 1\nSURF 2\n") is None


def test_a_lens_is_listed_by_its_mechanical_diameter(entry):
    assert entry.mechanical_diameter_mm == entry.outer_diameter_mm == 50.8
    unknown = dataclasses.replace(entry, mechanical_diameter_mm=None)
    wider = dataclasses.replace(entry, mechanical_diameter_mm=75.0)

    assert (unknown.outer_diameter_mm, wider.outer_diameter_mm) == (50.8, 75.0)


def test_the_packaged_catalogue_keeps_good_lenses_and_few_source_facts(entry):
    record = {
        "zmx": entry.zmx_text,
        "efl_mm": entry.focal_length,
        "max_clear_diameter_mm": entry.clear_diameter_mm,
    }
    conic = {**record, "zmx": with_line_after_first_surface(entry.zmx_text, "CONI -1")}
    source = {"vendor": "Acme", "built_on": "2026-11-30", "optiland_version": "0.6.3"}
    full = {"source": {**source, "note": "not wanted"}, "lenses": {PART: record, "X": conic}}

    packaged, left_out = make_packaged_catalog(full, thorlabs)

    kept = {**record, "mechanical_diameter_mm": 50.8}
    assert packaged == {"source": {**source, "n_lenses": 1}, "lenses": {PART: kept}}
    assert left_out == {"conic surface": 1}
