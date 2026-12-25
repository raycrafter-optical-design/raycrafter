"""Which catalogue lenses RayCrafter can model, and so which are packaged."""

import dataclasses
import math
import re
import sys
from pathlib import Path

import pytest

from raycrafter.core.immersion import object_medium
from raycrafter.core.lens_support import (
    _paraxial_focal_length,
    mechanical_diameter_mm,
    unsupported_feature,
    unsupported_reason,
)
from raycrafter.core.media import medium_index
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.lenscatalog import other, thorlabs
from raycrafter.lenscatalog.catalog import COMA_CORRECTORS, read_packaged_catalog

sys.path.append(str(Path(__file__).parents[2] / "scripts"))
from make_catalogs import make_packaged_catalog, merged_catalogs  # noqa: E402

PART = "ACT508-200-A"
OLYMPUS_40X = "OLYMPUS-LUMPLFLN40XW-JPH08292374-EX1"  # water immersion; curved first surface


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
        # A cylinder (flat in x-z) is held (#365); a toroid curved in both sections is not.
        ("TYPE TOROIDAL", None),
        ("TYPE TOROIDAL\n  PARM 1 20", "a toroid curved in both sections"),
        ("TYPE BICONICX", "BICONICX surface"),
        ("TYPE EVENASPH\n  PARM 1 0.001", "an aspheric surface with an r^2 term"),
        ("TYPE EVENASPH\n  PARM 1 0\n  PARM 2 1e-6", None),
        ("CONI -0.6", None),
        ("GLAS MIRROR 0 0", "mirror"),
        ("GLAS ___BLANK 1 0 1.517 52 0.001 0 0 0 0 0", None),  # held by its numbers (#144)
        (
            "GLAS ___BLANK 1 0 0.9 52",
            "model glass: a model glass needs an index above 1 and an "
            "Abbe number above 0, not 0.9 and 52",
        ),
        (
            "GLAS ___BLANK 1 0 1.517",
            "model glass: a model glass line that cannot be read: 'GLAS ___BLANK 1 0 1.517'",
        ),
        ("TYPE STANDARD", None),
        ("CONI 0", None),
    ],
)
def test_shapes_a_lens_surface_cannot_hold_are_found(entry, line, feature):
    assert unsupported_feature(with_line_after_first_surface(entry.zmx_text, line)) == feature


def test_the_object_s_medium_is_allowed_to_be_a_model_glass():
    # The water of an immersion objective (#318): the bench drops the object surface.
    water = "GLAS ___BLANK 1 0 1.333 55.79 0.0 0 0 0 0 0"

    assert unsupported_feature(f"SURF 0\n  {water}\nSURF 1\n  GLAS N-BK7 0 0\n") is None
    assert unsupported_feature(f"SURF 0\nSURF 1\n  {water}\n") is None  # a lens's glass (#144)


def test_an_immersion_objective_s_focal_length_starts_in_its_object_medium():
    # lens-vault#8: started in air, the 40x's curved front gives 4.573 mm, not Optiland's 4.497
    # (object in water) or the patent's 4.5.
    design = other.load_lenses()[OLYMPUS_40X]
    surfaces = prescription_from_zmx_text(design.zmx_text, surface_apertures=True)

    water_index = medium_index(object_medium(design.zmx_text), 520.0)

    assert water_index == pytest.approx(1.33553, abs=1e-5)  # n_d 1.33304, V_d 55.79 at 520 nm
    assert _paraxial_focal_length(surfaces, 520.0) == pytest.approx(4.5727, abs=1e-4)
    assert _paraxial_focal_length(surfaces, 520.0, water_index) == pytest.approx(4.4969, abs=1e-4)
    assert unsupported_reason(design.zmx_text, 4.5, design.semi_aperture, True) is None


def test_an_object_in_air_is_in_air(entry):
    assert object_medium(entry.zmx_text) == "air"


@pytest.mark.parametrize(
    "glass_line",
    ["GLAS ___BLANK 1 0 1.333", "GLAS NO-SUCH-GLASS 0 0 1.5168 64.17"],
    ids=["short model glass line", "unknown glass"],
)
def test_an_object_medium_the_bench_cannot_hold_is_a_reason_not_a_crash(glass_line):
    design = other.load_lenses()[OLYMPUS_40X]
    text = re.sub(r"GLAS ___BLANK .*", glass_line, design.zmx_text, count=1)

    reason = unsupported_reason(text, design.focal_length, design.semi_aperture, True)

    assert reason.startswith("object medium: ")


def test_a_glass_name_that_means_another_glass_to_the_bench_is_not_supported(entry):
    # With CDGM's catalogue listed, and a glass line as the designs write it, "F2" is CDGM's;
    # by name alone it is Schott's, listed first in Optiland's database (#144).
    text = re.sub(r"^GCAT .*$", "GCAT CDGM", entry.zmx_text, flags=re.MULTILINE)
    text = re.sub(r"GLAS .*", "GLAS F2 0 0 1.5 40 0 0 0 0 0 0", text, count=1)

    reason = unsupported_reason(text, entry.focal_length, entry.semi_aperture)

    assert reason == "a glass name means another glass to RayCrafter"


def test_a_name_a_file_gives_to_a_crystal_and_the_bench_to_a_flint_is_not_supported(entry):
    # BAF2 is barium fluoride in Zemax's INFRARED catalogue, a barium flint in HOYA's (#144).
    text = re.sub(r"^GCAT .*$", "GCAT INFRARED", entry.zmx_text, flags=re.MULTILINE)
    text = re.sub(r"GLAS .*", "GLAS BAF2", text, count=1)

    reason = unsupported_reason(text, entry.focal_length, entry.semi_aperture)

    assert reason == "a glass name means another glass to RayCrafter"


def test_a_glass_no_catalogue_has_is_not_supported(entry):
    text = re.sub(r"GLAS .*", "GLAS NOSUCHGLASS 0 0 1.5 40", entry.zmx_text, count=1)

    reason = unsupported_reason(text, entry.focal_length, entry.semi_aperture)

    assert reason == "a glass name means another glass to RayCrafter"


def test_a_glass_optiland_lacks_keeps_its_name(entry):
    """Optiland models a glass it lacks (LightPath's D-ZK3M) from the GLAS line's index, with no
    name; the bench must trace RayCrafter's data for it, not air (#144)."""
    text = re.sub(r"^GCAT .*$", "GCAT LIGHTPATH SCHOTT", entry.zmx_text, flags=re.MULTILINE)
    text = re.sub(r"GLAS .*", "GLAS D-ZK3M 0 0 1.5864 60.7", text, count=1)

    materials = [surface.material_after for surface in prescription_from_zmx_text(text)]

    assert materials[0] == "D-ZK3M"


def test_a_spherical_lens_with_the_vendors_focal_length_is_supported(entry):
    assert unsupported_reason(entry.zmx_text, entry.focal_length, entry.semi_aperture) is None


def test_a_wrong_focal_length_is_not_supported(entry):
    reason = unsupported_reason(entry.zmx_text, 1.02 * entry.focal_length, entry.semi_aperture)

    assert reason == "focal length disagrees with the vendor's"


def test_an_aperture_wider_than_a_sphere_is_not_supported(entry):
    reason = unsupported_reason(entry.zmx_text, entry.focal_length, 1000.0)

    assert reason == "clear aperture wider than a surface's sphere"


def test_the_mechanical_diameter_comes_from_the_lens_surfaces():
    # Clear and mechanical semi-diameters: object, dummy in air, a singlet, image.
    surfaces = ["0 0", "30 30", "12.2 12.7", "12.2 12.5", "0 40"]
    glass_surface = 2
    zmx_text = "".join(
        f"SURF {number}\n  DIAM {pair.split()[0]}\n  MEMA {pair.split()[1]} 0 0 0 1\n"
        + ("  GLAS N-BK7 0 0\n" if number == glass_surface else "")
        for number, pair in enumerate(surfaces)
    )

    assert mechanical_diameter_mm(zmx_text) == 25.4  # not the dummy's 60 or the image's 80
    assert mechanical_diameter_mm("SURF 0\nSURF 1\nSURF 2\n") is None


def test_a_lens_is_listed_by_its_mechanical_diameter(entry):
    assert entry.mechanical_diameter_mm == entry.outer_diameter_mm == 50.8
    assert entry.clear_diameter_mm == pytest.approx(45.72)  # what Thorlabs states (#145)
    unknown = dataclasses.replace(entry, mechanical_diameter_mm=None)
    wider = dataclasses.replace(entry, mechanical_diameter_mm=75.0)

    assert unknown.outer_diameter_mm == 50.8  # its file's
    assert wider.outer_diameter_mm == 75.0


def test_the_packaged_catalogue_keeps_good_lenses_and_few_source_facts(entry):
    record = {
        "zmx": entry.zmx_text,
        "efl_mm": entry.focal_length,
        "max_clear_diameter_mm": entry.clear_diameter_mm,
        "category": "Achromats",  # a vendor category RayCrafter lists
    }
    toroid = {
        **record,
        "zmx": with_line_after_first_surface(entry.zmx_text, "TYPE TOROIDAL\n  PARM 1 20"),
    }
    source = {"vendor": "Acme", "built_on": "2026-11-30", "optiland_version": "0.6.3"}
    full = {"source": {**source, "note": "not wanted"}, "lenses": {PART: record, "X": toroid}}

    packaged, left_out = make_packaged_catalog(full, thorlabs)

    kept = {**record, "mechanical_diameter_mm": 50.8}
    assert packaged == {"source": {**source, "n_lenses": 1}, "lenses": {PART: kept}}
    assert left_out == {"a toroid curved in both sections": 1}


def test_full_catalogues_are_merged_with_their_sources_named_once():
    first = {
        "source": {"vendor": "A", "built_on": "2026-12-01", "optiland_version": "0.6.3"},
        "lenses": {"X": {}},
    }
    second = {
        "source": {"vendor": "B", "built_on": "2026-12-07", "optiland_version": "0.6.3"},
        "lenses": {"Y": {}},
    }

    merged = merged_catalogs([first, second])

    assert list(merged["lenses"]) == ["X", "Y"]
    # Each value in the order of the catalogues, so the n-th vendor goes with the n-th date
    assert merged["source"] == {
        "vendor": "A; B",
        "built_on": "2026-12-01; 2026-12-07",
        "optiland_version": "0.6.3; 0.6.3",
    }
    with pytest.raises(ValueError, match="X"):
        merged_catalogs([first, first])


def test_a_design_in_a_medium_its_record_does_not_state_stops_the_build():
    design = read_packaged_catalog(other.CATALOG_FILE_NAME)["lenses"][OLYMPUS_40X]
    unstated = {key: value for key, value in design.items() if key != "patent_objective"}
    full = {
        "source": {"vendor": "A", "built_on": "2026-12-07", "optiland_version": "0.6.3"},
        "lenses": {OLYMPUS_40X: unstated},
    }

    with pytest.raises(ValueError, match="does not state"):
        make_packaged_catalog(full, other)


# ------------------------------------------------- complete designs: an aperture per surface


def with_semi_diameter(zmx_text: str, surface_number: int, semi_diameter_mm: float) -> str:
    """The design file with another semi-diameter (DIAM) for one surface."""
    blocks = re.split(r"(?m)^(SURF\s+\d+\s*)$", zmx_text)
    position = 2 * surface_number + 2  # text before, then a heading and a body per surface
    blocks[position] = re.sub(r"(DIAM\s+)\S+", rf"\g<1>{semi_diameter_mm}", blocks[position])
    return "".join(blocks)


def test_a_design_on_the_bench_has_the_file_s_semi_diameter_on_every_surface():
    design = other.load_lenses()["Note60-Fig1"]
    model = OpticalModel(empty=True)

    model.add_lens(design.part_number)

    lens = model.state.elements[0]
    file_semi_diameters = [float(value) for value in re.findall(r"DIAM\s+(\S+)", design.zmx_text)]
    own = [surface.semi_aperture_mm for surface in lens.surfaces]
    assert None not in own and set(own) <= set(file_semi_diameters)
    assert len(set(own)) > 1
    assert lens.semi_aperture == pytest.approx(max(own))


def test_a_catalogue_lens_has_no_surface_apertures(entry):
    surfaces = prescription_from_zmx_text(entry.zmx_text, entry.per_surface_apertures)

    assert [surface.semi_aperture_mm for surface in surfaces] == [None] * 3


def test_a_design_keeps_a_stop_behind_its_last_glass():
    design = other.load_lenses()["Note33-Fig1"]

    surfaces = prescription_from_zmx_text(design.zmx_text, surface_apertures=True)

    assert [surface.material_after for surface in surfaces[-2:]] == ["air", "air"]
    assert math.isinf(surfaces[-1].radius) and surfaces[-1].semi_aperture_mm > 0


def test_a_design_whose_surfaces_cross_within_their_apertures_is_not_supported():
    design = other.load_lenses()["Note60-Fig1"]
    # Far wider faces than the first element has glass for, but within both spheres.
    surfaces = prescription_from_zmx_text(design.zmx_text, surface_apertures=True)
    wide_mm = 0.99 * min(abs(surface.radius) for surface in surfaces[:2])
    text = with_semi_diameter(design.zmx_text, 1, wide_mm)
    text = with_semi_diameter(text, 2, wide_mm)

    reason = unsupported_reason(text, design.focal_length, design.semi_aperture, True)

    assert reason == "surfaces cross within their clear apertures"


def test_every_packaged_design_passes_the_check():
    for design in list(other.load_lenses().values())[::8]:  # a sample: each takes a while
        # A coma corrector's stop is its telescope's mirror, as ``other.needs_own_stop`` says.
        needs_own_stop = design.category != COMA_CORRECTORS
        reason = unsupported_reason(
            design.zmx_text, design.focal_length, design.semi_aperture, True, needs_own_stop
        )
        assert reason is None, design.part_number


def test_a_design_with_no_stop_that_is_a_part_is_not_supported():
    design = other.load_lenses()["Note60-Fig1"]
    text = re.sub(r"(?m)^\s*STOP\s*\n", "", design.zmx_text)

    reason = unsupported_reason(text, design.focal_length, design.semi_aperture, True)

    assert reason == "no stop that is a part of the lens"
