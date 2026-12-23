"""Catalogue off-axis parabolas (#481): the data, placing one, the part tag and its files."""

from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import fold_mirrors, key_planes, media, oap_parts, project_file, user_parts
from raycrafter.core.focus_guides import focus_guides
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import ProjectFileError
from raycrafter.core.state import (
    BeamField,
    OapPart,
    OpticalState,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog import off_axis_parabolas, vendors
from raycrafter.lenscatalog.catalog import OFF_AXIS_PARABOLAS, CatalogEntry
from raycrafter.lenscatalog.selection import LensFilter, group_for_tree, search_catalog

DATA = Path(__file__).parents[1] / "data" / "zemax"
ENTRIES = off_axis_parabolas.load_off_axis_parabolas()
THORLABS = [entry for entry in ENTRIES if entry.vendor == "Thorlabs"]
EDMUND = [entry for entry in ENTRIES if entry.vendor == "Edmund Optics"]


def mirror_tool_mirror(entry: CatalogEntry) -> PlacedMirror:
    """What the Mirror tool makes from the entry's numbers, with no part."""
    settings = fold_mirrors.off_axis_settings(entry.focal_length, entry.off_axis.off_axis_deg)
    return fold_mirrors.make_mirror(0.0, diameter_mm=entry.clear_diameter_mm, **settings)


# --------------------------------------------------------------------------------- the data


def test_the_catalogue_holds_the_thorlabs_and_edmund_parts():
    # Edmund's: the 17 of #481 and the 132 of #534
    assert len(THORLABS) == 14 and len(EDMUND) == 149
    assert {entry.category for entry in ENTRIES} == {OFF_AXIS_PARABOLAS}
    assert all(entry.is_mirror and entry.zmx_text == "" for entry in ENTRIES)
    assert all(entry.off_axis.off_axis_deg == 90.0 for entry in ENTRIES)  # 90 degree parts only
    assert all(entry.off_axis.sources for entry in ENTRIES)
    assert not any("http" in source for entry in ENTRIES for source in entry.off_axis.sources)


@pytest.mark.parametrize("entry", ENTRIES, ids=lambda entry: f"{entry.vendor}-{entry.part_number}")
def test_every_part_s_reflected_focal_length_follows_from_its_parent(entry):
    data = entry.off_axis
    cosine = math.cos(math.radians(data.off_axis_deg))
    assert entry.focal_length == pytest.approx(2.0 * data.parent_focal_length_mm / (1.0 + cosine))
    assert entry.focal_length == pytest.approx(2.0 * data.parent_focal_length_mm)  # 90 degrees


@pytest.mark.parametrize("entry", THORLABS, ids=lambda entry: entry.part_number)
def test_thorlabs_sizes_are_the_ones_the_vendor_states(entry):
    """The vendor's own words (the ZMX ``NAME``, "Ø25.4 mm, RFL = 50.8 mm") in the file names the
    data was made from are checked by the build; here, the numbers against the part's name."""
    first_digit = re.match(r"MPD(\d)", entry.part_number).group(1)
    assert entry.clear_diameter_mm == {"0": 12.7, "1": 25.4, "2": 50.8}[first_digit]
    assert entry.coating == "Protected silver"


@pytest.mark.parametrize("entry", EDMUND, ids=lambda entry: entry.part_number)
def test_edmund_parts_have_twice_their_parent_s_focal_length(entry):
    """In Edmund's files the 90 degree parabola's decentre (its RFL) is twice the parent's focal
    length, whichever of the two the description states (the builds check it)."""
    assert entry.description.startswith(f"Ø{entry.clear_diameter_mm:g} mm 90° OAP")
    assert entry.off_axis.parent_focal_length_mm * 2.0 == pytest.approx(entry.focal_length)
    assert entry.coating in (
        "Protected aluminium",
        "UV enhanced aluminium",
        "Bare gold",
        "Protected gold",
        "Gold",
    )


def test_the_packaged_file_matches_the_names_of_the_vendors_stock_numbers():
    assert {entry.part_number for entry in EDMUND} >= {"36586", "36591", "36602"}
    assert off_axis_parabolas.find("36591").focal_length == pytest.approx(152.4)  # entered by hand


def test_the_catalogue_lists_them_beside_the_lenses():
    catalog = vendors.load_catalog()
    assert catalog.find("MPD129-P01", "Thorlabs").is_mirror
    assert not catalog["LA1509-A"].is_mirror
    assert [entry for entry in catalog.values() if entry.off_axis is not None] == list(ENTRIES)
    # A mirror suits every wavelength: it is perfectly reflecting.
    assert catalog["MPD129-P01"].suits_wavelengths([405.0, 1064.0])


def test_the_lens_browser_logic_groups_them_by_diameter_and_filters_them():
    shown = LensFilter(search_text="oap").apply(vendors.load_catalog().values())
    assert len(shown) == len(ENTRIES)
    tree = group_for_tree(shown)
    assert list(tree) == [OFF_AXIS_PARABOLAS]
    assert list(tree[OFF_AXIS_PARABOLAS]) == [6.35, 12.7, 25.4, 50.8, 76.2, 101.6]
    assert LensFilter(search_text="oap", vendor="Thorlabs").apply(shown) == THORLABS
    assert LensFilter(search_text="oap", lenses_only=True).apply(shown) == []


def test_search_lenses_finds_them_as_mirrors():
    found = Bench(empty=True).search_lenses(
        "mpd1", min_focal_length_mm=50, max_focal_length_mm=80, category="off-axis parabolas"
    )
    assert [entry.part_number for entry in found] == ["MPD129-P01", "MPD139-P01"]
    gold = search_catalog(vendors.load_catalog().values(), "bare gold", 177.0, 178.0)
    assert gold[0].part_number == "36592"
    summary = DesignTools(OpticalModel(empty=True)).search_lenses("MPD129")["lenses"][0]
    assert summary["mirror"] is True
    assert summary["reflected_focal_length_mm"] == pytest.approx(50.8)
    assert summary["parent_focal_length_mm"] == pytest.approx(25.4)
    assert summary["off_axis_deg"] == 90.0 and summary["clear_diameter_mm"] == 25.4
    assert summary["coating"] == "Protected silver" and summary["sources"]
    lens_summary = DesignTools(OpticalModel(empty=True)).search_lenses("LA1509-A")["lenses"][0]
    assert "mirror" not in lens_summary


# ---------------------------------------------------------------- the Zemax-matched imports


@pytest.mark.parametrize("part", ["MPD129", "MPD269"])
def test_a_catalogue_part_is_the_mirror_of_the_zemax_matched_import(part):
    """The G01 (gold) files imported and matched against Zemax (evaluation#196) have the
    geometry of the P01 (silver) parts: the same mirror (which way it turns is the file's own
    choice of axes, not the part's)."""
    imported = load_zmx(DATA / f"thorlabs_{part}-G01.zmx", vendors.load_catalog()).state
    (from_file,) = imported.elements
    placed = oap_parts.make_catalogue_mirror(off_axis_parabolas.find(f"{part}-P01"), 0.0)
    for name in ("radius_mm", "conic", "off_axis_deg", "incidence_deg", "collimates"):
        assert getattr(placed, name) == pytest.approx(getattr(from_file, name)), name
    assert placed.diameter_mm == pytest.approx(from_file.diameter_mm)
    assert placed.focal_length_mm == pytest.approx(from_file.focal_length_mm)


# --------------------------------------------------------------------------------- placing


def test_placing_a_part_is_the_mirror_tool_s_mirror_with_the_part_tag():
    for entry in ENTRIES:
        placed = oap_parts.make_catalogue_mirror(entry, 12.0)
        by_hand = mirror_tool_mirror(entry)
        assert placed.oap_part == OapPart(entry.vendor, entry.part_number)
        assert by_hand.oap_part is None
        by_hand.oap_part, by_hand.element_id, by_hand.z = placed.oap_part, placed.element_id, 12.0
        assert placed == by_hand


def test_the_model_makes_and_adds_a_part_and_names_it():
    model = OpticalModel(empty=True)
    mirror = model.add_mirror("MPD129-P01")
    assert model.state.elements == [mirror]
    assert mirror.usual_name == mirror.name == "Thorlabs MPD129-P01"
    assert model.make_catalogue_part("MPD139-P01")[0][0].oap_part.part_number == "MPD139-P01"
    lenses, assembly_name = model.make_catalogue_part("LA1509-A")
    assert [lens.part_number for lens in lenses] == ["LA1509-A"] and assembly_name is None
    mirror.label = "pickoff"
    assert mirror.name == "pickoff" and mirror.usual_name == "Thorlabs MPD129-P01"


def test_a_part_keeps_only_its_turn_name_and_direction():
    model = OpticalModel(empty=True)
    mirror = model.add_mirror("36587", turn_deg=270.0, label="relay", collimates=True)
    assert (mirror.turn_deg, mirror.label, mirror.collimates) == (270.0, "relay", True)
    with pytest.raises(ValueError, match="catalogue part.*diameter_mm"):
        model.make_mirror(0.0, "MPD129-P01", diameter_mm=20.0)


def test_unknown_parts_and_the_wrong_kind_are_refused_clearly():
    model = OpticalModel(empty=True)
    with pytest.raises(ValueError, match="Unknown part number 'NOPE'"):
        model.add_mirror("NOPE")
    with pytest.raises(ValueError, match="is a lens, not a mirror"):
        model.add_mirror("LA1509-A")
    with pytest.raises(ValueError, match="is a mirror, not a lens: use add_mirror"):
        model.add_lens("MPD129-P01")
    with pytest.raises(ValueError, match="is a mirror, not a lens: use add_mirror"):
        model.make_lens("MPD129-P01")


def test_bench_and_agent_tools_place_a_part():
    bench = Bench(empty=True)
    placed = bench.add_mirror(part_number="MPD129-P01", turn_deg=90.0)
    assert (placed.vendor, placed.part_number, placed.kind) == (
        "Thorlabs",
        "MPD129-P01",
        "curved_mirror",
    )
    assert placed.focal_length_mm == pytest.approx(50.8) and placed.diameter_mm == 25.4
    behind = bench.insert_mirror(400.0, part_number="36587", vendor="Edmund Optics")
    assert behind.part_number == "36587" and behind.focal_length_mm == pytest.approx(50.8)
    design = DesignTools(OpticalModel(empty=True))
    design.add_mirror(part_number="MPD229-P01")
    element = design.get_design()["elements"][0]
    assert (element["part_number"], element["vendor"]) == ("MPD229-P01", "Thorlabs")
    assert element["name"] == "Thorlabs MPD229-P01"
    with pytest.raises(ValueError, match="Unknown part number"):
        design.add_mirror(part_number="NOPE")
    with pytest.raises(ValueError):
        bench.add_mirror(part_number="MPD129-P01", diameter_mm=10.0)


# --------------------------------------------------------------- editing is refused (#481)


@pytest.mark.parametrize(
    "settings",
    [
        {"reflected_focal_length_mm": 60.0},
        {"radius_mm": 120.0},
        {"off_axis_deg": 45.0},
        {"diameter_mm": 20.0},
        {"conic": -0.5},
        {"shape": "ellipse"},
        {"radius_mm": None},
    ],
)
def test_editing_a_catalogue_part_s_shape_is_refused_and_changes_nothing(settings):
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01")
    before = copy.deepcopy(model.state.elements[0])
    # Some settings the mirror's own checks refuse first (a conic that is not -1, a flat shape).
    with pytest.raises(ValueError):
        model.set_mirror(0, **settings)
    assert model.state.elements[0] == before


def test_the_refusal_names_the_part():
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01")
    with pytest.raises(ValueError, match="Thorlabs MPD129-P01 is a catalogue part: only its turn"):
        model.set_mirror(0, diameter_mm=20.0)


def test_a_part_may_turn_flip_be_named_and_be_sent_back_what_it_has():
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01")
    mirror = model.state.elements[0]
    model.set_mirror(0, turn_deg=180.0, label="x", collimates=True)
    model.set_mirror(0, diameter_mm=25.4, off_axis_deg=90.0, radius_mm=mirror.radius_mm)
    assert mirror.oap_part == OapPart("Thorlabs", "MPD129-P01")
    assert (mirror.turn_deg, mirror.label, mirror.collimates) == (180.0, "x", True)


def test_the_state_as_a_dictionary_keeps_the_part():
    """What undo and the agent link copy: the whole state, as dictionaries."""
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01")
    again = state_from_dict(state_to_dict(model.state))
    assert again.elements[0].oap_part == OapPart("Thorlabs", "MPD129-P01")


# ------------------------------------------------------------------------------- the files


def test_a_project_file_keeps_the_part(tmp_path):
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01", turn_deg=90.0)
    model.add_mirror(off_axis_deg=90.0, reflected_focal_length_mm=40.0, diameter_mm=20.0)
    path = tmp_path / "oap.raycrafter"
    project_file.save_project(model.state, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    mirrors = [e for e in saved["elements"] if e["type"] == "fold_mirror"]
    assert mirrors[0]["oap_part"] == {"vendor": "Thorlabs", "part_number": "MPD129-P01"}
    assert mirrors[1]["oap_part"] is None
    loaded = project_file.read_project(path).state
    assert loaded.elements[0].oap_part == OapPart("Thorlabs", "MPD129-P01")
    assert loaded.elements[0].usual_name == "Thorlabs MPD129-P01"
    assert loaded.elements[1].oap_part is None
    assert loaded.elements[0] == model.state.elements[0]


def test_an_old_file_without_the_key_loads_and_an_unknown_part_is_refused(tmp_path):
    model = OpticalModel(empty=True)
    model.add_mirror("MPD129-P01")
    path = tmp_path / "oap.raycrafter"
    project_file.save_project(model.state, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    mirror = next(e for e in saved["elements"] if e["type"] == "fold_mirror")
    del mirror["oap_part"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert project_file.read_project(path).state.elements[0].oap_part is None
    mirror["oap_part"] = {"vendor": "Thorlabs", "part_number": "MPD000-X"}
    path.write_text(json.dumps(saved), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="not in the catalogue"):
        project_file.read_project(path)


def test_a_user_part_keeps_the_part(tmp_path):
    model = OpticalModel(empty=True)
    mirror = model.add_mirror("MPD129-P01")
    part = user_parts.part_from_elements("my oap", [mirror])
    user_parts.save_part(part, tmp_path)
    (loaded,), problems = user_parts.load_parts(tmp_path)
    assert problems == []
    assert loaded.elements[0].oap_part == OapPart("Thorlabs", "MPD129-P01")


def _vendor_file(part_number: str, comment_surface: int, tmp_path: Path) -> Path:
    """Thorlabs' MPD129-G01 file (gold) as the file of another part of that shape, named in the
    comment of the surface in front (1: Thorlabs' way) or of the mirror (2: Edmund's way)."""
    text = (DATA / "thorlabs_MPD129-G01.zmx").read_bytes().decode("utf-16")
    assert text.count("  COMM MPD129-G01") == 1
    lines = [line for line in text.splitlines() if line != "  COMM MPD129-G01"]
    lines.insert(lines.index(f"SURF {comment_surface}") + 1, f"  COMM {part_number}")
    path = tmp_path / f"{part_number}.zmx"
    path.write_text("\n".join(lines), encoding="utf-16")
    return path


@pytest.mark.parametrize(
    "vendor, part_number, comment_surface",
    [("Thorlabs", "MPD129-P01", 1), ("Edmund Optics", "36587", 2)],
)
def test_a_vendors_own_file_is_imported_as_its_part(vendor, part_number, comment_surface, tmp_path):
    """#497: both parts have a parent focal length of 25.4 mm and a 25.4 mm face."""
    path = _vendor_file(part_number, comment_surface, tmp_path)
    (mirror,) = load_zmx(path, vendors.load_catalog()).state.elements
    assert mirror.oap_part == OapPart(vendor, part_number) and mirror.label == ""
    assert mirror.name == f"{vendor} {part_number}"


@pytest.mark.parametrize("named", ["MPD129-G01", "MPD139-P01", "LA1131-B"])
def test_a_file_that_names_no_part_of_that_shape_gives_an_untagged_mirror(named, tmp_path):
    """Not catalogued (the gold version), of another focal length, and a lens."""
    path = _vendor_file(named, 2, tmp_path)
    (mirror,) = load_zmx(path, vendors.load_catalog()).state.elements
    assert mirror.oap_part is None and mirror.label == named


@pytest.mark.parametrize("label", ["", "collimator", "relay - first"])
@pytest.mark.parametrize("part_number", ["MPD129-P01", "36599"])
def test_a_zmx_round_trip_keeps_the_part_and_its_label(part_number, label, tmp_path):
    model = OpticalModel(empty=True)
    model.state.elements.append(
        oap_parts.make_catalogue_mirror(
            off_axis_parabolas.find(part_number), 50.0, turn_deg=90.0, label=label
        )
    )
    model.state.image_z = 50.0 + model.state.elements[0].focal_length_mm
    path = tmp_path / "oap.zmx"
    model.save_zmx(path)
    (mirror,) = load_zmx(path, model.catalog).state.elements
    assert mirror.oap_part == model.state.elements[0].oap_part
    assert mirror.label == label


def test_an_off_axis_parabola_in_water_focuses_one_rfl_away_as_traced():
    """A mirror's focus does not scale with the index of the medium, unlike a lens's: the
    marked F′ and the focus guide sit where the traced beam focuses (review before main)."""
    entry = vendors.load_catalog().find("MPD249-P01", "Thorlabs")
    mirror = oap_parts.make_catalogue_mirror(entry, 50.0)
    state = OpticalState(elements=[mirror], fields=[BeamField(diameter_mm=4.0)])
    state.image_z = 350.0
    media.set_gap_medium(state, -1, "WATER")
    assert mirror.medium_after == "WATER"

    (traced,) = key_planes.foci(state)
    rear = key_planes.off_axis_focal_planes(state, 0)[-1]
    assert rear.z_mm == pytest.approx(50.0 + mirror.focal_length_mm)
    assert rear.z_mm == pytest.approx(traced.z_mm, abs=0.5)
    (guide,) = focus_guides(state)
    assert guide.focus_z_mm == pytest.approx(rear.z_mm)
