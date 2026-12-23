"""Edmund's curved mirrors in the catalogue (#534): the data, tracing, placing and the files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import oap_parts, project_file, user_parts
from raycrafter.core.analysis import pupil_points
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import launch_rays, trace_rays
from raycrafter.core.state import (
    BeamField,
    OapPart,
    PlacedMirror,
    state_from_dict,
    state_to_dict,
)
from raycrafter.core.zmx_import import load_zmx
from raycrafter.lenscatalog import edmund_optics, mirrors, off_axis_parabolas, vendors
from raycrafter.lenscatalog.catalog import (
    MIRRORS,
    CatalogEntry,
    read_packaged_catalog,
)
from raycrafter.lenscatalog.selection import LensFilter, group_for_tree

EDMUND = edmund_optics.VENDOR_NAME
ENTRIES = mirrors.load_mirrors()
PACKAGED = read_packaged_catalog(off_axis_parabolas.EDMUND_MIRRORS_FILE_NAME)
SPHERE, PARABOLA, CONVEX = "43466", "32066522", "64064"  # f 50, 647.7 and -104.6 mm
MIRROR_Z_MM = 100.0


# --------------------------------------------------------------------------------- the data


def test_the_catalogue_holds_each_family_but_the_mirrors_with_a_hole():
    families = [entry.family for entry in ENTRIES]
    counts = {family: families.count(family) for family in set(families)}
    # Edmund's 14 elliptical mirrors and 4 of its parabolic ones have a hole.
    assert counts == {"Spherical mirrors": 187, "Parabolic mirrors": 80, "Convex mirrors": 72}
    assert len(PACKAGED["off_axis"]) == 132
    assert {entry.category for entry in ENTRIES} == {MIRRORS}
    assert all(entry.is_mirror and entry.zmx_text == "" for entry in ENTRIES)
    assert not any("http" in source for entry in ENTRIES for source in entry.on_axis.sources)


def test_no_part_number_is_used_twice_in_the_whole_catalogue():
    numbers = [(entry.vendor, entry.part_number) for entry in vendors.load_catalog().values()]
    assert len(set(numbers)) == len(numbers)


def test_every_focal_length_is_the_one_edmund_states():
    """f = R / 2, + for a concave mirror, against the focal length of Edmund's catalogue
    (rounded there to four figures); of an off-axis parabola, the parent's."""
    for record, entry in zip(PACKAGED["on_axis"], ENTRIES, strict=True):
        assert entry.part_number == record["part_number"]
        assert entry.focal_length == entry.on_axis.radius_mm / 2.0
        assert entry.focal_length == pytest.approx(record["stated_focal_length_mm"], rel=5e-4)
        assert (entry.focal_length < 0) == (entry.family == "Convex mirrors")
        assert entry.on_axis.conic == (-1.0 if entry.family == "Parabolic mirrors" else 0.0)
        assert 0.0 < entry.clear_diameter_mm <= entry.outer_diameter_mm
    for record in PACKAGED["off_axis"]:
        stated_mm = record["stated_focal_length_mm"]
        assert record["parent_focal_length_mm"] == pytest.approx(stated_mm, rel=5e-4)


def test_a_mirror_whose_clear_face_is_smaller_is_listed_by_its_full_size():
    entry = mirrors.find_mirror("35726522")
    assert (entry.clear_diameter_mm, entry.outer_diameter_mm) == (228.6, 254.0)
    assert "Ø254 mm (clear Ø228.6 mm) concave parabolic mirror" in entry.description
    assert oap_parts.make_catalogue_mirror(entry, 0.0).diameter_mm == 228.6


def test_coatings_are_what_the_description_states():
    coatings = {entry.part_number: entry.coating for entry in ENTRIES}
    assert coatings["32812"] == "Protected aluminium"  # "PR AL"
    assert coatings["43535"] == "UV enhanced aluminium"  # "UV AL"
    assert coatings["64055"] == "Enhanced aluminium"  # "ENH AL"
    assert coatings["32064000"] == "Uncoated"  # "UNCTD"
    assert coatings["32811"] == "Not stated"
    # A mirror reflects every wavelength, whatever its coating is called.
    assert all(entry.suits_wavelengths([405.0, 1064.0]) for entry in ENTRIES)


# ----------------------------------------------------------------------------------- traced


def rays_at_the_focus(entry: CatalogEntry) -> np.ndarray:
    """Where a collimated beam that nearly fills the mirror meets the plane at its focal length:
    the x and y (mm) of each ray."""
    mirror = oap_parts.make_catalogue_mirror(entry, MIRROR_Z_MM)
    state = OpticalModel(empty=True).state
    state.elements.append(mirror)
    state.source_z = 0.0
    state.image_z = MIRROR_Z_MM + entry.focal_length
    beam_mm = 0.95 * mirror.diameter_mm
    if entry.on_axis is not None:
        # A deep reflector turns light beyond a height of 2 f by more than a right angle, which
        # no image plane catches: stay within it.
        beam_mm = min(beam_mm, 3.9 * entry.focal_length)
    state.fields = [BeamField(diameter_mm=beam_mm, wavelength_nm=550.0)]
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", 4)
    rays = trace_rays(optic, launch_rays(state, state.fields[0], optic, pupil_x, pupil_y))
    assert np.all(np.asarray(rays.i) > 0), entry.part_number
    return np.array([rays.x, rays.y])


def test_every_parabola_on_axis_and_off_focuses_to_a_point():
    """At f, or at the reflected focal length and 90 degrees. Coatings of one shape are traced
    once."""
    parabolas = [entry for entry in ENTRIES if entry.on_axis.conic == -1.0]
    parabolas += off_axis_parabolas.load_off_axis_parabolas()
    shapes = {(e.focal_length, e.clear_diameter_mm, e.off_axis is None): e for e in parabolas}
    assert len(shapes) > 50
    for entry in shapes.values():
        assert np.abs(rays_at_the_focus(entry)).max() < 1e-6, entry.part_number
        if entry.off_axis is not None:
            mirror = oap_parts.make_catalogue_mirror(entry, 0.0)
            assert 180.0 - 2.0 * mirror.incidence_deg == 90.0  # the path turns by this


def test_a_convex_mirror_spreads_a_beam_as_from_its_focus():
    """Paraxially, a ray at height h is at h (1 + d / |f|) a distance d behind the mirror."""
    model = OpticalModel(empty=True)
    model.insert_elements([model.make_mirror(MIRROR_Z_MM, CONVEX)])
    state = model.state
    state.fields = [BeamField(diameter_mm=1.0, wavelength_nm=550.0)]
    state.image_z = MIRROR_Z_MM + 104.6
    summary = DesignTools(model).get_summary()
    assert summary["effective_focal_length_mm"] == pytest.approx(-104.6, abs=1e-6)
    optic = build_optic(state)
    rim = launch_rays(state, state.fields[0], optic, np.array([0.0]), np.array([1.0]))
    rays = trace_rays(optic, rim)
    assert float(np.ravel(rays.y)[0]) == pytest.approx(0.5 * 2.0, rel=1e-4)


# ---------------------------------------------------------------------- finding and placing


def test_the_browser_logic_and_search_find_them():
    everything = vendors.load_catalog().values()
    shown = LensFilter(search_text="concave spherical", vendor=EDMUND).apply(everything)
    assert len(shown) == 187
    assert list(group_for_tree(shown)) == [MIRRORS]
    assert LensFilter(search_text="concave spherical", lenses_only=True).apply(shown) == []
    assert len(LensFilter(hide_positive=True).apply(ENTRIES)) == 72
    found = DesignTools(OpticalModel(empty=True)).search_lenses("43466", category="mirrors")
    (summary,) = found["lenses"]
    assert summary["mirror"] is True and summary["focal_length_mm"] == 50.0
    assert (summary["radius_mm"], summary["conic"]) == (100.0, 0.0)


def test_search_lists_lenses_before_mirrors_of_the_same_focal_length():
    found = Bench(empty=True).search_lenses(min_focal_length_mm=50, max_focal_length_mm=50)
    kinds = [entry.is_mirror for entry in found]
    assert any(kinds) and kinds == sorted(kinds)


@pytest.mark.parametrize("part_number", [SPHERE, PARABOLA, CONVEX])
def test_a_placed_part_is_the_mirror_tool_s_mirror_with_the_part_tag(part_number):
    entry = mirrors.find_mirror(part_number)
    model = OpticalModel(empty=True)
    (placed,), _no_assembly = model.make_catalogue_part(part_number, 12.0)
    by_hand = model.make_mirror(
        12.0,
        radius_mm=entry.on_axis.radius_mm,
        conic=entry.on_axis.conic,
        diameter_mm=entry.clear_diameter_mm,
    )
    assert placed.oap_part == OapPart(EDMUND, part_number)
    assert placed.name == f"{EDMUND} {part_number}"
    by_hand.oap_part = placed.oap_part
    assert placed == by_hand


def test_bench_places_one_and_names_it():
    bench = Bench(empty=True)
    placed = bench.add_mirror(part_number=CONVEX, label="secondary")
    assert (placed.kind, placed.part_number, placed.vendor) == ("curved_mirror", CONVEX, EDMUND)
    assert placed.focal_length_mm == pytest.approx(-104.6)
    with pytest.raises(ValueError, match="is a mirror, not a lens"):
        bench.add_lens(CONVEX)
    with pytest.raises(ValueError, match="collimates"):
        bench.add_mirror(part_number=CONVEX, collimates=True)


@pytest.mark.parametrize(
    "settings",
    [
        {"radius_mm": 120.0},
        {"radius_mm": None},
        {"diameter_mm": 20.0},
        {"conic": -1.0},
        {"shape": "ellipse"},
        {"off_axis_deg": 90.0},
    ],
)
def test_the_shape_of_a_part_cannot_be_edited(settings):
    model = OpticalModel(empty=True)
    model.add_mirror(SPHERE)
    before = state_to_dict(model.state)
    with pytest.raises(ValueError, match=f"{EDMUND} {SPHERE} is a catalogue part"):
        model.set_mirror(0, **settings)
    assert state_to_dict(model.state) == before


def test_a_part_may_be_named_and_be_sent_back_what_it_has():
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(SPHERE)
    model.set_mirror(0, label="primary", radius_mm=100.0, diameter_mm=25.0)
    assert mirror.name == "primary" and mirror.oap_part == OapPart(EDMUND, SPHERE)
    with pytest.raises(ValueError, match="normal incidence for now"):  # as any curved mirror
        model.set_mirror(0, incidence_deg=30.0)


def test_turning_a_part_round_is_not_answered_with_an_edit_it_refuses():
    model = OpticalModel(empty=True)
    model.add_mirror(SPHERE)
    with pytest.raises(ValueError, match="coated on one side only[.]$"):
        model.flip_lens(0)


# ------------------------------------------------------------------------------- the files


def test_project_user_part_and_state_keep_the_part(tmp_path):
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(PARABOLA)
    path = tmp_path / "mirror.raycrafter"
    project_file.save_project(model.state, path)
    assert project_file.read_project(path).state.elements == [mirror]
    assert state_from_dict(state_to_dict(model.state)).elements == [mirror]
    parts_folder = tmp_path / "parts"
    parts_folder.mkdir()
    user_parts.save_part(user_parts.part_from_elements("my mirror", [mirror]), parts_folder)
    (loaded,), problems = user_parts.load_parts(parts_folder)
    assert problems == [] and loaded.elements[0].oap_part == OapPart(EDMUND, PARABOLA)


@pytest.mark.parametrize("label", ["", "primary"])
@pytest.mark.parametrize("part_number", [SPHERE, PARABOLA, CONVEX])
def test_a_zmx_round_trip_keeps_the_part_and_its_label(part_number, label, tmp_path):
    model = OpticalModel(empty=True)
    mirror = model.add_mirror(part_number, label=label)
    model.state.image_z = mirror.z + 40.0
    path = tmp_path / "mirror.zmx"
    model.save_zmx(path)
    (read,) = load_zmx(path, model.catalog).state.elements
    assert isinstance(read, PlacedMirror)
    assert read.oap_part == OapPart(EDMUND, part_number) and read.label == label


def vendor_like_file(tmp_path: Path, radius_mm: float, named: str, on_the_object: bool) -> Path:
    """A file laid out as Edmund's of a 25 mm concave spherical mirror, with ``named`` as the
    comment of the mirror's surface or of the object in front of it (they have either)."""
    comments = [named, ""] if on_the_object else ["", named]
    comment_lines = [f"  COMM {comment}" if comment else "" for comment in comments]
    lines = [
        "VERS 181119",
        "MODE SEQ",
        "UNIT MM X W X CM MR CPMM",
        "ENPD 20",
        "ENVD 20 1 0",
        "FTYP 0 0 1 1 0 0 0 1",
        "XFLN 0",
        "YFLN 0",
        "FWGN 1",
        "WAVM 1 0.5876 1",
        "PWAV 1",
        "SURF 0",
        comment_lines[0],
        "  CURV 0.0",
        "  DISZ INFINITY",
        "SURF 1",
        comment_lines[1],
        "  STOP",
        f"  CURV {-1.0 / radius_mm:.18E}",
        f"  DISZ {-radius_mm / 2.0}",
        "  GLAS MIRROR",
        '  DIAM 12.5 1 0 0 1 ""',
        '  MEMA 12.5 0 0 0 1 ""',
        "  FLAP 0 12.5 0",
        "SURF 2",
        "  CURV 0.0",
        "  DISZ 0",
    ]
    path = tmp_path / "sphere.zmx"
    path.write_text("\n".join(line for line in lines if line) + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("on_the_object", [False, True])
def test_a_file_that_names_a_part_of_its_shape_is_imported_as_it(on_the_object, tmp_path):
    path = vendor_like_file(tmp_path, 100.0, SPHERE, on_the_object)
    (mirror,) = load_zmx(path, vendors.load_catalog()).state.elements
    assert mirror.oap_part == OapPart(EDMUND, SPHERE) and mirror.label == ""


@pytest.mark.parametrize(("radius_mm", "named"), [(120.0, SPHERE), (100.0, "LA1131-B")])
def test_a_file_that_names_no_part_of_its_shape_gives_an_untagged_mirror(
    radius_mm, named, tmp_path
):
    path = vendor_like_file(tmp_path, radius_mm, named, on_the_object=False)
    (mirror,) = load_zmx(path, vendors.load_catalog()).state.elements
    assert mirror.oap_part is None and mirror.label == named
