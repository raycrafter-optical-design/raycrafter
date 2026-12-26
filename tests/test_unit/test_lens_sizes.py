"""A lens may be larger than what lets light through (#145): light stops at its clear aperture, and
it is drawn, labelled, spaced and made into a solid at its outside diameter.

Edmund 32919: 25 mm of glass, 24 mm of it clear in its lens file. Thorlabs' 354060-A, a molded
asphere: 6.325 mm, 5.95 mm of it clear in its file. LA1509-A, as nearly all of Thorlabs' lenses: its
file lets light through all of its 25.4 mm, so it has one size.
"""

from __future__ import annotations

import numpy as np
import pytest
from optiland.rays import RealRays

from raycrafter.api import Bench
from raycrafter.core.element_drawing import lens_label_text, lens_outline
from raycrafter.core.gaps import facing_surface
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.placement import make_lens
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.selection import search_catalog
from tests.return_pass_benches import double_pass_bench, tools_for_empty_bench

CATALOG = vendors.load_catalog()
ASPHERE = ("354060-A", 5.95, 6.325)
EDMUND = ("32919", 24.0, 25.0)


def model_with(part_number: str) -> tuple[OpticalModel, PlacedLens]:
    """A bench with this lens alone, placed from the catalogue."""
    bench = Bench(empty=True)
    bench.add_lens(part_number, 100.0)
    bench.set_image_z(200.0)
    model = bench._tools.model
    return model, model.state.lenses[0]


def passes(state: OpticalState, heights_mm: list[float]) -> list[bool]:
    """Whether a ray parallel to the axis at each of these heights reaches the image plane."""
    optic = build_optic(state)
    zeros, ones = np.zeros(len(heights_mm)), np.ones(len(heights_mm))
    z = -5.0 * ones  # in front of the lens, whose front vertex is Optiland's z = 0
    rays = RealRays(zeros, np.array(heights_mm), z, zeros, zeros, ones, ones, 0.55 * ones)
    optic.surfaces.trace(rays)
    return [bool(intensity > 0.0) for intensity in rays.i]  # a blocked ray has none left


# ------------------------------------------------------------------ light and glass


@pytest.mark.parametrize(("part_number", "clear_mm", "outside_mm"), [ASPHERE, EDMUND])
def test_a_placed_lens_has_both_sizes(part_number, clear_mm, outside_mm):
    _model, lens = model_with(part_number)
    assert 2.0 * lens.semi_aperture == pytest.approx(clear_mm)
    assert lens.outside_diameter_mm == pytest.approx(outside_mm)


@pytest.mark.parametrize(
    ("part_number", "outside_mm"),
    [("33214", 12.5), ("33222", 12.5), ("33230", 12.5), ("33219", 25.0), ("69714", 6.0)],
)
def test_a_cylinder_is_as_wide_as_its_name_says_not_its_file(part_number, outside_mm):
    """ "LENS CYL 12.5 DIA X 12.5 FL": its file has 13.5 mm, which its curved face (radius
    6.48 mm) does not reach, so it could not be made into a solid."""
    _model, lens = model_with(part_number)
    assert lens.outside_diameter_mm == outside_mm
    assert all(face.reach_mm >= 0.5 * outside_mm for face in lens.whole_glass().surfaces)


@pytest.mark.parametrize(("part_number", "clear_mm", "outside_mm"), [ASPHERE, EDMUND])
def test_a_ray_between_the_clear_aperture_and_the_rim_is_stopped(part_number, clear_mm, outside_mm):
    model, lens = model_with(part_number)
    inside, between = 0.5 * clear_mm - 0.05, 0.25 * (clear_mm + outside_mm)
    assert passes(model.state, [inside, between]) == [True, False]

    lens.semi_aperture = 0.5 * outside_mm  # the whole glass clear, the ray gets through
    assert passes(model.state, [inside, between]) == [True, True]


@pytest.mark.parametrize(("part_number", "clear_mm", "outside_mm"), [ASPHERE, EDMUND])
def test_outline_label_and_gaps_use_the_outside(part_number, clear_mm, outside_mm):
    model, lens = model_with(part_number)
    (body,) = lens_outline(lens).bodies
    assert np.max(body[1]) == pytest.approx(0.5 * outside_mm)
    diameter = lens_label_text(lens, model.lens_focal_length_mm(0)).split(", ")[1]
    assert float(diameter.removeprefix("Ø")) == pytest.approx(outside_mm, abs=0.05)
    _surface, face_mm, glass_mm = facing_surface(lens, at_back=False)
    assert face_mm == glass_mm == pytest.approx(0.5 * outside_mm)


def test_a_thorlabs_lens_passes_light_through_the_whole_glass():
    """To its 12.7 mm rim, though Thorlabs states only 11.43 mm as clear."""
    model, lens = model_with("LA1509-A")
    assert (lens.semi_aperture, lens.has_outside_size) == (12.7, False)
    assert lens.outside_semi_diameter_mm == 12.7
    assert passes(model.state, [11.4, 12.6, 12.8]) == [True, True, False]


def test_a_lens_put_in_place_of_a_saved_one_brings_its_own_sizes():
    """An untouched lens of an old design keeps its one size; a new one in its place has two."""
    model, lens = model_with("32919")
    lens.outside_diameter_mm = None  # as saved before #145
    model.replace_lens(0, make_lens(CATALOG["32919"], lens.z))
    (new,) = model.state.lenses
    assert (new.semi_aperture, new.outside_diameter_mm) == pytest.approx((12.0, 25.0))


@pytest.mark.parametrize(
    ("part_number", "clear_mm", "outside_mm"), [("ACT508-200-A", 50.8, 50.8), EDMUND]
)
def test_a_search_goes_by_the_outside_diameter_and_gives_both(part_number, clear_mm, outside_mm):
    """25 finds Edmund's 25 mm lens, though less of it is clear."""
    tools = tools_for_empty_bench()
    (found,) = tools.search_lenses(part_number, min_diameter_mm=outside_mm)["lenses"]
    assert (found["part_number"], found["outside_diameter_mm"]) == (part_number, outside_mm)
    assert found["clear_diameter_mm"] == pytest.approx(clear_mm)

    search = Bench(empty=True).search_lenses
    assert [entry.part_number for entry in search(part_number, min_diameter_mm=outside_mm)] == [
        part_number
    ]
    assert not search(part_number, min_diameter_mm=outside_mm + 0.1)


def test_a_search_judges_a_lens_of_one_size_by_it_and_a_rectangle_by_its_height():
    def found(part_number: str, diameter_mm: float) -> bool:
        return bool(search_catalog([CATALOG[part_number]], min_diameter_mm=diameter_mm))

    pair = CATALOG["MAP105050-A"]
    assert pair.outside_diameter_mm is None
    assert found("MAP105050-A", pair.clear_diameter_mm)
    assert not found("MAP105050-A", pair.clear_diameter_mm + 0.1)
    assert found("LJ1075L1", 20.0) and not found("LJ1075L1", 20.1)  # 22 x 20 mm of glass


# ------------------------------------------------------------------ project files


def test_a_file_has_the_new_key_only_for_a_lens_with_a_separate_size():
    """RayCrafter 0.1.7 refuses a key it does not know: it opens a design with LA1509-A."""
    model, _lens = model_with("32919")
    data = project_to_dict(model.state)
    (element,) = data["elements"]
    assert element["part"]["outside_diameter_mm"] == 25.0
    assert project_from_dict(data).lenses[0].outside_diameter_mm == 25.0

    model, _lens = model_with("LA1509-A")
    (element,) = project_to_dict(model.state)["elements"]
    # 0.1.7's own list of a part's keys
    assert set(element["part"]) == {"vendor", "part_number", "mount_type", "clear_diameter_mm"}


def test_an_old_file_keeps_its_one_size():
    model, lens = model_with("32919")
    lens.outside_diameter_mm = None  # as saved before #145
    (opened,) = project_from_dict(project_to_dict(model.state)).lenses
    assert (opened.outside_semi_diameter_mm, opened.has_outside_size) == (12.0, False)


def test_a_file_with_an_outside_size_below_the_clear_one_is_refused():
    model, _lens = model_with("32919")
    data = project_to_dict(model.state)
    data["elements"][0]["part"]["outside_diameter_mm"] = 20.0
    with pytest.raises(ProjectFileError, match="outside diameter of 20"):
        project_from_dict(data)


# ------------------------------------------------------------------ return pass, tolerances


def test_the_return_pass_has_both_sizes_and_follows_a_change_of_them():
    model = double_pass_bench().model  # AC254-100-A, LA1509-A, the mirror, then the way back
    model.replace_lens(1, make_lens(CATALOG["32919"]))
    for index in (1, 5):
        lens = model.state.elements[index]
        assert lens.part_number == "32919"
        assert (lens.semi_aperture, lens.outside_diameter_mm) == pytest.approx((12.0, 25.0))


def test_a_lens_built_off_centre_clips_at_its_clear_aperture_and_keeps_its_glass():
    """1 mm too high, 32919 is clear from -11 to 13 mm; its glass is from -11.5 to 13.5."""
    model, _lens = model_with("32919")
    build = perturbed(model.state, {0: ElementErrors(decentre_y_mm=1.0)})
    assert passes(build, [-11.2, -10.9, 12.9, 13.2]) == [False, True, True, False]
    assert build.lenses[0].outside_diameter_mm == 25.0
