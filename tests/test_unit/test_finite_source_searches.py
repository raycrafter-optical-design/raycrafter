"""The searches for light from a finite distance (#618): lenses that collimate a source, and lenses that
image an object. Checked against the lens equation and against RayCrafter's own analyses."""

import math
from dataclasses import replace

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import collimator_adapter, fast_trace, imaging_adapter
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.imaging_request import ImagingRequest, checked_imaging
from raycrafter.core.imaging_search import (
    find_imaging_lenses,
    imaging_light,
    with_object_points,
)
from raycrafter.core.lens_shapes import lens_shape_table
from raycrafter.core.model import OpticalModel
from raycrafter.core.oriented_lenses import lenses_for_search
from raycrafter.core.own_design import own_lenses
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.own_design_judged import collimator_judged, imaging_judged
from raycrafter.core.source_forms import (
    COLLIMATOR,
    IMAGING,
    NA,
    SOURCE_MM,
    collimator_form,
    imaging_form,
    is_wide,
)
from raycrafter.core.tube_lens_request import checked
from raycrafter.core.wavefront_results import compute_psf
from raycrafter.lenscatalog.vendors import load_catalog
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog

VISIBLE_NM = (500.0, 550.0, 600.0)
ASKED = ImagingRequest(
    2.0, 0.05, 1.0, NEAR_INFRARED_NM, longest_mm=1100.0, designs=3, as_built=False
)


def two_lenses(gap_mm: float = 20.0) -> OpticalModel:
    """An achromat turned round and another behind it."""
    model = OpticalModel(load_catalog(), empty=True)
    model.add_lens("AC254-100-A")
    model.flip_lens(0)
    model.add_lens("AC254-150-A")
    model.set_gap(0, gap_mm)
    return model


# ----------------------------------------------------------------- the fast code


def test_the_fast_rays_from_object_points_have_the_wavefronts_of_the_bench():
    parts = ("AC254-100-A", "AC254-150-A")
    lenses = lenses_for_search(
        lens_shape_table(),
        VISIBLE_NM,
        lambda entry: None if entry.part_number in parts else "another",
        2.0,
        False,
        None,
        too_narrow="too narrow",
    )
    oriented = lenses.oriented
    named = [
        (lenses.parts[shape].part_number, bool(turned))
        for shape, turned in zip(oriented.shape_index, oriented.reversed, strict=True)
    ]
    pair = np.array([[named.index((parts[0], True)), named.index((parts[1], False))]])
    light = fast_trace.PointLight(
        1.0, 1.0, VISIBLE_NM, True, (0.0, 0.5, 1.0), numerical_aperture=0.08, object_half_mm=3.0
    )
    distance_mm = np.array([95.0])
    traced = fast_trace.trace(oriented, pair, np.array([[20.0]]), distance_mm, light)

    state = with_object_points(two_lenses().state, light)
    state.source_gap_locked = False
    state.source_z = state.elements[0].z - 95.0
    state.image_z = state.elements[-1].back_z + float(traced.focus_mm[0])
    on_bench = [
        compute_psf(replace(state, selected_field_index=number), with_picture=False)
        for number in range(len(state.fields))
    ]
    waves = [psf.rms_wavefront_waves for psf in on_bench]
    assert np.ravel(traced.rms_waves[0]) == pytest.approx(waves, abs=0.005)
    # The sums of the third order rank by nearly the same figure
    sums = fast_trace.third_order(oriented, pair, np.array([[20.0]]), distance_mm, light)
    assert float(sums.merit[0]) == pytest.approx(float(traced.merit[0]), rel=0.15)


# --------------------------------------------------------------------- imaging


@pytest.fixture(scope="module")
def imaged():
    return find_imaging_lenses(ASKED, small_catalog())


def test_every_design_has_the_magnification_and_the_room(imaged):
    assert imaged.designs
    for design in imaged.designs:
        state = design.state
        object_mm = state.elements[0].z - state.source_z
        assert object_mm == pytest.approx(design.pupil_distance_mm)
        assert object_mm + design.measures.length_mm <= ASKED.longest_mm + 1.0
        # By the chief rays of a small object, whose image is upside down
        small = replace(checked_imaging(ASKED), object_mm=0.02)
        bench = with_object_points(replace(state), imaging_light(small))
        chief = compute_design_summary(bench).chief_ray_image_mm
        assert bench.fields[-1].height_y_mm == pytest.approx(-0.01)
        assert chief[-2][1] / 0.01 == pytest.approx(1.0, abs=0.01)


def test_one_lens_at_1_to_1_stands_two_focal_lengths_from_object_and_image():
    found = find_imaging_lenses(replace(ASKED, most_lenses=1), small_catalog())
    single = found.designs[0]
    focal_mm = single.measures.focal_length_mm
    whole_mm = single.pupil_distance_mm + single.measures.length_mm
    # The principal planes of a thick lens lie a few millimetres apart
    assert 4.0 * focal_mm < whole_mm < 4.0 * focal_mm + 8.0


def test_a_second_lens_is_no_worse_and_the_numbers_of_lenses_are_compared(imaged):
    rows = {row.lenses: row for row in imaged.by_lens_count}
    assert set(rows) == {1, 2}
    assert imaged.lens_count_advice
    assert any("have the magnification" in line for line in imaged.covered)


def test_a_point_is_imaged_on_the_axis_alone():
    found = find_imaging_lenses(
        replace(ASKED, object_mm=0.0, magnification=2.0, most_lenses=1), small_catalog()
    )
    best = found.designs[0]
    assert len(best.measures.strehl) == 1
    values = {**imaging_form().starting_values(), "object_mm": 0.0, "magnification": 2.0}
    reporter = imaging_adapter.reporter_of(checked_imaging(imaging_adapter.request_of(values)))
    shown = reporter.design(best, "found 1", "found", 1, False)
    assert shown.curve is None and shown.places[0][0] == ""
    assert "Magnification" not in {fact.name for fact in shown.facts}


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"numerical_aperture": 0.0}, "NA"),
        ({"numerical_aperture": 0.5, "magnification": 0.4}, "above 1"),
        ({"magnification": -1.0}, "magnification"),
        ({"longest_mm": 15.0}, "room"),
        ({"most_lenses": 3}, "from 1 to 2"),
        ({"free_space_mm": 20.0, "most_lenses": 1}, "at least 2"),
        ({"free_space_mm": 20.0, "free_space_at": "before"}, "between the lenses"),
        ({"object_mm": -1.0}, "width of the object"),
    ],
)
def test_what_makes_no_sense_is_refused(changes, words):
    with pytest.raises(ValueError, match=words):
        checked_imaging(replace(ASKED, **changes))


def test_a_checked_request_can_be_checked_again():
    once = checked_imaging(ASKED)
    assert checked_imaging(once) == once


def test_a_space_between_the_lenses_is_kept():
    found = find_imaging_lenses(replace(ASKED, free_space_mm=60.0), small_catalog())
    assert found.designs
    for design in found.designs:
        assert design.space_and_pulse.free_between_mm[0] >= 60.0 - 1e-3


# ----------------------------------------------------------------- a source collimated


def collimator_values(**changes) -> dict:
    asked = {
        NA: 0.05,
        "beam_mm": 20.0,
        "from_nm": 980.0,
        "to_nm": 980.0,
        "longest": 300.0,
        "most_lenses": 1,
    }
    return {**collimator_form().starting_values(), **asked, **changes}


def test_a_collimator_found_makes_the_light_of_its_source_parallel():
    result = collimator_adapter.find_turned(
        collimator_values(),
        {"designs": 2, "as_built": False},
        (300.0, 5.0),
        small_catalog(),
    )
    for design in result.designs:
        light = compute_collimation(design.state)
        assert light.divergence_urad < light.diffraction_angle_urad
        assert light.output_diameter_mm == pytest.approx(20.0, rel=0.06)
        assert design.state.elements[0].part_number == design.parts[0].part_number
        assert design.state.source_z < design.state.elements[0].z


def test_the_names_and_the_advice_are_in_the_order_on_the_bench():
    assert collimator_adapter.turned_name("A + B (turned round)") == "B + A (turned round)"
    assert collimator_adapter.turned_name("") == ""
    result = collimator_adapter.find_turned(
        collimator_values(most_lenses=2),
        {"designs": 3, "as_built": False},
        (300.0, 5.0),
        small_catalog(),
    )
    names = {design.name for design in result.designs}
    named = [row.name for row in result.by_lens_count if row.position]
    assert named and set(named) <= names
    assert any(result.lens_count_advice.endswith(f": {name}.") for name in named)


def test_the_best_with_each_number_of_lenses_is_listed_for_a_wide_source(monkeypatch):
    values = collimator_values(**{SOURCE_MM: 1.0})
    found = collimator_adapter.find_turned(values, {}, (300.0, 5.0), small_catalog())
    assert not any("bought" in line for line in found.covered)
    single = found.designs[0]
    part = single.parts[0]
    # Three lenses do best, so that the best one and the best two both have to be put in the list
    shares = {
        "3 a": 99.0,
        "3 b": 98.0,
        "3 c": 97.0,
        "3 d": 96.0,
        "2 a": 90.0,
        "2 b": 89.0,
        "1 a": 80.0,
    }
    designs = [replace(single, name=name, parts=[part] * int(name[0])) for name in shares]
    monkeypatch.setattr(collimator_adapter, "LISTED", 4)
    monkeypatch.setattr(
        collimator_adapter, "parallel_share", lambda design, _mm: shares.get(design.name, 0.0)
    )
    result = collimator_adapter._by_share(replace(found, designs=designs), 1.0)
    assert [design.name for design in result.designs] == ["3 a", "3 b", "2 a", "1 a"]


def test_a_wide_source_is_judged_by_how_little_the_lenses_add():
    values = collimator_values(**{SOURCE_MM: 1.0})
    assert is_wide(values) and not is_wide(collimator_values(**{SOURCE_MM: 0.01}))
    bench = OpticalModel(small_catalog(), empty=True)
    bench.add_lens("ACT508-200-B")
    own = judge(COLLIMATOR, values, bench.state)
    assert 50.0 < own.design.value <= 100.0 and own.design.low is None
    assert own.bench.light_guide is not None
    # The blur of the lens is a small part of the source's width: 100 % is the most there is
    spread = {fact.name: fact.value for fact in own.design.facts}
    assert spread["Spread by the source"] == "0.29\u00b0"  # 1 mm over 200 mm
    assert spread["Spread by the source"] == f"{math.degrees(1.0 / 200.0):.2g}\u00b0"


# ----------------------------------------------------------------------- one's own


def test_ones_own_lenses_that_cannot_do_it_say_why():
    model = OpticalModel(load_catalog(), empty=True)
    model.add_lens("LC1611-B")  # it diverges
    imaging = checked_imaging(ASKED)
    with pytest.raises(ValueError, match="make no image"):
        imaging_judged(own_lenses(model.state), imaging)
    request = checked(collimator_adapter.request_of(collimator_values()))
    with pytest.raises(ValueError, match="cannot make the light of a source parallel"):
        collimator_judged(own_lenses(model.state), request)


def test_ones_own_lenses_are_judged_where_the_magnification_puts_the_object():
    model = two_lenses()
    values = {**imaging_form().starting_values(), "room_object_mm": 170.0, "longest": 200.0}
    own = imaging_judged(
        own_lenses(model.state), checked_imaging(imaging_adapter.request_of(values))
    )
    notes = " ".join(own.notes)
    assert "At the object there are" in notes and "mm long, more than" in notes
    shown = imaging_adapter.edge_magnification(
        own.state, checked_imaging(imaging_adapter.request_of(values))
    )
    assert shown == pytest.approx(2.0, abs=0.02)


# ------------------------------------------------------------------------ scripts


def test_a_script_finds_both_and_opens_them():
    bench = Bench(empty=True)
    bench._catalog = small_catalog()
    imaged = bench.find_imaging_lenses(
        0.0, 0.05, 1.0, [980.0], 1100.0, most_lenses=1, designs=1, as_built=False
    )
    assert bench.open_found_design(imaged.designs[0])
    assert bench._state().has_finite_object
    with pytest.raises(ValueError, match="NA of the source"):
        bench.find_collimator(0.0, 10.0, [980.0])
    with pytest.raises(ValueError, match="at least one wavelength"):
        bench.find_collimator(0.1, 10.0, [])


def test_the_forms_say_what_cannot_be():
    form = imaging_adapter.joined_form()
    start = form.starting_values()
    assert form.key == IMAGING and form.problem(start) == ("", "")
    for changes, row in (
        ({"magnification": 0.05}, "magnification"),
        ({"room_object_mm": 290.0}, "longest"),
        ({"free_space": True, "most_lenses": 1}, "free_space"),
    ):
        assert form.problem({**start, **changes})[0] == row
