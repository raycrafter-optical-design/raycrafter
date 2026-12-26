"""Optimising one gap for a goal (issue #38): collimate the output, or focus on the image plane."""

import copy

import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import analysis, gaps
from raycrafter.core.gap_optimisation import (
    COLLIMATE,
    FOCUS,
    element_end_behind_gap,
    optimise_gap,
    set_air_thicknesses,
)
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.model import OpticalModel
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.windows import make_window


@pytest.fixture(scope="module")
def catalog():
    from raycrafter.lenscatalog import thorlabs

    return thorlabs.load_lenses()


def make_bench(catalog, lenses, beam_diameter_mm=10.0, image_z=600.0) -> OpticalModel:
    """A bench of (part number or paraxial focal length, front z) pairs."""
    model = OpticalModel(catalog, empty=True)
    for part, front_z in lenses:
        if isinstance(part, float):
            model.insert_element(model.make_paraxial_lens(part, front_z))
        else:
            model.insert_element(model.make_lens(part, front_z))
    model.state.image_z = image_z
    model.state.selected_field.diameter_mm = beam_diameter_mm
    return model


@pytest.mark.parametrize(
    ("second_focal_length_mm", "expected_gap_mm"), [(50.0, 150.0), (-50.0, 50.0)]
)
def test_a_paraxial_pair_collimates_at_the_sum_of_focal_lengths(
    catalog, second_focal_length_mm, expected_gap_mm
):
    model = make_bench(catalog, [(100.0, 100.0), (second_focal_length_mm, 180.0)])
    result = model.optimise_gap(0, COLLIMATE)
    assert result.gap_after_mm == pytest.approx(expected_gap_mm, abs=1e-3)
    assert result.merit_after == pytest.approx(0.0, abs=1e-3)
    assert not result.at_bound


@pytest.mark.parametrize(("flip_second", "expected_gap_mm"), [(False, 146.88), (True, 140.50)])
def test_a_real_doublet_pair_collimates_at_the_stored_gap(catalog, flip_second, expected_gap_mm):
    """AC254-100-A then AC254-050-A, 10 mm beam at 555 nm; as a dense, even sampling of
    the beam gives (146.878 and 140.497 mm). The trial in issue #38 counted every ray of
    Optiland's rings alike, rim and all (146.83 and 140.49 mm)."""
    model = make_bench(catalog, [("AC254-100-A", 100.0), ("AC254-050-A", 220.0)])
    if flip_second:
        model.flip_lens(1)
    result = model.optimise_gap(0, COLLIMATE)
    assert result.gap_after_mm == pytest.approx(expected_gap_mm, abs=0.02)
    assert result.merit_after < result.merit_before / 100


def test_optimising_does_not_change_the_bench(catalog):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    state_before = copy.deepcopy(model.state)
    model.optimise_gap(0, COLLIMATE)
    assert model.state == state_before


def test_collimating_one_beam_puts_the_image_plane_just_behind_the_last_lens(catalog):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    model.apply_gap_optimisation(model.optimise_gap(0, COLLIMATE), lock=True)
    assert model.air_gaps()[0].width_mm == pytest.approx(150.0, abs=1e-3)
    assert model.air_gaps()[0].locked
    assert model.air_gaps()[1].width_mm == pytest.approx(1.0)


def test_focusing_keeps_the_image_plane_where_it_is(catalog):
    model = make_bench(catalog, [("AC254-100-A", 100.0), ("AC254-050-A", 180.0)], image_z=300.0)
    result = model.optimise_gap(0, FOCUS)
    model.apply_gap_optimisation(result)
    assert model.state.image_z == 300.0
    assert model.air_gaps()[0].width_mm == pytest.approx(result.gap_after_mm)
    # The merit is the RMS spot radius on the image plane, as the spot diagram shows it.
    assert analysis.trace_spot(model.state).rms_radius * 1000 == pytest.approx(result.merit_after)
    assert result.merit_after < result.merit_before


def test_the_source_gap_collimates_a_point_source(catalog):
    """A beam diverging from a point 50 mm in front of the source plane is collimated by a
    f = 100 mm lens 100 mm from the point: 50 mm from the source plane."""
    model = make_bench(catalog, [(100.0, 150.0)])
    model.set_source_gap_locked(False)
    model.state.source_z = 50.0
    model.state.selected_field.vergence_dioptres = -20.0
    result = model.optimise_gap(SOURCE_GAP_INDEX, COLLIMATE)
    assert result.gap_after_mm == pytest.approx(50.0, abs=1e-3)


def test_a_solution_out_of_range_is_reported_at_the_bound(catalog):
    """f = 100 then f = -500 would collimate at a gap of -400 mm: the best is the shortest."""
    model = make_bench(catalog, [(100.0, 100.0), (-500.0, 150.0)])
    result = model.optimise_gap(0, COLLIMATE)
    assert result.at_bound
    assert result.gap_after_mm == pytest.approx(result.shortest_gap_mm)


def test_a_gap_that_gains_by_clipping_rays_is_not_chosen(catalog):
    """The second lens is only 2 mm across. Collimated, the beam would be 10 mm wide there,
    so only a few central rays would get through (a near-perfect merit, by clipping). With
    every ray through, the beam must be squeezed through it near the focus of the first lens."""
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)], beam_diameter_mm=20.0)
    model.state.elements[1].semi_aperture = 1.0
    result = model.optimise_gap(0, COLLIMATE)
    assert result.rays_through_after == result.rays_launched
    assert result.gap_after_mm < 110.0  # nowhere near 150 mm


@pytest.mark.parametrize(
    ("lock", "element_index", "goal", "message"),
    [
        ("gap", 0, COLLIMATE, "locked"),
        (None, 1, COLLIMATE, "image plane"),  # the gap to the image plane
        ("image", 0, FOCUS, "image plane is locked"),
        (None, 0, "sharpen", "goal"),
        (None, SOURCE_GAP_INDEX, COLLIMATE, "source plane is locked"),
    ],
)
def test_gaps_that_cannot_be_optimised_are_refused(catalog, lock, element_index, goal, message):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    if lock == "gap":
        model.set_gap_locked(0, True)
    elif lock == "image":
        model.set_gap_locked(1, True)
    with pytest.raises(ValueError, match=message):
        optimise_gap(model.state, element_index, goal)


def test_agents_can_ask_without_applying(catalog):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    tools = DesignTools(model)
    result = tools.optimise_gap(0, "collimate", apply=False)
    assert result["optimisation"]["gap_after_mm"] == pytest.approx(150.0, abs=1e-3)
    assert result["elements"][0]["gap_after_mm"] == pytest.approx(80.0)

    result = tools.optimise_gap(0, "collimate", lock=True)
    assert result["elements"][0]["gap_after_mm"] == pytest.approx(150.0, abs=1e-3)
    assert result["elements"][0]["gap_after_locked"]


# ------------------------------------------------------------------ suggesting a flip (#56)


def doublet_pair(catalog, flip_second: bool = False) -> OpticalModel:
    """AC254-100-A then AC254-050-A with a 20 mm beam: the example in issue #56."""
    model = make_bench(
        catalog, [("AC254-100-A", 100.0), ("AC254-050-A", 220.0)], beam_diameter_mm=20.0
    )
    if flip_second:
        model.flip_lens(1)
    return model


def test_flipping_the_second_doublet_is_suggested(catalog):
    """In catalogue orientation the residual is about 507 µrad; flipped, about 75 µrad."""
    model = doublet_pair(catalog)
    result = model.optimise_gap(0, COLLIMATE)
    assert result.merit_after == pytest.approx(507, abs=5)
    assert result.flip_element_index == 1
    assert result.flipped_merit == pytest.approx(75.2, abs=2)
    assert result.flipped_gap_mm == pytest.approx(140.374, abs=0.01)
    assert not model.state.elements[1].flipped  # suggested, not done


def test_no_flip_is_suggested_once_the_lens_is_the_right_way_round(catalog):
    result = doublet_pair(catalog, flip_second=True).optimise_gap(0, COLLIMATE)
    assert result.flip_element_index is None and result.flipped_merit is None


def test_paraxial_lenses_are_never_suggested_for_flipping(catalog):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    assert model.optimise_gap(0, COLLIMATE).flip_element_index is None


def test_applying_the_suggested_flip(catalog):
    model = doublet_pair(catalog)
    result = model.optimise_gap(0, COLLIMATE)
    model.apply_gap_optimisation(result, flip=True)
    assert model.state.elements[1].flipped
    assert model.air_gaps()[0].width_mm == pytest.approx(result.flipped_gap_mm)


def test_a_flip_that_was_not_suggested_is_refused(catalog):
    model = doublet_pair(catalog, flip_second=True)
    with pytest.raises(ValueError, match="would not do clearly better"):
        model.apply_gap_optimisation(model.optimise_gap(0, COLLIMATE), flip=True)


def test_agents_flip_only_when_they_ask(catalog):
    tools = DesignTools(doublet_pair(catalog))
    result = tools.optimise_gap(0, "collimate")
    assert result["optimisation"]["flip_element_index"] == 1
    assert not result["elements"][1]["flipped"]

    tools = DesignTools(doublet_pair(catalog))
    result = tools.optimise_gap(0, "collimate", flip_if_better=True)
    assert result["elements"][1]["flipped"]
    assert result["elements"][0]["gap_after_mm"] == pytest.approx(140.374, abs=0.01)


# ------------------------------------------------------------------ where it is measured (#66)


def point_source_bench(catalog, lenses) -> OpticalModel:
    """An object point 80 mm in front of the first of the (focal length, z) paraxial lenses."""
    model = make_bench(catalog, lenses)
    model.set_finite_object(True)
    model.set_source_gap_locked(False)
    model.state.source_z = model.state.elements[0].z - 80.0
    return model


def test_a_point_source_is_put_at_the_focus_of_the_first_lens(catalog):
    """Collimating after the first lens sets the source gap to its focal length, whatever the
    lenses behind do; collimating the system's output gives another gap."""
    # 250 mm apart, the pair sends out a point source's light parallel when it is 200 mm in
    # front: by paraxial ray transfer, u' = u (1 - d / 50 - s (3 / 100 - d / 5000)), 0 there.
    # (150 mm apart, the output angle would be -2 u wherever the source is: no best gap.)
    model = point_source_bench(catalog, [(100.0, 300.0), (50.0, 550.0)])
    after_first = model.optimise_gap(SOURCE_GAP_INDEX, COLLIMATE, measure_after_element_index=0)
    assert after_first.gap_after_mm == pytest.approx(100.0, abs=1e-3)
    assert after_first.merit_after == pytest.approx(0.0, abs=0.01)
    assert after_first.measured_after_element_index == 0

    system = model.optimise_gap(SOURCE_GAP_INDEX, COLLIMATE)
    assert system.measured_after_element_index == 1
    assert system.gap_after_mm == pytest.approx(200.0, abs=1e-3)


def test_collimating_after_an_element_ignores_the_lenses_behind_it(catalog):
    """A third lens would spoil collimation, and its rim (1 mm) would clip the beam."""
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0), (80.0, 400.0)])
    model.state.elements[2].semi_aperture = 1.0
    state_before = copy.deepcopy(model.state)
    result = model.optimise_gap(0, COLLIMATE, measure_after_element_index=1)
    assert result.gap_after_mm == pytest.approx(150.0, abs=1e-3)
    assert result.rays_through_after == result.rays_launched
    assert model.state == state_before

    model.apply_gap_optimisation(result)
    assert model.air_gaps()[0].width_mm == pytest.approx(150.0, abs=1e-3)
    assert model.air_gaps()[1].width_mm == pytest.approx(220.0)  # the third lens moved too


def test_a_flip_is_judged_where_the_light_is_measured(catalog):
    model = doublet_pair(catalog)
    model.insert_element(model.make_paraxial_lens(80.0, 450.0))
    result = model.optimise_gap(0, COLLIMATE, measure_after_element_index=1)
    assert result.flip_element_index == 1
    assert result.flipped_merit == pytest.approx(75.2, abs=2)


def test_the_element_behind_a_gap_is_the_next_lens_or_its_assembly(catalog):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0), (80.0, 200.0), (60.0, 300.0)])
    assert element_end_behind_gap(model.state, SOURCE_GAP_INDEX) == 0
    assert element_end_behind_gap(model.state, 0) == 1
    model.make_assembly(1, 2)
    assert element_end_behind_gap(model.state, 0) == 2


@pytest.mark.parametrize(
    ("goal", "measure_after", "message"),
    [
        (FOCUS, 1, "image plane"),
        (COLLIMATE, 0, "behind this gap"),  # in front of the gap
        (COLLIMATE, 2, "behind this gap"),  # no such lens
    ],
)
def test_places_that_cannot_be_measured_are_refused(catalog, goal, measure_after, message):
    model = make_bench(catalog, [(100.0, 100.0), (50.0, 180.0)])
    with pytest.raises(ValueError, match=message):
        model.optimise_gap(0, goal, measure_after_element_index=measure_after)


def test_agents_choose_where_to_measure(catalog):
    tools = DesignTools(point_source_bench(catalog, [(100.0, 100.0), (50.0, 250.0)]))
    result = tools.optimise_gap(SOURCE_GAP_INDEX, "collimate", measure_after_element=0)
    assert result["source"]["gap_to_first_lens_mm"] == pytest.approx(100.0, abs=1e-3)
    assert result["optimisation"]["measured_after_element_index"] == 0
    with pytest.raises(ValueError, match="no element 5"):
        tools.optimise_gap(0, "collimate", measure_after_element=5)


def test_a_tilted_plate_stays_as_thick_while_the_gaps_are_tried():
    """The search moves the surfaces of one Optiland system; Optiland then put the faces of a plate
    at 45 degrees back a whole thickness apart along the axis, so that it was too thick (#593)."""
    state = OpticalState(
        elements=[
            make_paraxial_lens(75.0, 100.0, 50.0),
            make_window(25.4, 5.0, "N-BK7", z=140.0),
        ],
        fields=[BeamField(diameter_mm=8.0)],
        image_z=178.0,
    )
    state.elements[1].tilt_x_deg = 45.0
    optic = build_optic(state)
    gaps.set_gap(state, 0, 45.0)
    set_air_thicknesses(optic, state)
    fresh = build_optic(state)
    for moved, built in zip(list(optic.surfaces)[1:], list(fresh.surfaces)[1:], strict=True):
        for name in ("x", "y", "z", "rx", "ry", "rz"):
            there, wanted = (float(getattr(each.geometry.cs, name)) for each in (moved, built))
            assert there == pytest.approx(wanted, abs=1e-9)
