"""The optimiser's first step (#593): several gaps at once, with the lenses as they are.

The gaps expected are worked out here from the thin-lens equations, not with RayCrafter.
"""

import copy
from dataclasses import replace

import numpy as np
import pytest

from raycrafter.core import assemblies, examples, gap_search, gaps, return_pass
from raycrafter.core.analysis import trace_spot
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_check import DesignCheck, TargetResult, best_of, check_design
from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    RELAY,
    DesignRequest,
)
from raycrafter.core.fold_mirrors import make_mirror
from raycrafter.core.gap_descent import descend
from raycrafter.core.gap_optimisation import COLLIMATE, FOCUS, optimise_gap
from raycrafter.core.gap_search import apply_optimised_gaps, optimise_gaps
from raycrafter.core.gap_trials import Aims, GapTrials, set_gaps
from raycrafter.core.image_surface import set_image_radius
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens, make_paraxial_lens
from raycrafter.core.state import BeamField, ObjectPoint, OpticalState
from raycrafter.lenscatalog import thorlabs
from tests.return_pass_benches import double_pass_bench
from tests.test_unit.test_cylinders import plano_convex


@pytest.fixture(scope="module")
def catalogue():
    return {entry.part_number: entry for entry in _entries()}


def _entries():
    loaded = thorlabs.load_lenses()
    return loaded.values() if isinstance(loaded, dict) else loaded


def thin(*lenses, fields, image_z, source_z=0.0) -> OpticalState:
    """A bench of ideal lenses, (focal length, z) each, 50 mm across."""
    return OpticalState(
        elements=[make_paraxial_lens(f_mm, z, 50.0) for f_mm, z in lenses],
        fields=list(fields),
        image_z=image_z,
        source_z=source_z,
    )


def doublets(catalogue, *lenses, fields, image_z, source_z=0.0) -> OpticalState:
    """A bench of catalogue lenses, (part number, front z, flipped) each."""
    elements = []
    for part, z, flipped in lenses:
        lens = make_lens(catalogue[part], z)
        lens.flipped = flipped
        elements.append(lens)
    return OpticalState(elements=elements, fields=list(fields), image_z=image_z, source_z=source_z)


BEAM = BeamField(diameter_mm=6.0)
POINTS = [ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.05) for height_mm in (0.0, 2.0)]


def after_mm(result) -> list[float]:
    return [change.after_mm for change in result.changes]


# ------------------------------------------------------------------------- known answers


@pytest.mark.parametrize(("second_f_mm", "gap_mm"), [(150.0, 200.0), (-25.0, 25.0)])
def test_a_beam_expander_has_its_lenses_the_sum_of_their_focal_lengths_apart(second_f_mm, gap_mm):
    state = thin((50.0, 100.0), (second_f_mm, 160.0), fields=[BEAM], image_z=400.0)
    magnification = abs(second_f_mm) / 50.0
    result = optimise_gaps(state, DesignRequest(EXPAND, (0,), magnification))
    assert after_mm(result) == pytest.approx([gap_mm], abs=1e-3)
    assert result.after.missed == ()
    if second_f_mm > 0.0:  # (a diverging lens far behind the focus is another valley)
        assert result.starts_agree and result.notes() == []


def test_a_three_lens_expander_has_the_gaps_of_its_magnification():
    """f = 50 and 100 mm d apart make a lens of f = 5000 / (150 - d). With f = 150 mm behind
    them the beam grows 150 / f times: 2.5 times for d = 200/3 (f = 60). The two focus
    f (50 - d) / 50 = -20 mm behind the second, which is in front of it, so the third stands
    150 - 20 = 130 mm behind the second."""
    state = thin((50.0, 100.0), (100.0, 180.0), (150.0, 330.0), fields=[BEAM], image_z=600.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0, 1), 2.5))
    assert after_mm(result) == pytest.approx([200.0 / 3.0, 130.0], abs=0.01)
    assert result.after.missed == ()


def test_a_4f_relay_of_an_object_off_the_focus():
    """f1 = 50, f2 = 100 mm, the object 40 mm in front of the first: a relay of twice the size
    is afocal, so the lenses are f1 + f2 = 150 mm apart, and the image is
    f2 - 4 (40 - f1) = 140 mm behind the second."""
    state = thin((50.0, 40.0), (100.0, 120.0), fields=POINTS, image_z=300.0)
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1), 2.0))
    assert after_mm(result) == pytest.approx([150.0, 140.0], abs=0.01)
    assert result.starts_agree and result.notes() == []


def test_a_4f_relay_of_scanned_beams_puts_the_image_at_the_image_of_the_source_plane():
    """The source plane on F of f1 = 50 mm; the lenses f1 + f2 apart; its image on F' of f2."""
    beams = [BeamField(diameter_mm=4.0, angle_deg=angle_deg) for angle_deg in (0.0, 3.0)]
    state = thin((50.0, 100.0), (100.0, 200.0), fields=beams, image_z=300.0, source_z=50.0)
    request = DesignRequest(EXPAND, (0,), 2.0)
    result = optimise_gaps(state, request)
    apply_optimised_gaps(state, request, result.changes, result.design)
    assert after_mm(result) == pytest.approx([150.0], abs=1e-3)
    assert state.image_z - state.elements[1].z == pytest.approx(100.0, abs=0.01)


def test_a_4f_relay_with_the_object_on_the_focus_does_not_settle_the_lens_gap():
    """The light is parallel between the lenses then, so any gap between them will do."""
    state = thin((50.0, 50.0), (100.0, 190.0), fields=POINTS, image_z=300.0)
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1), 2.0))
    assert after_mm(result)[1] == pytest.approx(100.0, abs=0.01)
    assert result.unsettled_gaps == (0,)
    assert result.starts_agree  # at designs as good, which is what counts
    assert any("does not settle" in note for note in result.notes())
    assert not any("searches from different gaps" in note for note in result.notes())


# --------------------------------------------------------- as today's optimisation of one gap


@pytest.mark.parametrize("smallest_gap_mm", [0.0, 0.5])
@pytest.mark.parametrize("second_z", [220.0, 130.0])
def test_one_gap_of_doublets_collimates_where_optimise_gap_does(
    catalogue, second_z, smallest_gap_mm
):
    lenses = (("AC254-100-A", 100.0, False), ("AC254-050-A", second_z, False))
    state = doublets(catalogue, *lenses, fields=[BeamField(diameter_mm=10.0)], image_z=600.0)
    one = optimise_gap(state, 0, COLLIMATE, consider_flips=False)
    several = optimise_gaps(
        state, DesignRequest(COLLIMATE_SOURCE, (0,), smallest_gap_mm=smallest_gap_mm)
    )
    assert after_mm(several) == pytest.approx([one.gap_after_mm], abs=2e-3)
    assert several.after.quality == pytest.approx(one.merit_after, rel=1e-3)


def test_one_gap_of_doublets_focuses_where_optimise_gap_does(catalogue):
    lenses = (("AC254-100-A", 100.0, False), ("AC254-050-A", 180.0, False))
    state = doublets(catalogue, *lenses, fields=[BeamField(diameter_mm=10.0)], image_z=300.0)
    one = optimise_gap(state, 0, FOCUS, consider_flips=False)
    several = optimise_gaps(state, DesignRequest(FOCUS_TO_SPOT, (0,)))
    assert after_mm(several) == pytest.approx([one.gap_after_mm], abs=2e-3)
    assert several.after.quality == pytest.approx(one.merit_after, rel=1e-3)


def test_one_gap_at_a_limit_is_where_optimise_gap_has_it():
    """f = 100 then f = -500 mm would collimate at a gap of -400 mm: the shortest is the best."""
    state = thin((100.0, 100.0), (-500.0, 150.0), fields=[BEAM], image_z=600.0)
    one = optimise_gap(state, 0, COLLIMATE)
    several = optimise_gaps(state, DesignRequest(COLLIMATE_SOURCE, (0,), smallest_gap_mm=0.0))
    assert one.at_bound and several.gaps_at_limit == (0,)
    assert after_mm(several) == pytest.approx([one.gap_after_mm], abs=1e-6)


def test_one_gap_gains_nothing_by_cutting_the_beam():
    """As ``test_a_gap_that_gains_by_clipping_rays_is_not_chosen`` for ``optimise_gap``."""
    state = thin((100.0, 100.0), (50.0, 180.0), fields=[BeamField(diameter_mm=20.0)], image_z=600)
    state.elements[1].semi_aperture = 1.0
    one = optimise_gap(state, 0, COLLIMATE)
    several = optimise_gaps(state, DesignRequest(COLLIMATE_SOURCE, (0,)))
    assert after_mm(several) == pytest.approx([one.gap_after_mm], abs=0.01)
    assert several.after.rays_through == several.after.rays_launched


# ------------------------------------------------------------------- targets and limits


def test_a_magnification_that_cannot_be_had_is_named_and_the_task_still_done():
    state = thin((50.0, 100.0), (150.0, 280.0), fields=[BEAM], image_z=400.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0,), 4.0))
    assert after_mm(result) == pytest.approx([200.0], abs=1e-3)
    assert [target.name for target in result.after.missed] == ["magnification"]
    assert "Target not met: magnification: 3x, not within 0.04x of 4x (25 % off)" in result.notes()


def test_a_length_that_cannot_be_had_is_named():
    state = thin((50.0, 100.0), (150.0, 280.0), fields=[BEAM], image_z=400.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0,), 3.0, longest_mm=150.0))
    assert [target.name for target in result.after.missed] == ["total length"]
    assert after_mm(result) == pytest.approx([200.0], abs=1e-3)


def test_a_task_that_cannot_be_done_is_named():
    """f = -50 and f = -100 mm collimate nothing."""
    state = thin((-50.0, 100.0), (-100.0, 180.0), fields=[BEAM], image_z=400.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0,), 2.0))
    assert result.after.missed[0].name == "collimated"
    assert result.after.order <= result.before.order


def test_a_length_that_can_be_had_is_kept():
    state = thin((50.0, 40.0), (100.0, 190.0), fields=POINTS, image_z=330.0)
    state.source_gap_locked = False
    result = optimise_gaps(state, DesignRequest(RELAY, (-1, 0, 1), 2.0, longest_mm=310.0))
    assert result.after.missed == ()
    assert sum(after_mm(result)) <= 310.01


def test_no_light_is_lost_at_a_rim_that_got_through_before():
    """With nothing in its way the collimated beam would be 18 mm wide on the second lens, which
    lets 14 mm through; as it is, the beam is 12 mm wide there."""
    state = thin((50.0, 100.0), (150.0, 250.0), fields=[BEAM], image_z=400.0)
    state.elements[1].semi_aperture = 7.0
    result = optimise_gaps(state, DesignRequest(COLLIMATE_SOURCE, (0,)))
    assert result.before.rays_through == result.before.rays_launched
    assert result.after.rays_through == result.after.rays_launched
    # 6 mm wide on f = 50 mm: 7 mm from the axis (50 + 50 * 7 / 3) mm behind it.
    assert after_mm(result) == pytest.approx([50.0 + 350.0 / 3.0], abs=0.02)


def test_a_rim_is_kept_clear_of_while_other_gaps_still_move():
    """Two gaps of a relay whose second lens cuts the outer point's light as it is: of equally good
    designs, one that lets it all through is chosen."""
    state = thin((50.0, 60.0), (100.0, 150.0), fields=POINTS, image_z=290.0)
    state.elements[1].semi_aperture = 4.5
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1)))
    assert sum(result.before.rays_through) < sum(result.before.rays_launched)
    assert result.after.rays_through == result.after.rays_launched
    assert result.after.task.met


def test_lenses_keep_the_smallest_gap():
    state = thin((100.0, 100.0), (-500.0, 150.0), fields=[BEAM], image_z=600.0)
    for smallest_gap_mm in (0.5, 2.0):
        request = DesignRequest(COLLIMATE_SOURCE, (0,), smallest_gap_mm=smallest_gap_mm)
        result = optimise_gaps(state, request)
        assert after_mm(result) == pytest.approx([smallest_gap_mm])


def test_the_smallest_gap_counts_from_where_curved_faces_touch(catalogue):
    """A concave face reaches towards its neighbour at its rim."""
    lenses = (("AC254-100-A", 100.0, True), ("ACN254-050-A", 150.0, False))
    if "ACN254-050-A" not in catalogue:
        pytest.skip("the catalogue has no such negative doublet")
    state = doublets(catalogue, *lenses, fields=[BEAM], image_z=400.0)
    touching_mm = gaps.minimum_gap_mm(state, 0)
    assert touching_mm > 0.0
    from raycrafter.core.gap_search import gap_ranges_mm

    shortest, _longest = gap_ranges_mm(state, DesignRequest(COLLIMATE_SOURCE, (0,)))
    assert shortest[0] == pytest.approx(touching_mm + 0.5)


def test_a_focus_inside_glass_is_seen_and_not_chosen(catalogue):
    """The first lens focuses 50 mm on. A field lens there, asked for the shortest way to
    collimate, would have the focus in its glass."""
    lenses = (("AC254-050-A", 100.0, False), ("AC254-100-A", 180.0, False))
    state = doublets(
        catalogue, *lenses, ("AC508-150-A", 320.0, False), fields=[BEAM], image_z=500.0
    )
    request = DesignRequest(EXPAND, (0, 1), 3.0)
    inside = copy.deepcopy(state)
    shift_mm = 41.0 - gaps.air_gaps(inside)[0].width_mm  # the focus is about 43 mm behind it
    for element in inside.elements[1:]:
        element.z += shift_mm
    assert check_design(inside, request).glass_foci == {1}
    assert check_design(state, request).glass_foci == frozenset()
    result = optimise_gaps(state, request)
    assert result.after.glass_foci == frozenset()
    assert result.improved


def test_the_result_is_never_worse_than_the_start_on_the_full_check(catalogue):
    """From the best design found, a second search may find no better one, but no worse one."""
    lenses = (("AC254-050-A", 50.0, True), ("AC254-100-A", 200.0, False))
    points = [replace(point, wavelength_nm=nm) for point in POINTS for nm in (486.0, 656.0)]
    state = doublets(catalogue, *lenses, fields=points, image_z=290.0)
    request = DesignRequest(RELAY, (0, 1), 2.0)
    first = optimise_gaps(state, request)
    apply_optimised_gaps(state, request, first.changes, first.design)
    # What was reported is what the design now has, by the spots the window shows.
    spots_um = [
        1e3 * trace_spot(replace(state, selected_field_index=number)).rms_radius
        for number in range(4)
    ]
    assert np.sqrt(np.mean(np.square(spots_um))) == pytest.approx(first.after.quality, rel=1e-6)
    assert first.after.order < first.before.order
    second = optimise_gaps(state, request)
    assert second.after.order <= second.before.order
    assert second.before.order == pytest.approx(first.after.order)


def test_an_image_plane_against_the_last_lens_is_no_focus(catalogue):
    """This relay has twice the size, and its best place for the image plane, 1 mm behind the last
    lens, where the beam is still wide: the quick trials must reject that as the full check
    does, or the search ends there and misses the designs that do focus."""
    lenses = (("AC254-050-A", 50.0, True), ("AC254-100-A", 160.0, False))
    state = doublets(
        catalogue, *lenses, ("AC254-200-A", 230.0, False), fields=POINTS, image_z=390.0
    )
    request = DesignRequest(RELAY, (0, 1, 2), 2.0)
    trials = GapTrials(state, request, frozenset())
    against = copy.deepcopy(state)
    set_gaps(against, request, np.array([147.76, 72.36, 1.0]))
    assert not check_design(against, request).task.met
    assert trials.evaluate(np.array([147.76, 72.36, 1.0])).order[0] > 0.0
    result = optimise_gaps(state, request)
    assert result.after.task.met


def test_a_design_that_is_already_right_is_left_alone():
    state = thin((50.0, 40.0), (100.0, 190.0), fields=POINTS, image_z=330.0)
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1), 2.0))
    assert after_mm(result) == pytest.approx([150.0, 140.0], abs=0.01)
    assert result.after.order <= result.before.order


# -------------------------------------------------------------------------- refusals


def two_lens_bench() -> OpticalState:
    return thin((50.0, 100.0), (150.0, 280.0), fields=[BEAM], image_z=400.0)


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        (DesignRequest("sharpen", (0,)), "task must be one of"),
        (DesignRequest(EXPAND, ()), "which gaps"),
        (DesignRequest(RELAY, (0,)), "has beams"),
        (DesignRequest(FOCUS_TO_SPOT, (0,), 2.0), "magnification can be asked"),
        (DesignRequest(EXPAND, (0,), -2.0), "more than 0"),
        (DesignRequest(EXPAND, (0,), longest_mm=0.0), "more than 0"),
        (DesignRequest(EXPAND, (0,), smallest_gap_mm=-1.0), "0 mm or more"),
        (DesignRequest(EXPAND, (0, 1)), "does not change the output beam"),
        (DesignRequest(FOCUS_TO_SPOT, (1,)), "Autofocus sets"),
    ],
)
def test_requests_that_make_no_sense_are_refused(request_, message):
    with pytest.raises(ValueError, match=message):
        optimise_gaps(two_lens_bench(), request_)


def test_beams_only_can_be_expanded():
    state = thin((50.0, 40.0), (100.0, 190.0), fields=POINTS, image_z=330.0)
    with pytest.raises(ValueError, match="has object points"):
        optimise_gaps(state, DesignRequest(EXPAND, (0,)))


def test_a_locked_gap_is_refused():
    state = two_lens_bench()
    state.elements[0].locked_to_next = True
    with pytest.raises(ValueError, match="This gap is locked"):
        optimise_gaps(state, DesignRequest(EXPAND, (0,)))


def test_a_locked_source_gap_is_refused():
    state = two_lens_bench()
    state.source_gap_locked = True
    with pytest.raises(ValueError, match="source plane is locked"):
        optimise_gaps(state, DesignRequest(EXPAND, (-1, 0)))


def test_a_locked_image_gap_is_refused():
    state = thin((50.0, 40.0), (100.0, 190.0), fields=POINTS, image_z=330.0)
    state.image_gap_locked = True
    for chosen in ((0,), (0, 1)):
        with pytest.raises(ValueError, match="locked"):
            optimise_gaps(state, DesignRequest(RELAY, chosen))


def test_a_gap_inside_an_assembly_is_refused():
    state = thin((50.0, 100.0), (100.0, 110.0), (150.0, 280.0), fields=[BEAM], image_z=400.0)
    assemblies.make_assembly(state, 0, 1)
    with pytest.raises(ValueError, match="inside an assembly are fixed"):
        optimise_gaps(state, DesignRequest(EXPAND, (0, 1)))


def test_a_gap_between_the_mirrors_of_a_scanner_is_refused():
    state = examples.galvo_pair_scan_tube_catalogue()
    with pytest.raises(ValueError, match="fixed|locked|its own"):
        optimise_gaps(state, DesignRequest(EXPAND, (0,)))


# ------------------------------------------------------------ folds, scanners, return pass


def test_a_fold_mirror_moves_with_the_gaps_as_any_element():
    """A fold between the lenses of an expander: the two gaps on its sides add up to f1 + f2, and
    nothing settles how they share it."""
    state = two_lens_bench()
    mirror = make_mirror(150.0)
    state.elements.insert(1, mirror)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0, 1), 3.0))
    assert sum(after_mm(result)) == pytest.approx(200.0, abs=0.01)
    assert set(result.unsettled_gaps) == {0, 1}


def test_a_scan_relay_with_a_scanner_keeps_its_scan():
    state = examples.galvo_pair_scan_tube_catalogue()
    lens = next(i for i, element in enumerate(state.elements) if element.name == "AC508-100-A")
    state.elements[lens].locked_to_next = False
    fields_before = copy.deepcopy(state.fields)
    model = OpticalModel(empty=True)
    model.state = state
    request = DesignRequest(COLLIMATE_SOURCE, (lens,))
    result = model.optimise_gaps(request)
    model.apply_optimised_gaps(request, result.changes, result.design)
    assert result.after.order <= result.before.order
    assert model.state.fields == fields_before
    # Where the scanner is imaged is not looked at, and the user is told so.
    assert result.improved == any("scanned beams cross" in note for note in result.notes())


def test_a_gap_of_a_return_pass_moves_both_passes():
    model = double_pass_bench(behind=False).model
    places = return_pass.layout(model.state)
    gap = next(
        index
        for index in range(places.first, places.mirror)
        if not model.state.elements[index].locked_to_next
    )
    on_the_way_back = next(
        index for index in range(places.mirror, places.last) if places.first_pass_gap(index) == gap
    )
    request = DesignRequest(COLLIMATE_SOURCE, (on_the_way_back,))
    result = model.optimise_gaps(request)
    assert [change.element_index for change in result.changes] == [gap]
    model.apply_optimised_gaps(result.request, result.changes, result.design)
    assert return_pass.difference(model.state) is None
    assert model.air_gaps()[gap].width_mm == pytest.approx(after_mm(result)[0])
    one = optimise_gap(double_pass_bench(behind=False).model.state, gap, COLLIMATE, False)
    # ``optimise_gap`` takes the wider of two valleys here (196 mm, 184 µrad), as its scan steps
    # over the deeper one (59 mm, 18 µrad).
    assert result.after.quality < one.merit_after


# ------------------------------------------------------------------ stopping and applying


@pytest.mark.parametrize("trials_before_stop", [0, 5, 160, 180])
def test_a_stop_returns_the_best_so_far_and_changes_nothing(trials_before_stop):
    state = thin((50.0, 40.0), (100.0, 120.0), fields=POINTS, image_z=300.0)
    before = copy.deepcopy(state)
    asked = []

    def stop() -> bool:
        asked.append(None)
        return len(asked) > trials_before_stop

    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1), 2.0), stop=stop)
    assert state == before
    assert result.stopped
    assert len(asked) == trials_before_stop + 1  # no trial after it
    assert result.after.order <= result.before.order
    if trials_before_stop == 0:
        assert not result.improved
    if trials_before_stop >= 160:
        assert result.improved
    assert any("stopped" in note for note in result.notes())


def test_progress_rises_to_1():
    seen = []
    optimise_gaps(
        two_lens_bench(),
        DesignRequest(EXPAND, (0,), 3.0),
        progress=lambda fraction, text: seen.append(fraction),
    )
    assert seen == sorted(seen) and seen[0] == 0.0 and seen[-1] == 1.0


def test_applying_is_one_undo_step():
    model = OpticalModel(empty=True)
    model.state = thin((50.0, 40.0), (100.0, 120.0), fields=POINTS, image_z=300.0)
    model.clear_undo_history()
    before = copy.deepcopy(model.state)
    request = DesignRequest(RELAY, (0, 1), 2.0)
    result = model.optimise_gaps(request)
    model.apply_optimised_gaps(request, result.changes, result.design)
    model.record_undo_step()
    assert model.state != before
    assert model.undo()
    assert model.state == before
    assert not model.undo()


def test_a_result_is_not_applied_to_a_design_that_has_changed():
    state = thin((50.0, 40.0), (100.0, 120.0), fields=POINTS, image_z=300.0)
    request = DesignRequest(RELAY, (0, 1), 2.0)
    result = optimise_gaps(state, request)
    gaps.set_gap(state, 1, 170.0)
    changed = copy.deepcopy(state)
    with pytest.raises(ValueError, match="has changed since"):
        apply_optimised_gaps(state, request, result.changes, result.design)
    assert state == changed


def test_a_result_that_can_no_longer_be_set_changes_nothing():
    """The second of its two gaps has been locked since."""
    state = thin((50.0, 40.0), (100.0, 120.0), fields=POINTS, image_z=300.0)
    request = DesignRequest(RELAY, (0, 1), 2.0)
    result = optimise_gaps(state, request)
    state.image_gap_locked = True
    changed = copy.deepcopy(state)
    with pytest.raises(ValueError, match="locked"):
        apply_optimised_gaps(state, request, result.changes, result.design)
    assert state == changed


# ----------------------------------------------------------- finding the best (the review)


def three_lens_relay(catalogue) -> OpticalState:
    """Points imaged by three doublets, f 50, 100 and 200 mm."""
    fields = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.05, wavelength_nm=wavelength_nm)
        for height_mm in (0.0, 2.0, 4.0)
        for wavelength_nm in (486.0, 555.0, 656.0)
    ]
    lenses = (
        ("AC254-050-A", 50.0, True),
        ("AC254-100-A", 160.0, False),
        ("AC254-200-A", 230.0, False),
    )
    return doublets(catalogue, *lenses, fields=fields, image_z=390.0)


def test_a_three_lens_relay_that_can_magnify_twice_does(catalogue):
    """It was reported to reach 1.56x at most: the searches stopped beside the rims. The design found
    was checked with a ray trace of its own: 2.02x, all light through, a 37.5 um spot."""
    state = three_lens_relay(catalogue)
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1, 2), 2.0))
    assert result.after.missed == ()
    assert result.after.targets[0].reached == pytest.approx(2.0, abs=0.02)
    assert result.after.quality < 38.0
    assert result.after.rays_through == result.after.rays_launched


def test_a_three_lens_expander_is_searched_from_enough_places(catalogue):
    """It has three real minima (768, 430 and 368 urad); the search used to give the second."""
    fields = [
        BeamField(diameter_mm=6.0, wavelength_nm=wavelength_nm)
        for wavelength_nm in (486.0, 555.0, 656.0)
    ]
    lenses = (
        ("AC254-050-A", 100.0, False),
        ("AC254-100-A", 180.0, False),
        ("AC508-150-A", 320.0, False),
    )
    state = doublets(catalogue, *lenses, fields=fields, image_z=500.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0, 1), 3.0))
    assert result.after.missed == ()
    assert result.after.quality < 375.0
    assert not result.starts_agree
    assert any("searches from different gaps" in note for note in result.notes())


def test_of_the_designs_nearest_to_the_targets_the_best_light_is_taken():
    """2 and 2.5 tolerances off are as near; 3.2 is not, though its light is better. A design that
    meets the targets has no equals among those that do not."""
    orders = [(0.0, 2.0, 9.0), (0.0, 2.5, 5.0), (0.0, 3.2, 1.0)]
    assert best_of(orders) == 1
    assert best_of([*orders, (0.0, 0.0, 50.0)]) == 3
    assert best_of([*orders, (7.0, 0.0, 7.0)]) == 1  # this one does not do the task
    # Far off, a tenth of the miss counts as near.
    assert best_of([(0.0, 25.0, 900.0), (0.0, 27.4, 1.0), (0.0, 27.6, 0.0)]) == 1


def test_the_result_says_how_near_it_comes(catalogue):
    state = thin((50.0, 40.0), (150.0, 200.0), fields=[BEAM], image_z=400.0)
    result = optimise_gaps(state, DesignRequest(EXPAND, (0,), 4.0, longest_mm=150.0))
    text = "; ".join(result.notes())
    assert "% off)" in text and "mm too long)" in text and "nearest to the targets" in text


def test_a_search_goes_along_a_rim_and_does_not_stop_beside_it(catalogue):
    """From the design the old search stopped at (gaps 148.23, 17.15 and 37.37 mm, 7.4 um), light as
    good as 5.8 um is a way along the rim that the first lens's gap is held at."""
    state = three_lens_relay(catalogue)
    trials = GapTrials(state, DesignRequest(RELAY, (0, 1, 2)), frozenset())
    trials.require_light(trials.evaluate(np.array([100.0, 63.5, 153.5])))
    start = np.array([148.2, 17.15, 37.37])
    ends = []

    def look(gaps_mm):
        trial = trials.evaluate(gaps_mm)
        if trial is None:
            return None
        if trial.allowed:
            ends.append(trial.quality)
        return trial.place(Aims())

    descend(look, start, np.array([0.5, 0.5, 1.0]), np.array([400.0, 400.0, 400.0]))
    assert min(ends) < 5.9 < ends[0]


def test_with_no_light_at_the_start_the_brightest_trial_says_what_is_possible(catalogue):
    """With several gaps each field's light was compared with the most that any trial let through of
    that field, which no one design need reach: nothing was then allowed."""
    state = doublets(
        catalogue,
        ("AC254-050-A", 45.0, True),
        ("AC254-100-A", 900.0, False),
        fields=POINTS,
        image_z=1000.0,
    )
    result = optimise_gaps(state, DesignRequest(RELAY, (0, 1), 2.0))
    assert result.improved and result.after.missed == ()


def test_which_field_is_selected_does_not_matter(catalogue):
    """The magnification was that at the selected field's wavelength."""
    fields = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.05, wavelength_nm=wavelength_nm)
        for height_mm, wavelength_nm in ((0.0, 486.0), (2.0, 656.0))
    ]
    lenses = ("LA1509-A", 110.0, True), ("LA1509-A", 330.0, False)
    state = doublets(catalogue, *lenses, fields=fields, image_z=430.0)
    request = DesignRequest(RELAY, (0, 1), 1.0)
    first = check_design(state, request)
    state.selected_field_index = 1
    assert check_design(state, request) == first


def test_a_stop_in_the_middle_gives_the_best_so_far(catalogue):
    state = three_lens_relay(catalogue)
    request = DesignRequest(RELAY, (0, 1, 2), 2.0)
    before = copy.deepcopy(state)
    asked = 0

    def stop() -> bool:
        nonlocal asked
        asked += 1
        return asked > 250

    result = optimise_gaps(state, request, stop=stop)
    assert result.stopped and result.trials == 250 and state == before
    assert any("stopped before it was done" in note for note in result.notes())
    assert best_of([result.before.order, result.after.order]) == 1 and result.improved


def test_the_bench_may_change_while_the_search_runs():
    """A script's bench may: the result is for the one that was asked about."""
    state = thin((50.0, 40.0), (150.0, 200.0), fields=[BEAM], image_z=400.0)
    request = DesignRequest(EXPAND, (0,), 3.0)
    alone = optimise_gaps(state, request)

    def change(_fraction: float, _text: str) -> None:
        state.elements[1] = make_paraxial_lens(75.0, state.elements[1].z, 50.0)

    changed = optimise_gaps(state, request, progress=change)
    assert changed.changes == alone.changes and changed.design == alone.design


def test_a_rim_that_is_not_round_brings_a_search_back_too(catalogue):
    """An elliptical fold, too far from the first lens for the light of the outer point. How far
    this reaches over the rim was infinite at first, and a search from there ended at once."""
    lenses = ("AC254-100-A", 95.0, True), ("AC254-100-A", 260.0, False)
    state = doublets(catalogue, *lenses, fields=POINTS, image_z=380.0)
    state.elements.insert(1, make_mirror(130.0, shape="ellipse", diameter_mm=14.0))
    trials = GapTrials(state, DesignRequest(RELAY, (0, 1, 2)), frozenset())
    trials.require_light(trials.evaluate(np.array([30.0, 126.0, 100.0])))
    start = np.array([230.0, 30.0, 99.0])
    assert not trials.evaluate(start).allowed
    ends = []

    def look(gaps_mm):
        trial = trials.evaluate(gaps_mm)
        if trial is not None and trial.allowed:
            ends.append(trial.quality)
        return None if trial is None else trial.place(Aims())

    descend(look, start, np.array([0.5, 0.5, 1.0]), np.array([400.0, 400.0, 400.0]))
    assert ends and min(ends) < 5.0


# ------------------------------- the quick trial and the full check agree on what a focus is


def quick_and_full(state: OpticalState, request: DesignRequest, gaps_mm) -> tuple[bool, bool]:
    """Whether the design with these gaps does the task: by a quick trial, and by the full check."""
    trial = GapTrials(state, request, frozenset()).evaluate(np.array(gaps_mm))
    applied = copy.deepcopy(state)
    set_gaps(applied, request, np.array(gaps_mm))
    return trial.order[0] == 0.0, check_design(applied, request).task.met


def test_a_design_out_of_focus_by_the_full_check_is_not_found_by_the_search(catalogue):
    """With its first gap locked this relay ended at a design at the very edge of what the quick
    trial took for a focus (39.54, 99.43 and 7.65 mm), which the full check, measuring how wide the
    light is by other rays, called out of focus: the result was a target missed."""
    state = three_lens_relay(catalogue)
    state.source_gap_locked = False
    state.elements[0].locked_to_next = True
    state.elements[1].z += 5.0
    request = DesignRequest(RELAY, (-1, 1, 2), 2.0)
    result = optimise_gaps(state, request)
    assert result.after.missed == ()
    assert result.after.quality < 29.5
    quick, full = quick_and_full(state, request, [39.54, 99.43, 7.65])
    assert quick == full


@pytest.mark.parametrize(
    "gaps_mm",
    [
        (40.1, 110.26, 455.55, 411.41),  # in focus
        (50.0, 100.0, 60.0, 155.0),  # not
        (350.7, 189.0, 110.0, 108.3),  # a beam so heavily cut that other rays are traced for it
        (339.0, 50.2, 293.6, 75.9),  # the same, with no more than a ray or two of the first left
    ],
)
@pytest.mark.parametrize("image_radius_mm", [None, -60.0])
def test_the_quick_trial_and_the_full_check_agree_on_a_focus(catalogue, gaps_mm, image_radius_mm):
    state = three_lens_relay(catalogue)
    state.source_gap_locked = False
    set_image_radius(state, image_radius_mm)
    quick, full = quick_and_full(state, DesignRequest(RELAY, (-1, 0, 1, 2), 2.0), gaps_mm)
    assert quick == full


@pytest.mark.parametrize(
    ("part", "flipped", "gaps_mm"),
    [
        ("ACN127-030-B", True, (80.18, 106.81, 10.40)),
        ("LF1015", True, (69.67, 135.42, 7.27)),
        ("LD7503-E3", False, (75.10, 120.77, 7.68)),
    ],
)
def test_the_two_agree_where_another_lens_took_the_place_of_the_second(
    catalogue, part, flipped, gaps_mm
):
    """Where the search ended with these lenses in a 4f relay: in focus by the quick trial alone."""
    points = [
        ObjectPoint(height_y_mm=height_mm, numerical_aperture=0.05, wavelength_nm=wavelength_nm)
        for height_mm in (0.0, 2.0, 4.0)
        for wavelength_nm in (486.0, 555.0, 656.0)
    ]
    lenses = (("AC254-050-A", 50.0, True), (part, 200.0, flipped))
    state = doublets(catalogue, *lenses, fields=points, image_z=290.0)
    state.source_gap_locked = False
    quick, full = quick_and_full(state, DesignRequest(RELAY, (-1, 0, 1), 2.0), gaps_mm)
    assert quick == full


def test_a_line_focus_is_a_focus():
    """Autofocus puts the image plane on the line focus of a cylindrical lens, where the light is as
    wide as ever along the line; the optimiser used to say that it comes to no focus there."""
    model = OpticalModel(empty=True)
    model.state = OpticalState(elements=[plano_convex(True, z=50.0)], fields=[BEAM], image_z=60.0)
    request = DesignRequest(FOCUS_TO_SPOT, ())
    assert not check_design(model.state, request).task.met
    model.autofocus()
    assert check_design(model.state, request).task.met


# ------------------------------------------ what passes the full check wins over what fails it


def checked(gap_mm: float, met: bool, quality: float, rays: int = 127, magnification_miss=0.0):
    """A design with one gap, as if it had been checked in full."""
    task = TargetResult("focused", 2.0, 1.0 if met else np.inf, 0.0, "x", 0.0 if met else np.inf)
    target = TargetResult("magnification", 2.0, 2.0, 0.02, "x", magnification_miss)
    check = DesignCheck(quality, "µm", task, (target,), (rays,), (127,), frozenset())
    return np.array([gap_mm]), check


def test_a_design_that_fails_its_full_check_never_wins_over_one_that_passes():
    before, passes = checked(10.0, False, 900.0, rays=80), checked(20.0, True, 50.0, rays=80)
    fails = checked(30.0, False, 1e-9, rays=80)
    assert gap_search._best_checked([before, fails, passes]) == passes
    # Nor by letting more light through, which counts before the quality for one gap.
    lighter = checked(40.0, False, 1.0, rays=127)
    assert gap_search._best_checked([before, lighter, passes]) == passes
    further_off = checked(50.0, True, 1.0, rays=127, magnification_miss=9.0)
    assert gap_search._best_checked([before, further_off, passes]) == passes
    lighter_too = checked(60.0, True, 60.0, rays=127)
    assert gap_search._best_checked([before, passes, lighter_too]) == lighter_too
    # The bench as it is stays, if it passes and what was found does not.
    assert gap_search._best_checked([passes, fails, lighter]) == passes


def test_more_designs_are_checked_where_the_best_ends_fail_the_full_check(catalogue, monkeypatch):
    """Whatever the quick trials say: here the full check will have none of the designs that the
    searches end at."""
    lenses = (("AC254-050-A", 50.0, True), ("AC254-100-A", 200.0, False))
    state = doublets(catalogue, *lenses, fields=POINTS, image_z=290.0)
    request = DesignRequest(RELAY, (0, 1), 2.0)
    ends_mm = after_mm(optimise_gaps(state, request))
    real, refused = check_design, []

    def check(design: OpticalState, asked: DesignRequest) -> DesignCheck:
        found = real(design, asked)
        if gaps.air_gaps(design)[0].width_mm == pytest.approx(ends_mm[0], abs=0.05):
            refused.append(design)
            return replace(found, task=replace(found.task, reached=np.inf, miss=np.inf))
        return found

    monkeypatch.setattr(gap_search, "check_design", check)
    result = optimise_gaps(state, request)
    assert refused and result.improved
    assert result.after.task.met


@pytest.mark.parametrize(
    "bench", [examples.galvo_pair_scan_tube_catalogue, examples.relay_4f_galvos_catalogue]
)
def test_a_scanned_beam_is_widened_as_the_check_says(bench):
    """The search and the final check measure one magnification: that of the beam the scanners
    turn least, by its 1/e^2 width. The check took a corner of the scan, 3.23 for 3.00 with the
    galvo pair, and the search all the rays, which the galvo cuts, 2.73."""
    state = bench()
    centre = len(state.fields) // 2
    assert state.fields[centre].scan_angles_deg == (0.0, 0.0)
    ratio = compute_collimation(replace(state, selected_field_index=centre)).diameter_ratio

    gap_index = len(state.elements) - 3  # between the scan and the tube lens
    request = DesignRequest(EXPAND, (gap_index,), magnification=3.0)
    assert check_design(state, request).magnification == pytest.approx(ratio)
    gap_mm = state.elements[gap_index + 1].z - state.elements[gap_index].back_z
    trial = GapTrials(state, request, frozenset()).evaluate(np.array([gap_mm]))
    percent = request.magnification_tolerance_percent
    assert 3.0 * (1.0 + trial.magnification_miss * percent / 100.0) == pytest.approx(ratio)
