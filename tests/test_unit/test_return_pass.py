"""The return pass (#588): what may be sent back, and what each edit does to the two passes."""

from __future__ import annotations

import copy
import inspect

import pytest

from raycrafter.core import focal_links, gap_optimisation, media, return_pass, return_pass_edits
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import PlacedLens
from tests.return_pass_benches import (
    check_exact,
    double_pass_bench,
    positions,
    relay_with_mirror,
    snapshot,
    tools_for_empty_bench,
)

# ``double_pass_bench``: 0 iris, 1 and 2 lenses, 3 the mirror, 4 and 5 the lenses again, 6 a lens.
IRIS, FIRST, SECOND, MIRROR, SECOND_AGAIN, FIRST_AGAIN, BEHIND = range(7)


def names(tools) -> list[str]:
    """What stands on the bench, in order."""
    return [element.name for element in tools.model.state.elements]


def refused(tools, message: str, tool_name: str, *args, **kwargs) -> None:
    """The edit is refused with these words, and changed nothing."""
    before = snapshot(copy.deepcopy(tools.model.state))
    with pytest.raises(ValueError, match=message):
        getattr(tools, tool_name)(*args, **kwargs)
    assert snapshot(tools.model.state) == before


# ----------------------------------------------------------------------- sending it back


def test_the_gaps_that_repeat_the_way_there_are_those_with_a_return_element_behind():
    places = return_pass.layout(double_pass_bench().model.state)
    assert places is not None
    repeats = [index for index in range(-1, BEHIND + 1) if places.repeats_a_gap(index)]
    assert repeats == [MIRROR, SECOND_AGAIN]  # not behind the last return element
    assert [places.first_pass_gap(index) for index in repeats] == [SECOND, FIRST]


def test_the_light_goes_back_to_the_first_lens_behind_the_last_fold():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-050-A")
    tools.add_mirror(turn_deg=90.0)
    tools.add_aperture(diameter_mm=20.0)
    tools.add_lens("AC254-100-A")
    tools.add_aperture(diameter_mm=15.0)
    tools.add_mirror(incidence_deg=0.0)
    design = tools.send_light_back(5)
    assert design["return_passes"] == [
        {"mirror_index": 5, "first_pass_indices": [3, 4], "return_indices": [6, 7]}
    ]
    elements = design["elements"]
    assert [each["return_of"] for each in elements[:6]] == [None] * 6
    assert [each["return_of"] for each in elements[6:]] == [elements[4]["id"], elements[3]["id"]]
    check_exact(tools.model.state)


def test_what_stood_behind_the_mirror_keeps_its_distance():
    tools = tools_for_empty_bench()
    mirror = relay_with_mirror(tools)
    tools.set_evaluation_plane(tools.model.state.elements[-1].back_z + 5.0)
    before = copy.deepcopy(tools.model.state)
    tools.send_light_back(mirror)
    state = tools.model.state
    shift_mm = state.elements[FIRST_AGAIN].back_z - before.elements[mirror].z
    assert state.elements[BEHIND].z == pytest.approx(before.elements[4].z + shift_mm)
    assert state.image_z == pytest.approx(before.image_z + shift_mm)
    assert state.evaluation_z == pytest.approx(before.evaluation_z + shift_mm)
    assert state.elements[BEHIND].element_id == before.elements[4].element_id


def _a_scanner(tools):
    tools.add_mirror()
    tools.set_mirror_scan(0)


def _a_second_lens_in_an_instrument(tools):
    tools.add_instrument("relay_4f")


@pytest.mark.parametrize(
    ("add", "message"),
    [
        (_a_scanner, "scans"),
        (lambda tools: tools.add_mirror(radius_mm=200.0), "is curved"),
        (lambda tools: tools.add_mirror(incidence_deg=0.0), "itself send the light back"),
        (
            lambda tools: tools.add_objective(focal_length_mm=9.0, numerical_aperture=0.4),
            "works one way only",
        ),
        (
            lambda tools: tools.add_aberrated_lens(focal_length_mm=100.0, w040_waves=0.5),
            "has aberrations",
        ),
        (_a_second_lens_in_an_instrument, "part of an instrument"),
    ],
)
def test_what_cannot_be_met_twice_is_refused(add, message):
    tools = tools_for_empty_bench()
    add(tools)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    last = len(tools.model.state.elements) - 1
    refused(tools, message, "send_light_back", last, 0)
    tools.send_light_back(last, last - 1)  # but it may stand in front of what is
    check_exact(tools.model.state)


def test_only_a_flat_mirror_at_incidence_0_sends_the_light_back():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=30.0)
    refused(tools, "only a mirror at incidence 0", "send_light_back", 1)
    refused(tools, "is not a mirror", "send_light_back", 0)
    tools.set_mirror(1, radius_mm=300.0)
    refused(tools, "is curved", "send_light_back", 1)


def test_there_must_be_something_to_go_back_through():
    tools = tools_for_empty_bench()
    tools.add_mirror(incidence_deg=0.0)
    tools.add_lens("AC254-100-A")
    refused(tools, "nothing in front", "send_light_back", 0)
    refused(tools, "nothing in front", "send_light_back", 0, 1)


def test_a_second_return_pass_is_refused():
    tools = double_pass_bench(behind=False)
    tools.add_mirror(incidence_deg=0.0)
    refused(tools, "already has a return pass", "send_light_back", 6)


def test_releasing_it_leaves_ordinary_elements():
    tools = double_pass_bench()
    before = positions(tools.model.state)
    refused(tools, "does not send the light back", "release_return_pass", FIRST)
    design = tools.release_return_pass(MIRROR)
    assert design["return_passes"] == [] and design["elements"][FIRST_AGAIN]["return_of"] is None
    assert positions(tools.model.state) == before
    # They share nothing with the first pass, and no longer follow it
    first, again = (tools.model.state.elements[index] for index in (FIRST, FIRST_AGAIN))
    assert isinstance(first, PlacedLens) and first.surfaces is not again.surfaces
    tools.flip_lens(FIRST)
    assert again.flipped
    refused(tools, "no return pass", "release_return_pass")


# ------------------------------------------------------- an edit asked of a return element


def test_a_return_element_dragged_right_moves_the_part_left():
    tools = double_pass_bench()
    before = positions(tools.model.state)
    result = tools.move_element(SECOND_AGAIN, before[SECOND_AGAIN] + 7.0)
    after = positions(tools.model.state)
    assert after[SECOND_AGAIN] == pytest.approx(before[SECOND_AGAIN] + 7.0)
    assert after[SECOND] == pytest.approx(before[SECOND] - 7.0)
    assert result["moved_element_index"] == SECOND_AGAIN
    unmoved = [IRIS, FIRST, MIRROR, FIRST_AGAIN, BEHIND]
    assert [after[i] for i in unmoved] == pytest.approx([before[i] for i in unmoved])
    check_exact(tools.model.state)


def test_two_return_elements_change_places_on_both_passes():
    tools = double_pass_bench()
    ids = [element.element_id for element in tools.model.state.elements]
    result = tools.move_element(SECOND_AGAIN, positions(tools.model.state)[FIRST_AGAIN] + 9.0)
    assert result["moved_element_index"] == FIRST_AGAIN
    now = [element.element_id for element in tools.model.state.elements]
    order = [IRIS, SECOND, FIRST, MIRROR, FIRST_AGAIN, SECOND_AGAIN, BEHIND]
    assert now == [ids[index] for index in order]
    check_exact(tools.model.state)


def test_a_gap_on_the_way_back_is_the_first_passs():
    tools = double_pass_bench()
    tools.set_gap(MIRROR, 31.0)  # behind the mirror: the one in front of it
    tools.set_gap(SECOND_AGAIN, 47.0)
    gaps_mm = [round(each.width_mm, 9) for each in tools.model.air_gaps()]
    assert gaps_mm[FIRST:FIRST_AGAIN] == [47.0, 31.0, 31.0, 47.0]
    tools.lock_gap(SECOND_AGAIN)
    assert [each.locked_to_next for each in tools.model.state.elements] == [
        False, True, False, False, True, False, False,
    ]  # fmt: skip
    check_exact(tools.model.state)


def test_the_gap_behind_the_return_pass_is_its_own():
    tools = double_pass_bench()
    before = positions(tools.model.state)
    tools.set_gap(FIRST_AGAIN, 12.0)
    assert positions(tools.model.state)[:BEHIND] == before[:BEHIND]
    assert tools.model.air_gaps()[FIRST_AGAIN].width_mm == pytest.approx(12.0)


def test_flipping_or_replacing_a_return_element_changes_the_part():
    tools = double_pass_bench()
    tools.flip_lens(FIRST_AGAIN)
    first, again = (tools.model.state.elements[index] for index in (FIRST, FIRST_AGAIN))
    assert first.flipped and not again.flipped
    ids = first.element_id, again.element_id
    tools.replace_lens(FIRST_AGAIN, "AC254-150-A")
    first, again = (tools.model.state.elements[index] for index in (FIRST, FIRST_AGAIN))
    assert first.name == again.name == "AC254-150-A"
    assert (first.element_id, again.element_id) == ids
    check_exact(tools.model.state)


def test_a_lens_that_replaces_an_ideal_one_on_the_way_back_faces_as_seen_there():
    tools = double_pass_bench()
    tools.replace_lens(FIRST, paraxial_focal_length_mm=100.0)
    tools.replace_lens(FIRST_AGAIN, "AC254-100-A")
    first, again = (tools.model.state.elements[index] for index in (FIRST, FIRST_AGAIN))
    assert first.flipped and not again.flipped
    check_exact(tools.model.state)


def test_names_and_tolerances_belong_to_the_part():
    tools = double_pass_bench()
    tools.set_label(FIRST_AGAIN, "Relay lens")
    assert [tools.model.state.elements[i].label for i in (FIRST, FIRST_AGAIN)] == ["Relay lens"] * 2
    tools.set_element_tolerances(FIRST_AGAIN, tilt_deg=0.2)
    tools.set_tolerances(compensator_gaps=[SECOND_AGAIN])
    state = tools.model.state
    first_id = state.elements[FIRST].element_id
    assert list(state.tolerances.element_tolerances) == [first_id]
    assert state.tolerances.compensator_gaps == [first_id]


def test_the_stop_is_on_the_first_pass():
    """On the way back the stop is an ordinary aperture of the same size."""
    tools = double_pass_bench()
    refused(tools, "choose it on the first pass", "set_stop", FIRST_AGAIN)
    tools.add_aperture(positions(tools.model.state)[SECOND] - 10.0, diameter_mm=9.0)
    iris = 2
    tools.set_stop(iris)
    state = tools.model.state
    again = state.elements[2 * 4 - iris]
    assert state.elements[iris].is_stop and not again.is_stop
    assert again.diameter_mm == 9.0
    tools.set_aperture(iris, diameter_mm=6.0)
    assert tools.model.state.elements[2 * 4 - iris].diameter_mm == 6.0
    check_exact(tools.model.state)


def test_an_open_stop_is_set_on_both_passes():
    tools = double_pass_bench()
    tools.add_aperture(positions(tools.model.state)[SECOND] - 10.0)
    assert [tools.model.state.elements[i].is_open for i in (2, 6)] == [True, True]
    tools.set_stop(2)
    first, again = (tools.model.state.elements[i] for i in (2, 6))
    assert first.diameter_mm is not None and again.diameter_mm == first.diameter_mm


def test_the_beams_may_be_looked_at_on_the_way_back():
    """The mark of the back aperture is of one meeting of the light with the lens."""
    tools = double_pass_bench()
    tools.set_back_aperture(FIRST_AGAIN)
    tools.set_gap(FIRST, 50.0)
    marked = [each.is_back_aperture for each in tools.model.state.elements]
    assert [index for index, each in enumerate(marked) if each] == [FIRST_AGAIN]


# ----------------------------------------------------------------- deleting and inserting


@pytest.mark.parametrize("index", [SECOND, SECOND_AGAIN])
def test_deleting_an_element_met_twice_removes_it_from_both_passes(index):
    tools = double_pass_bench()
    before = positions(tools.model.state)
    tools.delete_element(index)
    assert names(tools) == [
        "Aperture Ø20 mm", "AC254-100-A", "Flat mirror", "AC254-100-A", "AC254-050-A",
    ]  # fmt: skip
    kept = [IRIS, FIRST, MIRROR, FIRST_AGAIN, BEHIND]
    assert positions(tools.model.state) == pytest.approx([before[i] for i in kept])
    check_exact(tools.model.state)


def test_deleting_the_last_element_met_twice_ends_the_return_pass():
    tools = double_pass_bench()
    before = positions(tools.model.state)
    tools.delete_element(SECOND)
    tools.delete_element(FIRST)
    assert tools.model.state.return_passes == []
    assert names(tools) == ["Aperture Ø20 mm", "Flat mirror", "AC254-050-A"]
    kept = [IRIS, MIRROR, BEHIND]
    assert positions(tools.model.state) == pytest.approx([before[i] for i in kept])


def test_deleting_the_mirror_removes_the_way_back():
    """What was behind comes back to where it stood before the light was sent back."""
    tools = tools_for_empty_bench()
    mirror = relay_with_mirror(tools)
    before = positions(tools.model.state)
    image_z = tools.model.state.image_z
    tools.send_light_back(mirror)
    tools.delete_element(MIRROR)
    assert names(tools) == ["Aperture Ø20 mm", "AC254-100-A", "LA1509-A", "AC254-050-A"]
    assert positions(tools.model.state) == pytest.approx([before[i] for i in (0, 1, 2, 4)])
    assert tools.model.state.image_z == pytest.approx(image_z)
    assert tools.model.state.return_passes == []


def test_a_lens_put_between_two_met_twice_is_met_twice():
    tools = double_pass_bench()
    z = positions(tools.model.state)
    result = tools.insert_lens("LA1509-A", z[SECOND] - 15.0)
    assert result["new_element_index"] == SECOND
    assert tools.model.state.return_passes[0].element_count == 3
    check_exact(tools.model.state)


def test_a_lens_put_on_the_way_back_goes_to_the_same_place_on_the_first_pass():
    tools = double_pass_bench()
    mirror_z = positions(tools.model.state)[MIRROR]
    wanted_z = positions(tools.model.state)[FIRST_AGAIN] - 15.0
    result = tools.insert_lens("LA1509-A", wanted_z)
    new = tools.model.state.elements[result["new_element_index"]]
    assert result["new_element_index"] == SECOND
    # (its thickness is not known when the place is asked for)
    assert new.z == pytest.approx(2.0 * mirror_z - wanted_z)
    check_exact(tools.model.state)

    result = tools.add_aperture(wanted_z - 5.0, diameter_mm=12.0)
    aperture = tools.model.state.elements[result["new_element_index"]]
    assert aperture.z == pytest.approx(2.0 * mirror_z - wanted_z + 5.0)
    assert tools.model.state.return_passes[0].element_count == 4
    check_exact(tools.model.state)


def test_a_lens_put_in_front_of_the_first_met_twice_is_met_once():
    tools = double_pass_bench()
    behind = positions(tools.model.state)[MIRROR:]
    tools.insert_lens("LA1509-A", positions(tools.model.state)[FIRST] - 12.0)
    assert tools.model.state.return_passes[0].element_count == 2
    assert positions(tools.model.state)[MIRROR + 1 :] == pytest.approx(behind)


@pytest.mark.parametrize(
    ("tool_name", "arguments", "message"),
    [
        ("insert_mirror", {"incidence_deg": 0.0}, "itself send the light back"),
        ("insert_scanner", {"part_number": "GVS001"}, "scans"),
        ("add_instrument", {"kind": "relay_4f"}, "part of an instrument|no room"),
    ],
)
def test_what_cannot_be_met_twice_is_not_put_among_them(tool_name, arguments, message):
    tools = double_pass_bench()
    tools.set_gap(FIRST, 400.0)
    z = positions(tools.model.state)[FIRST] + 60.0
    place = "front_z_mm" if tool_name == "add_instrument" else "z_mm"
    refused(tools, message, tool_name, **arguments, **{place: z})


def test_there_is_no_room_in_front_of_the_mirror():
    """A lens never lands between the mirror and the way back."""
    tools = double_pass_bench()
    for gap in (IRIS, FIRST, SECOND):
        tools.set_gap(gap, 6.0)
        tools.lock_gap(gap)
    beside_mirror_z = positions(tools.model.state)[MIRROR] - 1.0
    refused(tools, "would go behind the mirror", "insert_lens", "LA1509-A", beside_mirror_z)


# ------------------------------------------------------------------- the mirror and folds


@pytest.mark.parametrize(
    "settings", [{"incidence_deg": 10.0}, {"radius_mm": 200.0}, {"incidence_deg": 45.0}]
)
def test_the_mirror_must_go_on_sending_the_light_back(settings):
    tools = double_pass_bench()
    refused(tools, "Delete the return mirror first", "set_mirror", MIRROR, **settings)
    tools.set_mirror(MIRROR, diameter_mm=30.0)  # its size is free
    tools.release_return_pass()
    tools.set_mirror(MIRROR, **settings)


def test_the_mirror_cannot_scan():
    tools = double_pass_bench()
    refused(tools, "scan", "set_mirror_scan", MIRROR)


def test_a_fold_among_them_turns_the_light_the_other_way_back():
    tools = double_pass_bench()
    z = positions(tools.model.state)[SECOND] - 15.0
    tools.insert_mirror(z, turn_deg=30.0, incidence_deg=40.0)
    fold, again = 2, 6
    assert tools.model.state.elements[again].turn_deg == 210.0
    tools.set_mirror(again, turn_deg=100.0)  # as seen on the way back
    assert tools.model.state.elements[fold].turn_deg == 280.0
    tools.set_mirror(again, incidence_deg=20.0)
    assert tools.model.state.elements[fold].turn_deg == 280.0
    refused(tools, "scans", "set_mirror_scan", again)
    check_exact(tools.model.state)


def test_a_tilted_plate_leans_the_other_way_back():
    tools = double_pass_bench()
    tools.add_window(positions(tools.model.state)[SECOND] - 15.0)
    plate, again = 2, 6
    tools.set_plate_tilt(again, 12.0, "y")
    assert [tools.model.state.elements[i].tilt_y_deg for i in (plate, again)] == [-12.0, 12.0]
    check_exact(tools.model.state)


def test_moving_the_mirror_moves_the_way_back_twice_as_far():
    tools = double_pass_bench()
    before, image_z = positions(tools.model.state), tools.model.state.image_z
    tools.move_element(MIRROR, before[MIRROR] + 5.0)
    after = positions(tools.model.state)
    assert after[MIRROR] == pytest.approx(before[MIRROR] + 5.0)
    assert after[MIRROR + 1 :] == pytest.approx([z + 10.0 for z in before[MIRROR + 1 :]])
    assert tools.model.state.image_z == pytest.approx(image_z + 10.0)


# --------------------------------------------------------------- what is not met twice


def test_what_is_behind_keeps_its_distance_from_where_the_passes_part():
    """The user's own file has it so (evaluation#5): a detector arm stands on a fixed part of
    the bench, the element in front of the first one met twice."""
    tools = double_pass_bench()
    before = positions(tools.model.state)
    tools.move_element(FIRST, before[FIRST] + 6.0)  # met twice: nothing behind moves
    assert positions(tools.model.state)[BEHIND] == pytest.approx(before[BEHIND])
    tools.set_gap(FIRST, 55.0)
    shift_mm = positions(tools.model.state)[MIRROR] - before[MIRROR]
    assert positions(tools.model.state)[BEHIND] == pytest.approx(before[BEHIND] + 2.0 * shift_mm)


def test_a_locked_gap_behind_holds_it_to_the_last_return_element():
    tools = double_pass_bench()
    tools.lock_gap(FIRST_AGAIN)
    gap_mm = tools.model.air_gaps()[FIRST_AGAIN].width_mm
    before = positions(tools.model.state)
    tools.move_element(FIRST, before[FIRST] + 6.0)
    assert positions(tools.model.state)[BEHIND] == pytest.approx(before[BEHIND] - 6.0)
    assert tools.model.air_gaps()[FIRST_AGAIN].width_mm == pytest.approx(gap_mm)
    refused(tools, "This gap is locked", "set_gap", FIRST_AGAIN, 10.0)
    refused(tools, "locked gap holds", "move_element_to", FIRST, before[SECOND] + 8.0)


def test_with_nothing_in_front_what_is_behind_keeps_to_the_last_return_element():
    tools = tools_for_empty_bench()
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(1)
    tools.set_gap(0, 80.0)
    state = tools.model.state
    gap_mm = state.image_z - state.elements[2].back_z
    tools.lock_source_gap(False)
    tools.move_element(0, state.elements[0].z + 10.0)
    state = tools.model.state
    assert state.image_z - state.elements[2].back_z == pytest.approx(gap_mm)


def test_a_drag_stops_at_the_ends_of_the_run_and_where_the_way_back_has_no_room():
    tools = double_pass_bench()
    ids = [element.element_id for element in tools.model.state.elements]

    def check_order():
        assert [element.element_id for element in tools.model.state.elements] == ids
        check_exact(tools.model.state)

    mirror_z = positions(tools.model.state)[MIRROR]
    tools.move_element(SECOND, mirror_z + 200.0)
    assert tools.model.air_gaps()[SECOND].width_mm == pytest.approx(0.0, abs=2e-3)
    check_order()
    tools.move_element(MIRROR, 10.0)
    assert positions(tools.model.state)[MIRROR] == pytest.approx(mirror_z, abs=2e-3)
    check_order()
    tools.move_element(IRIS, mirror_z)
    assert tools.model.air_gaps()[IRIS].width_mm == pytest.approx(0.0, abs=2e-3)
    check_order()
    tools.move_element(BEHIND, 20.0)
    assert tools.model.air_gaps()[FIRST_AGAIN].width_mm == pytest.approx(0.0, abs=0.2)
    check_order()
    # The first element met twice comes forward only as far as its return has room
    tools.move_element(IRIS, 20.0)
    tools.set_gap(FIRST_AGAIN, 4.0)
    behind_z = positions(tools.model.state)[BEHIND]
    tools.move_element(FIRST, 30.0)
    after = positions(tools.model.state)
    assert after[BEHIND] == pytest.approx(behind_z)
    assert tools.model.air_gaps()[FIRST_AGAIN].width_mm == pytest.approx(0.0, abs=0.2)
    check_order()


def test_an_exact_move_across_the_end_of_the_run_is_refused():
    tools = double_pass_bench()
    z = positions(tools.model.state)
    refused(tools, "is met once", "move_element_to", IRIS, z[SECOND] - 5.0)
    refused(tools, "is met once", "move_element_to", SECOND, z[IRIS] - 20.0)
    refused(tools, "behind the mirror", "move_element_to", MIRROR, z[SECOND] - 5.0)
    refused(tools, "on its way back|no room", "move_element_to", BEHIND, z[SECOND_AGAIN] - 9.0)


def test_more_elements_and_instruments_may_follow():
    tools = double_pass_bench()
    held = positions(tools.model.state)
    tools.add_lens("AC254-100-A")
    tools.add_instrument("relay_4f")
    assert positions(tools.model.state)[: BEHIND + 1] == held
    relay = len(names(tools)) - 1
    tools.set_gap(FIRST, 52.0)
    tools.set_instrument_inputs(relay, {"f1_mm": 60.0})
    refused(tools, "are set by its inputs", "set_gap", relay - 1, 10.0)
    tools.move_element(BEHIND, positions(tools.model.state)[BEHIND] + 3.0)
    tools.remove_instrument(relay)
    check_exact(tools.model.state)


def test_an_instrument_in_front_is_rebuilt_and_the_way_back_follows():
    tools = tools_for_empty_bench()
    tools.add_instrument("relay_4f")
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(3)
    tools.add_lens("AC254-050-A")
    before = positions(tools.model.state)
    tools.set_instrument_inputs(0, {"f2_mm": 150.0})
    after = positions(tools.model.state)
    grown_mm = after[2] - before[2]
    assert grown_mm == pytest.approx(50.0)
    assert after[2:] == pytest.approx([z + grown_mm for z in before[2:]])
    refused(tools, "are set by its inputs", "set_gap", 0, 10.0)
    check_exact(tools.model.state)


def test_a_scanner_in_front_scans_through_both_passes():
    tools = tools_for_empty_bench()
    tools.add_scanner("GVS001")
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    fields = len(tools.model.state.fields)
    tools.send_light_back(2)
    assert len(tools.model.state.fields) == fields > 1
    tools.set_mirror_scan(0, max_angle_deg=2.0, angle_count=5)
    assert len(tools.model.state.fields) == 5
    tools.delete_element(0)
    check_exact(tools.model.state)


# ----------------------------------------------------------------------- the other edits


def test_a_plossl_pair_and_an_assembly_among_them():
    tools = double_pass_bench()
    tools.make_plossl(FIRST_AGAIN)
    state = tools.model.state
    assert state.return_passes[0].element_count == 3
    assert [each.assembly_id is not None for each in state.elements] == [
        False, True, True, False, False, False, False, False, False,
    ]  # fmt: skip
    assert state.elements[6].locked_to_next  # its two lenses, met again, move as one too
    check_exact(state)
    tools.split_assembly(6)
    assert tools.model.state.elements[1].assembly_id is None
    tools.make_assembly(5, 7, "Relay")
    assert [each.assembly_id is not None for each in tools.model.state.elements][1:4] == [True] * 3
    tools.rename_assembly(6, "Front relay")
    tools.flip_assembly(6)
    check_exact(tools.model.state)
    refused(tools, "from one pass of the light", "make_assembly", 3, 6)
    refused(tools, "from one pass of the light", "make_assembly", 7, 8)


def test_a_medium_fills_both_passes():
    tools = double_pass_bench()
    tools.set_gap_medium(SECOND_AGAIN, "WATER")
    state = tools.model.state
    filled = [
        index
        for index in range(-1, 7)
        if media.medium_index(state.medium_behind(index), 588.0) > 1.2
    ]
    assert filled == [FIRST, SECOND_AGAIN]
    # Behind the return pass the light is in what is in front of the first element met twice
    tools.set_gap_medium(FIRST_AGAIN, "WATER")
    state = tools.model.state
    assert state.medium_behind(IRIS) == state.medium_behind(FIRST_AGAIN) != "air"
    check_exact(state)


def test_a_phantom_at_the_source_fills_the_way_out():
    """Tissue under a coverslip: with nothing in front of the first element met twice, the light
    comes back out into the tissue."""
    tools = tools_for_empty_bench()
    tools.add_window(diameter_mm=20.0, thickness_mm=0.17)
    tools.add_lens("AC254-100-A")
    tools.add_mirror(incidence_deg=0.0)
    tools.send_light_back(2, 0)
    tools.set_finite_object(True)
    tools.set_source_z(positions(tools.model.state)[0])  # right on the coverslip
    tools.set_tissue_phantom("ZINTER_2011_LS100")
    state = tools.model.state
    assert state.medium_behind(4) == state.source_medium != "air"
    check_exact(state)
    tools.clear_tissue_phantom()
    assert tools.model.state.medium_behind(4) == "air"
    check_exact(tools.model.state)


def test_the_gap_before_the_mirror_is_found_for_both_passes():
    """Light collimated at the lens and sent back focuses in front of it: where the focus is on
    the image plane is worked out with the way back following each trial."""
    tools = double_pass_bench(behind=False)
    result = tools.model.optimise_gap(MIRROR, gap_optimisation.FOCUS)
    assert result.element_index == SECOND  # it is one gap
    image_z = tools.model.state.image_z
    best = tools.optimise_gap(MIRROR, "focus")["optimisation"]
    state = tools.model.state
    assert state.image_z == image_z
    assert tools.model.air_gaps()[SECOND].width_mm == pytest.approx(best["gap_after_mm"], abs=1e-4)
    check_exact(state)
    spot_um = 1e3 * tools.model.trace_fast().spot.rms_radius
    assert spot_um == pytest.approx(best["merit_after"], rel=0.02)
    for step_mm in (-0.5, 0.5):
        nearby = copy.deepcopy(state)
        return_pass_edits.set_gap(nearby, SECOND, best["gap_after_mm"] + step_mm)
        nearby.image_z = image_z
        model = OpticalModel(empty=True)
        model.state = nearby
        assert 1e3 * model.trace_fast().spot.rms_radius > spot_um or best["at_bound"]


@pytest.mark.parametrize("gap", [IRIS, FIRST, SECOND, SECOND_AGAIN, FIRST_AGAIN])
@pytest.mark.parametrize("goal", ["collimate", "focus"])
def test_every_gap_can_be_optimised(gap, goal):
    tools = double_pass_bench()
    before = positions(tools.model.state)
    result = tools.optimise_gap(gap, goal, lock=True, flip_if_better=True)["optimisation"]
    assert result["merit_after"] <= result["merit_before"] or result["merit_before"] is None
    state = tools.model.state
    check_exact(state)
    assert state.elements[result["element_index"]].locked_to_next
    assert positions(state)[IRIS] == before[IRIS]


def test_measuring_part_of_the_way_back():
    tools = double_pass_bench()
    result = tools.optimise_gap(FIRST, "collimate", measure_after_element=SECOND_AGAIN)
    assert result["optimisation"]["measured_after_element_index"] == SECOND_AGAIN
    check_exact(tools.model.state)


def test_an_aperture_goes_back_onto_a_focal_point():
    tools = double_pass_bench()
    tools.set_gap(FIRST, 150.0)
    focus = next(
        link
        for link in focal_links.focal_links(tools.model.state)
        if link.plane == focal_links.APERTURE
    )
    tools.move_element(IRIS, focus.focus_z_mm - 3.0)
    tools.model.put_back_on_focus([focus.key])
    link = next(
        each for each in focal_links.focal_links(tools.model.state) if each.key == focus.key
    )
    assert link.is_on
    tools.lock_source_gap(False)
    tools.put_source_on_focus()
    check_exact(tools.model.state)


def test_the_planes_move_as_ever():
    tools = double_pass_bench()
    held = positions(tools.model.state)
    tools.autofocus()
    tools.set_image_z(tools.model.state.image_z + 5.0)
    tools.set_evaluation_plane(held[SECOND_AGAIN] - 2.0)  # on the way back
    tools.set_detector(diameter_mm=5.0)
    tools.lock_source_gap(False)
    tools.set_source_z(10.0)
    assert positions(tools.model.state) == held
    tools.model.trace_at_evaluation_plane()  # cut off part of the way back
    evaluation_z = tools.model.state.evaluation_z
    tools.move_element(MIRROR, held[MIRROR] + 4.0)
    assert tools.model.state.evaluation_z == pytest.approx(evaluation_z + 8.0)
    check_exact(tools.model.state)


# --------------------------------------------------------------------- nothing left out


def test_every_guarded_method_knows_what_to_do_with_a_return_pass():
    """A method of ``OpticalModel`` that can change elements must say how it is run with a return
    pass on the bench (``return_pass_edits._HANDLERS``)."""
    marked = {
        name
        for name, member in inspect.getmembers(OpticalModel, inspect.isfunction)
        if getattr(member, "follows_return_pass", False)
    }
    assert marked == set(return_pass_edits._HANDLERS)


def test_an_index_from_the_end_is_refused():
    """-1 would be an element of the way back, or behind it."""
    model = double_pass_bench().model
    before = snapshot(copy.deepcopy(model.state))
    for name in ("flip_lens", "split_assembly", "set_stop"):
        with pytest.raises(IndexError):
            getattr(model, name)(-1)
    assert snapshot(model.state) == before


def test_the_layout_maps_elements_and_gaps():
    places = return_pass.layout(double_pass_bench().model.state)
    assert places is not None
    assert (places.first, places.mirror, places.last) == (FIRST, MIRROR, FIRST_AGAIN)
    assert [places.first_pass_index(i) for i in range(7)] == [0, 1, 2, 3, 2, 1, 6]
    assert [places.first_pass_gap(i) for i in range(7)] == [0, 1, 2, 2, 1, 5, 6]


@pytest.mark.parametrize("behind", ["black box", "telescope"])
def test_a_medium_at_the_mirror_does_not_reach_what_is_behind_the_way_back(behind):
    """The lenses on the way back keep it apart, though they are out of the way during the edit."""
    tools = tools_for_empty_bench()
    tools.set_field(0, wavelength_nm=850.0)
    for _ in range(2):
        tools.add_window()
    tools.add_mirror(incidence_deg=0.0)
    for index in range(2):
        tools.set_gap(index, 40.0)
    tools.send_light_back(2, 0)
    if behind == "black box":
        tools.add_lens("Thorlabs LSM54-850")
    else:
        tools.add_instrument("newtonian")
    tools.set_gap(4, 60.0)
    tools.set_gap_medium(1, "WATER")
    check_exact(tools.model.state)
    media = [each.medium_after for each in tools.model.state.elements]
    assert media[1:3] == ["WATER"] * 2 and set(media[3:]) == {"air"}
    # Nor does it keep the first pass from being edited afterwards
    for name, arguments in (
        ("add_window", {"front_z_mm": 120.0}),
        ("replace_lens", {"element": 0, "part_number": "LA1509-A"}),
        ("delete_element", {"element": 0}),
    ):
        getattr(tools, name)(**arguments)
        check_exact(tools.model.state)


def test_tilting_the_return_mirror_is_refused_without_calling_it_tilted():
    tools = double_pass_bench()
    name = tools.model.state.elements[3].name
    with pytest.raises(ValueError) as refusal:
        tools.set_mirror(3, incidence_deg=30.0)
    assert str(refusal.value) == (
        f"{name} sends the light back through the lenses, so it must stay flat and still, "
        "at incidence 0; it can be tilted by up to 5 degrees. "
        "Delete the return mirror first (the way back goes with it)"
    )
