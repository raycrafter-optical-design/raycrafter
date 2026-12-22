"""The agent and ``Bench`` tools for catalogue scanners (#451): list, add, insert."""

import pytest

from raycrafter import Bench
from raycrafter.control.tool_names import EDITING_TOOL_NAMES, READ_ONLY_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core import scanner_parts
from raycrafter.core.model import OpticalModel
from raycrafter.lenscatalog import scanners as scanner_catalogue


def test_tools_are_offered_to_agents() -> None:
    assert "list_scanners" in READ_ONLY_TOOL_NAMES
    for name in ("add_scanner", "insert_scanner"):
        assert name in EDITING_TOOL_NAMES
        assert callable(getattr(DesignTools, name))


def test_list_scanners_gives_every_part_with_its_numbers() -> None:
    bench = Bench(empty=True)
    listed = {scanner["part_number"]: scanner for scanner in bench.list_scanners()}
    catalogue = scanner_catalogue.load_scanners()
    assert set(listed) == set(catalogue)

    pair = listed["GVS002"]
    entry = catalogue["GVS002"]
    assert pair["is_pair"] and len(pair["mirrors"]) == 2
    assert pair["face_spacing_mm"] == pytest.approx(entry.face_spacing_mm)
    assert pair["mirrors"][0]["max_optical_angle_deg"] == pytest.approx(
        entry.mirrors[0].max_optical_angle_deg
    )
    assert pair["rated_beam_diameter_mm"] == 5.0  # Thorlabs' rating
    assert listed["CRS 8 kHz"]["kind"] == "resonant"
    assert listed["CRS 8 kHz"]["rated_beam_diameter_mm"] is None  # none stated
    assert listed["CRS 8 kHz"]["mirrors"][0]["shape"] == "ellipse"


def test_list_scanners_filters_by_maker_ignoring_case() -> None:
    makers = {scanner["maker"] for scanner in Bench(empty=True).list_scanners("thorlabs")}
    assert makers == {"Thorlabs"}
    assert Bench(empty=True).list_scanners("nobody") == []


def test_add_pair_makes_two_named_mirrors_in_one_assembly() -> None:
    bench = Bench(empty=True)
    fast, slow = bench.add_scanner("GVS002", z_mm=50.0)
    assert (fast.label, slow.label) == ("GVS002 fast", "GVS002 slow")
    assert fast.scan is not None and slow.scan is not None
    assert fast.scan["part"]["part_number"] == "GVS002"
    assert (fast.scan["part"]["mirror_index"], slow.scan["part"]["mirror_index"]) == (0, 1)
    assert fast.assembly is not None and fast.assembly == slow.assembly
    # The second face is the pair's locked internal gap behind the first.
    gap_mm = scanner_parts.internal_gap_mm(scanner_catalogue.find_scanner("GVS002"))
    assert slow.front_z_mm - fast.front_z_mm == pytest.approx(gap_mm)


def test_single_scanner_turns_up_by_default_and_light_to_is_honoured() -> None:
    bench = Bench(empty=True)
    (single,) = bench.add_scanner("GVS001")
    assert single.turn_deg == 90.0
    for light_to, turn_deg in (("-x", 180.0), ("+x", 0.0), ("-y", 270.0), ("+y", 90.0)):
        (turned,) = bench.add_scanner("GVS001", light_to=light_to)
        assert turned.turn_deg == turn_deg
    listed = {scanner["part_number"]: scanner for scanner in bench.list_scanners()}
    assert (listed["GVS001"]["default_light_to"], listed["GVS002"]["default_light_to"]) == (
        "+y",
        "+x",
    )


def test_insert_scanner_goes_in_front_of_a_lens_and_mirror_index_places_one() -> None:
    bench = Bench()  # has a lens
    lens_z = bench.elements[0].front_z_mm
    (mirror,) = bench.insert_scanner("GVS002", lens_z - 40.0, mirror_index=1)
    assert mirror.label == "GVS002 mirror 2"
    assert mirror.index == 0  # in front of the lens
    assert bench.elements[1].kind != "fold_mirror"


def test_unknown_part_and_bad_rotation_are_value_errors_and_change_nothing() -> None:
    bench = Bench(empty=True)
    with pytest.raises(ValueError, match="list_scanners"):
        bench.add_scanner("NOPE-1")
    with pytest.raises(ValueError, match=r"\+y, -y, \+x, -x"):
        bench.add_scanner("GVS001", light_to="up")
    with pytest.raises(ValueError):
        bench.add_scanner("GVS001", mirror_index=1)  # a single has no mirror 1
    assert bench.elements == []


def test_new_scanner_is_in_get_design_and_agrees_with_the_model() -> None:
    model = OpticalModel()
    tools = DesignTools(model)
    result = tools.add_scanner("GVS002")
    assert result["new_element_indices"] == [
        len(model.state.elements) - 2,
        len(model.state.elements) - 1,
    ]
    scan = result["elements"][result["new_element_indices"][0]]["scan"]
    assert scan["part"]["part_number"] == "GVS002"
    assert scan["angle_limit_deg"] == pytest.approx(
        scanner_catalogue.find_scanner("GVS002").mirrors[0].max_optical_angle_deg
    )


def test_set_fast_scanner_chooses_the_fast_axis_and_none_goes_back_to_automatic() -> None:
    assert "set_fast_scanner" in EDITING_TOOL_NAMES
    bench = Bench(empty=True)
    fast, slow = bench.add_scanner("GVS002")
    assert bench._call("get_design")["fast_scanner"] == fast.label  # a pair's first, automatically

    bench.set_fast_scanner(slow.id)
    assert bench._call("get_design")["fast_scanner"] == slow.label
    bench.set_fast_scanner()
    assert bench._call("get_design")["fast_scanner"] == fast.label


def test_set_fast_scanner_refuses_a_mirror_that_does_not_scan() -> None:
    bench = Bench(empty=True)
    bench.add_scanner("GVS001")
    mirror = bench.add_mirror()
    with pytest.raises(ValueError, match="not a scanning mirror"):
        bench.set_fast_scanner(mirror.index)
