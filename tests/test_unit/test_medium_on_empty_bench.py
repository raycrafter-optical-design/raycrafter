"""A medium set for the source on an empty bench stays in front of the first element put there:
behind that is air, whichever way it came, and the tool's reply says so."""

from pathlib import Path

import pytest

from raycrafter import Bench
from raycrafter.control.tool_names import EDITING_TOOL_NAMES
from raycrafter.control.tools import DesignTools
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.materials import ISO_OIL, WATER
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import OpticalState

ZMX_LENS = str(Path(__file__).parents[1] / "data" / "zemax" / "achromat.zmx")
LENS = {"part_number": "AC254-100-A"}

# Every tool that puts an element with a surface on the bench, with and without a place for it
ADDING_CALLS = [
    ("add_lens", LENS),
    ("insert_lens", {**LENS, "front_z_mm": 60.0}),
    ("add_paraxial_lens", {"focal_length_mm": 50.0}),
    ("add_paraxial_lens", {"focal_length_mm": 50.0, "front_z_mm": 60.0}),
    ("add_aberrated_lens", {"focal_length_mm": 50.0, "front_z_mm": 60.0}),
    ("add_objective", {"focal_length_mm": 9.0, "numerical_aperture": 0.8}),
    ("add_objective", {"focal_length_mm": 9.0, "numerical_aperture": 0.8, "front_z_mm": 60.0}),
    ("add_window", {}),
    ("add_window", {"front_z_mm": 60.0}),
    ("add_beam_splitter_cube", {}),
    ("add_beam_splitter_cube", {"front_z_mm": 60.0}),
    ("add_polarisation_plate", {"kind": "quarter_wave_plate", "front_z_mm": 60.0}),
    ("add_polarisation_part", {"part_number": "PBS251"}),
    ("add_polarisation_part", {"part_number": "VA5-633", "front_z_mm": 60.0}),
    ("add_instrument", {"kind": "relay_4f"}),
    ("add_instrument", {"kind": "relay_4f", "front_z_mm": 60.0}),
    ("add_instrument", {"kind": "hubble"}),  # mirrors only, but with its own air inside
    ("insert_from_file", {"file_path": ZMX_LENS, "front_z_mm": 60.0}),
]
# and those of what stands in a medium, or sends the light back into it
SURFACELESS_CALLS = [
    ("add_aperture", {}),
    ("add_aperture", {"front_z_mm": 60.0}),
    ("add_aperture", {"diameter_mm": 5.0}),
    ("add_aperture", {"diameter_mm": 5.0, "front_z_mm": 60.0}),
    ("add_mirror", {}),
    ("insert_mirror", {"z_mm": 60.0}),
    ("add_obstruction", {"diameter_mm": 2.0}),
    ("insert_obstruction", {"z_mm": 60.0, "diameter_mm": 2.0}),
    ("add_scanner", {"part_number": "GVS001"}),
    ("insert_scanner", {"part_number": "GVS001", "z_mm": 60.0}),
]


def wet_tools(medium: str = "water") -> DesignTools:
    """The tools on an empty bench whose source is in a medium."""
    tools = DesignTools(OpticalModel(empty=True))
    tools.set_source_medium(medium)
    return tools


def media_of(state: OpticalState) -> list[str]:
    return [state.source_medium] + [element.medium_after for element in state.elements]


@pytest.mark.parametrize("tool_name, arguments", ADDING_CALLS)
def test_the_medium_stays_in_front_and_the_reply_says_so(tool_name, arguments):
    tools = wet_tools()

    reply = getattr(tools, tool_name)(**arguments)

    media = media_of(tools.model.state)
    assert media == [WATER] + ["air"] * (len(media) - 1)
    first = tools.model.state.elements[0]
    assert f"Water stays in front of {first.name}; behind it is air" in reply["notes"]


@pytest.mark.parametrize("tool_name, arguments", SURFACELESS_CALLS)
def test_what_has_no_surface_does_not_end_it_but_the_next_lens_does(tool_name, arguments):
    tools = wet_tools()
    reply = getattr(tools, tool_name)(**arguments)
    assert set(media_of(tools.model.state)) == {WATER}
    assert any("still everywhere on the bench" in note for note in reply["notes"])

    reply = tools.insert_lens("AC254-100-A", 150.0)

    media = media_of(tools.model.state)
    assert media == [WATER] * (len(media) - 1) + ["air"]
    assert "behind it is air" in reply["notes"][-1]


@pytest.mark.parametrize("diameter_mm", [None, 5.0])
def test_a_lens_put_in_front_of_an_iris_leaves_air_behind_both(diameter_mm):
    tools = wet_tools()
    tools.add_aperture(diameter_mm=diameter_mm, front_z_mm=100.0)
    tools.insert_lens("AC254-100-A", 40.0)
    assert media_of(tools.model.state) == [WATER, "air", "air"]


@pytest.mark.parametrize("sized", ["at once", "later"])
@pytest.mark.parametrize("front_z_mm", [None, 20.0])
def test_an_iris_in_front_of_a_dipping_objective_leaves_it_in_water(sized, front_z_mm):
    """An iris has water on both sides whatever its size, and whenever that was set."""
    tools = wet_tools()
    tools.add_aperture(diameter_mm=5.0 if sized == "at once" else None, front_z_mm=front_z_mm)
    if sized == "later":
        tools.set_aperture(0, diameter_mm=5.0)
    tools.add_objective(
        focal_length_mm=9.0, numerical_aperture=0.8, immersion_index=1.33, front_z_mm=150.0
    )
    assert media_of(tools.model.state) == [WATER, WATER, "air"]
    assert immersion_warnings(tools.model.state) == []


def test_every_adding_tool_is_tried_here():
    adding = {
        name
        for name in EDITING_TOOL_NAMES
        if name.startswith(("add_", "insert_")) and name != "add_field"
    }
    tried = {name for name, _arguments in ADDING_CALLS + SURFACELESS_CALLS}
    assert adding - tried == {"insert_user_part"}  # its test is the next one


def test_a_user_part_with_a_medium_inside_keeps_it_and_has_air_behind(tmp_path):
    model = OpticalModel(empty=True)
    model.parts_folder = tmp_path
    tools = DesignTools(model)
    for _ in range(2):
        tools.add_lens("AC254-100-A")
    tools.make_assembly(0, 1)
    tools.set_gap_medium(0, ISO_OIL)
    tools.set_gap_medium(1, "water")  # behind the part: not the part's own
    tools.save_user_part(0, "Pair in oil")
    tools.new_design(discard_unsaved=True)
    tools.set_source_medium("water")

    reply = tools.insert_user_part("Pair in oil", 60.0)

    assert media_of(model.state) == [WATER, ISO_OIL, "air"]
    assert reply["notes"][-1].startswith("Water stays in front of")
    assert reply["notes"][-1].endswith("is air")


def test_an_element_in_a_gap_that_ends_is_still_in_its_medium_on_both_sides():
    tools = DesignTools(OpticalModel(empty=True))
    tools.insert_lens("AC254-100-A", 100.0)
    tools.set_source_medium("water")

    reply = tools.add_window(front_z_mm=50.0)  # a coverslip in the water

    assert media_of(tools.model.state) == [WATER, WATER, "air"]
    assert "notes" not in reply


def test_no_note_with_only_air():
    tools = DesignTools(OpticalModel(empty=True))
    assert "notes" not in tools.add_lens("AC254-100-A")


def test_undo_and_redo():
    tools = wet_tools()
    model = tools.model
    model.history.record(model.state)
    tools.insert_lens("AC254-100-A", 60.0)
    model.history.record(model.state)
    model.undo()
    assert media_of(model.state) == [WATER]
    model.redo()
    assert media_of(model.state) == [WATER, "air"]


@pytest.mark.parametrize("behind", ["air", WATER, ISO_OIL])
def test_moving_the_only_aperture_changes_no_medium(behind):
    tools = wet_tools()
    tools.add_aperture(diameter_mm=5.0, front_z_mm=60.0)
    tools.set_gap_medium(0, behind)
    tools.move_element(0, 80.0)
    assert tools.model.state.elements[0].z == pytest.approx(80.0)
    assert media_of(tools.model.state) == [WATER, behind]


def test_an_aperture_in_front_of_the_source_leaves_the_source_in_its_medium():
    tools = wet_tools()
    tools.lock_source_gap(False)
    tools.set_source_z(50.0)
    tools.add_aperture(diameter_mm=5.0, front_z_mm=20.0)
    state = tools.model.state
    assert state.source_z > state.elements[0].z and state.medium_at_source() == WATER
    tools.insert_lens("AC254-100-A", 100.0)
    assert (state.medium_at_source(), state.image_medium()) == (WATER, "air")


@pytest.mark.parametrize("light", ["light guide", "tissue phantom"])
def test_with_a_light_guide_or_a_tissue_phantom(light):
    tools = wet_tools()
    tools.set_finite_object()
    if light == "light guide":
        tools.set_light_guide(diameter_mm=0.2, numerical_aperture=0.3)
    else:
        tools.set_tissue_phantom(preset="ZINTER_2011_LS100")
    tools.insert_lens("AC254-100-A", 60.0)
    assert media_of(tools.model.state) == [WATER, "air"]


def test_the_magnification_of_a_dipping_objective_and_its_tube_lens():
    bench = Bench(empty=True)
    bench.set_finite_object()
    bench.set_source_medium("water")
    bench.set_field(0, numerical_aperture=0.5)
    bench.add_objective(
        focal_length_mm=9.0, numerical_aperture=0.8, immersion_index=1.33, front_z_mm=30.0
    )
    tube_lens = bench.add_lens("AC254-100-A")
    bench.put_source_on_focus()
    bench.autofocus()

    assert bench.elements[0].medium_after == "air"
    # f_tube / f_objective; it was -23.5 with water behind the objective
    assert bench.summary().magnification == pytest.approx(-100.0 / 9.0, rel=0.01)
    assert tube_lens.medium_after == "air"


# ------------------------------------------------------------ the warning


def dipping_bench() -> OpticalModel:
    tools = wet_tools()
    tools.add_objective(
        focal_length_mm=9.0, numerical_aperture=0.8, immersion_index=1.33, front_z_mm=30.0
    )
    return tools.model


def test_a_dipping_objective_with_water_on_both_sides_gets_a_warning():
    model = dipping_bench()
    assert immersion_warnings(model.state) == []
    model.set_gap_medium(0, WATER)
    (warning,) = immersion_warnings(model.state)
    assert "has Water on both sides" in warning and "empty the gap after it" in warning


def test_with_water_behind_only_the_warning_is_of_its_front():
    model = dipping_bench()
    model.set_gap_medium(0, WATER)
    model.set_gap_medium(SOURCE_GAP_INDEX, "air")
    (warning,) = immersion_warnings(model.state)
    assert "both sides" not in warning


def test_a_catalogue_objective_turned_round_is_judged_by_its_own_back():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_lens("OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4")
    tools.model.flip_lens(0)
    tools.set_gap_medium(0, "water")  # light sent backwards, into the water: as it is meant
    assert immersion_warnings(tools.model.state) == []
    tools.set_source_medium("water")
    (warning,) = immersion_warnings(tools.model.state)
    assert "empty the gap in front of it" in warning


def test_an_air_objective_gets_no_such_warning():
    tools = DesignTools(OpticalModel(empty=True))
    tools.add_objective(focal_length_mm=9.0, numerical_aperture=0.3)
    assert immersion_warnings(tools.model.state) == []


def test_a_dipping_objective_met_twice_gets_no_warning():
    """Focusing onto a mirror in its water and back: the water is on its front both times."""
    bench = Bench(empty=True)
    bench.set_field(0, diameter_mm=3.0)
    bench.add_lens("OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4")
    bench.flip_lens(0)
    bench.set_gap_medium(0, "water")
    mirror = bench.add_mirror(incidence_deg=0.0, diameter_mm=25.4)
    bench.send_light_back(mirror.index)
    assert len(bench.elements) == 3
    assert immersion_warnings(bench._state()) == []


def test_a_lens_put_into_a_return_pass_in_water_has_air_to_the_mirror():
    """The mirror sends the light back into what is in front of it: air, behind the new lens."""
    bench = Bench(empty=True)
    bench.set_source_medium("water")
    bench.set_field(0, diameter_mm=3.0)
    bench.add_lens("AC254-100-A", front_z_mm=60.0)
    mirror = bench.add_mirror(incidence_deg=0.0, diameter_mm=25.4)
    bench.send_light_back(mirror.index)
    assert media_of(bench._state()) == [WATER, "air", "air", WATER]
