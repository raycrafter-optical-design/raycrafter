"""A live instrument saved as a user part keeps its recipe: placed again, it is live (#398)."""

import copy
import json

import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import instruments, user_parts
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import Instrument, PlacedMirror

# Inputs other than the defaults for each kind, so that a part that lost them would show it.
# The Newtonian's coma corrector is a catalogue part, named by its part number.
INPUTS = {
    "relay_4f": {"f1_mm": 40.0, "f2_mm": 120.0, "diameter_mm": 20.0},
    "newtonian": {"primary_diameter_mm": 150.0, "focal_ratio": 4.0, "coma_corrector": "ROSS-CC-F4"},
    "refractor": {"objective": "ed_doublet", "aperture_in": 3.5, "focal_ratio": 6.5},
    "sct": {"aperture_in": 11.0, "focal_ratio": 12.0, "secondary": "flat_slower_primary"},
    "hubble": {"mirror": "corrected"},
    "scanner_relay": {"f1_mm": 40.0, "f2_mm": 80.0, "scanner_1_angle_count": 2.0},
    "oap_scanner_relay": {"rfl1_mm": 50.8, "rfl2_mm": 101.6, "arrangement": "U"},
    "galvo_pair": {"mirror_diameter_mm": 8.0, "gap_mm": 11.0, "scanner_2_angle_count": 2.0},
    "cage_cube": {
        "part": "DFM2",
        "insert": "dichroic_passes",
        "entry_face": "+x",
        "roll": "90",
        "dichroic_thickness_mm": 2.0,
    },
}


def test_every_kind_has_inputs_here():
    assert set(INPUTS) == set(instruments.KINDS)


def new_model(parts_folder) -> OpticalModel:
    """An empty bench that keeps its user parts in ``parts_folder``."""
    model = OpticalModel(empty=True)
    model.parts_folder = parts_folder
    return model


def place_part(model: OpticalModel, name: str, front_z: float) -> list[int]:
    """Place the user part as a front end does: its elements at ``front_z``, live if it holds
    an instrument."""
    part = model.user_part(name)
    assert part.instrument is not None
    return model.insert_instrument(
        part.instrument, part.elements_at(front_z), assembly_name=part.name
    )


@pytest.mark.parametrize("kind_name", sorted(INPUTS))
def test_a_placed_part_is_the_same_live_instrument_with_the_same_spot(kind_name, tmp_path):
    original = new_model(tmp_path)
    original.add_instrument(kind_name, INPUTS[kind_name])
    original.save_user_part(0, "saved")
    saved_data = json.loads(next(tmp_path.glob("*.raycrafter-part")).read_text())
    assert saved_data["instrument"]["kind"] == kind_name

    placed = new_model(tmp_path)
    new_indices = place_part(placed, "saved", original.state.elements[0].z)
    assert new_indices == list(range(len(original.state.elements)))
    (instrument,) = placed.state.instruments.values()
    (original_instrument,) = original.state.instruments.values()
    assert instrument == original_instrument  # the same kind and inputs
    assert placed.state.elements == original.state.elements
    assert placed.state.image_z == pytest.approx(original.state.image_z)
    assert placed.state.fields == original.state.fields  # a scanner's fields made again

    before, after = original.trace_fast(), placed.trace_fast()
    assert len(after.spots) == len(before.spots) > 0
    for old_spot, new_spot in zip(before.spots, after.spots, strict=True):
        assert np.isfinite(new_spot.rms_radius)
        assert new_spot.rms_radius == pytest.approx(old_spot.rms_radius, rel=1e-9, abs=1e-12)


def test_the_placed_instrument_rebuilds_and_detaches_as_one_from_the_menu(tmp_path):
    original = new_model(tmp_path)
    original.add_instrument("relay_4f", INPUTS["relay_4f"])
    original.save_user_part(0, "relay")

    placed = new_model(tmp_path)
    place_part(placed, "relay", 30.0)
    assert placed.assembly_name(0) == "relay"  # named after the part, as any part
    placed.set_instrument_inputs(0, {"f1_mm": 60.0})
    assert placed.state.elements[1].z - placed.state.elements[0].z == pytest.approx(60.0 + 120.0)
    with pytest.raises(ValueError, match="Detach"):
        placed.delete_element(1)
    placed.detach_instrument(0)
    assert placed.state.instruments == {}


def test_names_and_the_back_aperture_mark_go_with_the_part(tmp_path):
    original = new_model(tmp_path)
    original.add_instrument("relay_4f", INPUTS["relay_4f"])
    original.set_label(1, "Tube lens")
    original.set_back_aperture(1)
    original.save_user_part(0, "relay")

    placed = new_model(tmp_path)
    place_part(placed, "relay", 30.0)
    assert placed.state.elements[1].label == "Tube lens"
    assert placed.state.elements[1].is_back_aperture


def test_a_newtonian_part_makes_its_primary_the_filled_stop_as_the_menu_does(tmp_path):
    from_menu = new_model(tmp_path)
    from_menu.add_instrument("newtonian")
    from_menu.save_user_part(0, "scope")

    placed = new_model(tmp_path)
    place_part(placed, "scope", from_menu.state.elements[0].z)
    for model in (from_menu, placed):
        assert model.state.elements[1].is_stop
        assert model.state.fields_fill_stop


def test_placing_is_one_undo_step(tmp_path):
    original = new_model(tmp_path)
    original.add_instrument("relay_4f", INPUTS["relay_4f"])
    original.save_user_part(0, "relay")

    placed = new_model(tmp_path)
    placed.record_undo_step()
    empty = copy.deepcopy(placed.state)
    place_part(placed, "relay", 30.0)
    placed.record_undo_step()
    with_relay = copy.deepcopy(placed.state)

    assert placed.undo()
    assert placed.state == empty and placed.state.instruments == {}
    assert placed.redo()
    assert placed.state == with_relay and len(placed.state.instruments) == 1


def test_a_plain_assembly_part_has_no_recipe_and_its_file_no_instrument_key(tmp_path):
    model = new_model(tmp_path)
    model.add_instrument("relay_4f")
    model.detach_instrument(0)
    file_path = model.save_user_part(0, "plain")
    assert "instrument" not in json.loads(file_path.read_text())
    assert model.user_part("plain").instrument is None


def test_the_bench_places_a_part_live_and_lists_its_kind(tmp_path):
    bench = Bench(empty=True)
    tools = bench._tools  # a headless bench keeps its own model
    tools.model.parts_folder = tmp_path
    bench.add_instrument("relay_4f", f1_mm=40.0, f2_mm=80.0)
    bench.save_user_part(0, "relay")
    assert [part["instrument"] for part in tools.list_user_parts()["user_parts"]] == ["relay_4f"]

    bench.insert_user_part("relay", 500.0)  # behind the first
    assert len(tools.model.state.instruments) == 2
    assert {
        instrument.inputs["f2_mm"] for instrument in tools.model.state.instruments.values()
    } == {80.0}


def test_elements_that_are_not_what_the_recipe_builds_are_refused(tmp_path):
    model = new_model(tmp_path)
    model.add_instrument("relay_4f", INPUTS["relay_4f"])
    model.save_user_part(0, "relay")
    part = model.user_part("relay")
    other = Instrument("relay_4f", {**part.instrument.inputs, "f1_mm": 41.0})
    with pytest.raises(ValueError, match="not the 4f relay that its inputs build"):
        model.insert_instrument(other, part.elements_at(500.0))


# ------------------------------------------------------------------ part files


def saved_relay_file(tmp_path):
    """The file of a 4f relay saved as a user part, and its contents."""
    model = new_model(tmp_path)
    model.add_instrument("relay_4f", INPUTS["relay_4f"])
    file_path = model.save_user_part(0, "relay")
    return file_path, json.loads(file_path.read_text())


@pytest.mark.parametrize(
    "recipe, message",
    [
        ({"kind": "periscope", "inputs": {}}, "no instrument kind 'periscope'"),
        ({"kind": "relay_4f", "inputs": {"f1_mm": 40.0}}, "has the inputs"),
        (
            {"kind": "relay_4f", "inputs": {"f1_mm": -5.0, "f2_mm": 80.0, "diameter_mm": 20.0}},
            "f1",
        ),
        ({"kind": "relay_4f"}, "keys kind, inputs"),
        ("relay_4f", "keys kind, inputs"),
    ],
)
def test_a_part_whose_recipe_cannot_be_built_is_refused_with_the_reason(recipe, message, tmp_path):
    file_path, data = saved_relay_file(tmp_path)
    data["instrument"] = recipe
    file_path.write_text(json.dumps(data))
    with pytest.raises(user_parts.UserPartError, match="cannot build") as refusal:
        user_parts.load_part(file_path)
    assert message in str(refusal.value)
    parts, problems = user_parts.load_parts(tmp_path)  # the others are still listed
    assert parts == [] and len(problems) == 1


def test_an_unknown_key_is_still_refused(tmp_path):
    file_path, data = saved_relay_file(tmp_path)
    data["periscope"] = {}
    file_path.write_text(json.dumps(data))
    with pytest.raises(user_parts.UserPartError, match="may have"):
        user_parts.load_part(file_path)


def test_a_renamed_part_keeps_its_recipe(tmp_path):
    saved_relay_file(tmp_path)
    user_parts.rename_part("relay", "my relay", tmp_path)
    part = user_parts.find_part("my relay", tmp_path)
    assert part.instrument == Instrument("relay_4f", {**INPUTS["relay_4f"]})


def test_reading_a_part_builds_its_elements_from_the_recipe(tmp_path):
    """The recipe is what counts: its elements are built again, never taken from the file."""
    file_path, data = saved_relay_file(tmp_path)
    data["lenses"][1]["front_z_mm"] += 7.0  # as a file saved before a fix to the builder
    file_path.write_text(json.dumps(data))
    part = user_parts.load_part(file_path)
    assert part.elements[1].z - part.elements[0].z == pytest.approx(40.0 + 120.0)


def test_an_oap_relay_part_saved_before_the_layout_input_opens_with_the_scanners_on_the_axes(
    tmp_path,
):
    """A part saved before the OAP relay had ``layout`` (#367) opens as it was built then, with
    the scanners on the OAP axes (OAP 1 focusing), not as the new default, the PSE."""
    model = new_model(tmp_path)
    model.add_instrument("oap_scanner_relay", {**INPUTS["oap_scanner_relay"], "layout": "on_axes"})
    file_path = model.save_user_part(0, "old relay")
    data = json.loads(file_path.read_text())
    del data["instrument"]["inputs"]["layout"]
    file_path.write_text(json.dumps(data))
    part = user_parts.load_part(file_path)
    assert part.instrument.inputs["layout"] == "on_axes"
    assert part.elements[1].collimates is False  # OAP 1 focuses the collimated beam
    assert part.elements[2].collimates is True


# ------------------------------------------------------------------ media around it


def bench_in_water(parts_folder) -> OpticalModel:
    """Two ideal lenses far apart with water between them, where an instrument can go."""
    model = new_model(parts_folder)
    model.insert_element(model.make_paraxial_lens(100.0, z=30.0))
    model.insert_element(model.make_paraxial_lens(100.0, z=3000.0))
    model.set_gap_medium(0, "WATER")
    return model


def gap_media(model: OpticalModel) -> list[str]:
    return [element.medium_after for element in model.state.elements]


# The Hubble is almost 10 m long: it does not fit between the bench's two lenses, 3 m apart.
@pytest.mark.parametrize("kind_name", sorted(set(INPUTS) - {"hubble"}))
def test_in_water_the_menu_and_the_part_give_the_same_media_and_the_bench_stays_editable(
    kind_name, tmp_path
):
    """Its inside keeps the air it was built with, whatever is around it; edits around it are
    not refused for changing it (#398)."""
    source = new_model(tmp_path)
    source.add_instrument(kind_name, INPUTS[kind_name])
    source.save_user_part(0, "saved")

    from_menu = bench_in_water(tmp_path)
    from_part = bench_in_water(tmp_path)
    ends = (source.state.elements[0], source.state.elements[-1])
    if any(isinstance(element, PlacedMirror) for element in ends):
        # An end mirror would be between the water and the air inside: refused (#432)
        with pytest.raises(ValueError, match="between two media"):
            from_menu.add_instrument(kind_name, INPUTS[kind_name], front_z=100.0)
        with pytest.raises(ValueError, match="between two media"):
            place_part(from_part, "saved", 100.0)
        assert len(from_part.state.elements) == 2
        return
    from_menu.add_instrument(kind_name, INPUTS[kind_name], front_z=100.0)
    place_part(from_part, "saved", 100.0)
    assert gap_media(from_part) == gap_media(from_menu)
    media = gap_media(from_menu)
    assert media[0] == media[-2] == "WATER"  # around it
    assert set(media[1:-2]) == {"air"}  # inside it

    for model in (from_menu, from_part):
        model.set_gap_medium(len(model.state.elements) - 2, "air")  # behind it
        model.set_gap_medium(0, "WATER")  # in front of it, again
        model.move_element(len(model.state.elements) - 1, 3100.0)
        assert gap_media(model)[1:-2] == media[1:-2]
        assert len(model.state.instruments) == 1


def test_saved_names_go_only_to_elements_like_those_saved(tmp_path):
    """A part whose saved elements are not those its recipe builds now keeps the built ones'
    names and marks, not names meant for other elements."""
    file_path, data = saved_relay_file(tmp_path)
    data["lenses"][0]["label"] = "Scan lens"
    data["lenses"].append(dict(data["lenses"][1], label="Extra"))
    file_path.write_text(json.dumps(data))
    part = user_parts.load_part(file_path)
    assert [element.label for element in part.elements] == ["", ""]

    del data["lenses"][-1]
    file_path.write_text(json.dumps(data))
    part = user_parts.load_part(file_path)
    assert [element.label for element in part.elements] == ["Scan lens", ""]


def test_a_refused_placing_leaves_the_parts_stop_mark(tmp_path):
    model = new_model(tmp_path)
    model.add_instrument("newtonian")
    model.save_user_part(0, "scope")
    elements = model.user_part("scope").elements_at(model.state.elements[0].z)  # on itself
    assert elements[1].is_stop
    with pytest.raises(ValueError):
        model.insert_instrument(model.user_part("scope").instrument, elements)
    assert elements[1].is_stop
