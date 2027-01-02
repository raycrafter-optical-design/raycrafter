"""Live instruments (#377): the framework in ``raycrafter.core.instruments`` and its first
kind, the 4f relay (``raycrafter.core.relay_4f``)."""

import copy
import inspect
import json

import numpy as np
import pytest

from raycrafter.core import instruments, newtonian, project_file, relay_4f
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import (
    ImportedSource,
    Instrument,
    PlacedLens,
    state_from_dict,
    state_to_dict,
)

RELAY = relay_4f.KIND.name


def model_with_relay(f1_mm: float = 50.0, f2_mm: float = 100.0) -> OpticalModel:
    """An empty bench with a 4f relay (elements 0 and 1) and a paraxial lens behind it (2)."""
    model = OpticalModel(empty=True)
    model.add_instrument(RELAY, {"f1_mm": f1_mm, "f2_mm": f2_mm})
    model.insert_element(model.make_paraxial_lens(80.0, z=model.state.elements[1].z + 40.0))
    return model


def relay_lenses(model: OpticalModel) -> tuple[PlacedLens, PlacedLens]:
    first, second = model.state.elements[:2]
    assert isinstance(first, PlacedLens) and isinstance(second, PlacedLens)
    return first, second


# ------------------------------------------------------------------ physics


@pytest.mark.parametrize(("f1_mm", "f2_mm"), [(40.0, 120.0), (100.0, 50.0), (75.0, 75.0)])
def test_the_relay_images_its_front_focal_plane_at_minus_f2_over_f1_2f1_plus_2f2_away(f1_mm, f2_mm):
    """Traced: an object f1 in front of the first lens is in focus 2 (f1 + f2) from it, and an
    object point 2 mm up is imaged -f2/f1 times as high."""
    height_mm = 2.0
    model = OpticalModel(empty=True)
    model.set_finite_object(True)
    model.add_field()
    model.set_field_value(1, "height_y_mm", height_mm)
    for index in (0, 1):
        model.set_field_value(index, "numerical_aperture", 0.05)
    model.add_instrument(RELAY, {"f1_mm": f1_mm, "f2_mm": f2_mm, "diameter_mm": 60.0}, f1_mm)
    assert model.state.source_z == 0.0  # the object plane stays where it is

    model.autofocus(move_source=False)
    expected_length_mm = 2.0 * (f1_mm + f2_mm)
    assert model.state.image_z - model.state.source_z == pytest.approx(expected_length_mm, abs=1e-6)
    trace = model.trace_fast()
    magnification = -f2_mm / f1_mm
    assert trace.summary.magnification == pytest.approx(magnification, rel=1e-9)
    image_heights_mm = trace.spots[1].position_y
    np.testing.assert_allclose(image_heights_mm, magnification * height_mm, atol=1e-9)

    shown = {result.name: result.value for result in instruments.instrument_results(model.state, 0)}
    assert shown == {
        "magnification": pytest.approx(magnification),
        "length_mm": pytest.approx(expected_length_mm),
    }


def test_the_relay_expands_a_collimated_beam_f2_over_f1_times():
    """The same pair as a Keplerian beam expander: collimated in, collimated out, wider."""
    model = OpticalModel(empty=True)
    model.add_instrument(RELAY, {"f1_mm": 50.0, "f2_mm": 150.0, "diameter_mm": 60.0})
    model.autofocus()
    collimation = model.compute_collimation()
    assert collimation.is_collimated
    assert collimation.diameter_ratio == pytest.approx(3.0, rel=1e-6)


# ------------------------------------------------------------------ adding and rebuilding


def test_an_instrument_goes_behind_the_last_element_as_an_assembly_named_after_its_kind():
    model = OpticalModel()  # the default lens
    instrument_id = model.add_instrument(RELAY)
    state = model.state
    assert [element.assembly_id for element in state.elements] == [
        None,
        instrument_id,
        instrument_id,
    ]
    assert state.assembly_names[instrument_id] == "4f relay"
    assert state.instruments[instrument_id] == Instrument(RELAY, relay_4f.KIND.default_inputs())
    assert state.elements[1].z == pytest.approx(state.elements[0].back_z + 10.0)


@pytest.mark.parametrize(
    ("changes", "lens_f_mm"),
    [
        ({"f1_mm": 30.0}, (30.0, 100.0)),
        ({"f2_mm": 250.0}, (50.0, 250.0)),
        ({"diameter_mm": 12.0}, (50.0, 100.0)),
        ({"f1_mm": 20.0, "f2_mm": 20.0}, (20.0, 20.0)),
    ],
)
def test_every_input_change_rebuilds_the_relay_in_place(changes, lens_f_mm):
    model = model_with_relay()
    state = model.state
    front_z = state.elements[0].z
    ids = [element.element_id for element in state.elements]
    behind_gap_mm = state.elements[2].z - state.elements[1].back_z
    image_gap_mm = state.image_z - state.elements[2].back_z

    model.set_instrument_inputs(1, changes)

    first, second = relay_lenses(model)
    assert (first.paraxial_focal_length_mm, second.paraxial_focal_length_mm) == lens_f_mm
    assert first.z == front_z  # its front stays
    assert second.z - first.z == pytest.approx(sum(lens_f_mm))
    diameter_mm = changes.get("diameter_mm", 25.4)
    assert 2.0 * first.semi_aperture == pytest.approx(diameter_mm)
    # What is behind keeps its gaps; the ids stay with the positions.
    assert state.elements[2].z - second.back_z == pytest.approx(behind_gap_mm)
    assert state.image_z - state.elements[2].back_z == pytest.approx(image_gap_mm)
    assert [element.element_id for element in state.elements] == ids
    assert state.instruments[first.assembly_id].inputs == relay_4f.KIND.checked_inputs(
        changes, {"f1_mm": 50.0, "f2_mm": 100.0, "diameter_mm": 25.4}
    )
    assert first.locked_to_next and first.assembly_id == second.assembly_id


def test_a_rebuild_keeps_names_roles_and_the_gap_behind():
    model = model_with_relay()
    model.set_label(0, "Objective")
    model.set_stop(1)
    model.set_gap_locked(1, True)
    model.set_instrument_inputs(0, {"f2_mm": 60.0})
    first, second = relay_lenses(model)
    assert first.label == "Objective" and second.is_stop and second.locked_to_next


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"f1_mm": 0.0}, "f1 must be from 1 to 10000 mm"),
        ({"f3_mm": 10.0}, "has no input 'f3_mm'"),
        ({"diameter_mm": "wide"}, "must be a number"),
    ],
)
def test_inputs_outside_the_spec_are_refused_and_change_nothing(changes, message):
    model = model_with_relay()
    before = state_to_dict(model.state)
    with pytest.raises(ValueError, match=message):
        model.set_instrument_inputs(0, changes)
    assert state_to_dict(model.state) == before


def test_a_rebuild_that_would_overlap_the_element_in_front_is_refused():
    """A biconcave lens's rim reaches behind its back vertex, the further the wider the lens
    behind it: a relay just clear of it at 10 mm across would cut into it at 25 mm."""
    model = OpticalModel(empty=True)
    model.add_lens("LD1464-A")
    lens = model.state.elements[0]
    model.add_instrument(RELAY, {"diameter_mm": 10.0}, front_z=lens.back_z + 0.5)
    before = state_to_dict(model.state)
    with pytest.raises(ValueError, match="cannot be rebuilt. It would overlap its neighbour"):
        model.set_instrument_inputs(1, {"diameter_mm": 25.0})
    assert state_to_dict(model.state) == before


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="no instrument kind 'telescope'"):
        OpticalModel(empty=True).add_instrument("telescope")


# ------------------------------------------------------------------ undo and redo


def test_a_rebuild_is_one_undo_step_and_redo_brings_it_back():
    model = model_with_relay()
    model.record_undo_step()
    model.set_instrument_inputs(0, {"f1_mm": 25.0, "f2_mm": 75.0})
    model.record_undo_step()
    rebuilt = copy.deepcopy(model.state)

    assert model.undo()
    assert relay_lenses(model)[0].paraxial_focal_length_mm == 50.0
    assert next(iter(model.state.instruments.values())).inputs["f1_mm"] == 50.0
    assert model.redo()
    assert model.state == rebuilt


# ------------------------------------------------------------------ project files


def test_the_recipe_and_its_elements_survive_a_project_file(tmp_path):
    model = model_with_relay(f1_mm=30.0, f2_mm=90.0)
    path = tmp_path / "relay.raycrafter"
    model.save_project(path)
    data = json.loads(path.read_text())
    assert data["instruments"] == [
        {
            "assembly": 1,
            "kind": RELAY,
            "inputs": {"f1_mm": 30.0, "f2_mm": 90.0, "diameter_mm": 25.4},
        }
    ]

    reopened = OpticalModel(empty=True)
    reopened.load_project(path)
    assert reopened.state.instruments == model.state.instruments
    assert reopened.state.elements == model.state.elements
    reopened.set_instrument_inputs(0, {"f1_mm": 40.0})  # it is still live
    assert relay_lenses(reopened)[1].z - relay_lenses(reopened)[0].z == pytest.approx(130.0)


def test_an_input_added_later_takes_its_default_when_a_file_lacks_it():
    """A kind may gain inputs (#411): a file saved before has none for them. Only inputs
    marked ``may_be_absent`` may be missing; any other is refused."""
    model = OpticalModel(empty=True)
    model.add_instrument(newtonian.KIND.name, {})
    data = project_file.project_to_dict(model.state)
    del data["instruments"][0]["inputs"]["coma_corrector"]
    (instrument,) = project_file.project_from_dict(data).instruments.values()
    assert instrument.inputs["coma_corrector"] == newtonian.NO_CORRECTOR

    del data["instruments"][0]["inputs"]["focal_ratio"]
    assert not newtonian.KIND.input_spec("focal_ratio").may_be_absent
    with pytest.raises(project_file.ProjectFileError, match="has the inputs"):
        project_file.project_from_dict(data)


def test_a_file_without_instruments_opens_with_none():
    data = project_file.project_to_dict(model_with_relay().state)
    del data["instruments"]
    assert project_file.project_from_dict(data).instruments == {}


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"assembly": 7, "kind": RELAY, "inputs": {}}, "there is no assembly 7"),
        ({"assembly": 1, "kind": "zoom", "inputs": {}}, "no instrument kind 'zoom'"),
        ({"assembly": 1, "kind": RELAY, "inputs": {"f1_mm": 50.0}}, "has the inputs"),
        ({"assembly": 1, "kind": RELAY, "inputs": {"zoom_mm": 50.0}}, "has the inputs"),
        (
            {"assembly": 1, "kind": RELAY, "inputs": {"f1_mm": -5, "f2_mm": 5, "diameter_mm": 5}},
            "f1 must be from",
        ),
        ({"assembly": 1, "kind": RELAY}, "must be an object with the keys"),
    ],
)
def test_a_file_with_a_broken_instrument_is_refused(entry, message):
    data = project_file.project_to_dict(model_with_relay().state)
    data["instruments"] = [entry]
    with pytest.raises(project_file.ProjectFileError, match=message):
        project_file.project_from_dict(data)


def test_the_state_copied_between_processes_keeps_the_instruments():
    state = model_with_relay().state
    assert state_from_dict(json.loads(json.dumps(state_to_dict(state)))) == state


def test_an_instrument_alone_does_not_count_as_a_change_since_import():
    state = model_with_relay().state
    imported = copy.deepcopy(state)
    imported.instruments = {}
    state.imported_from = ImportedSource("zmx", "x.zmx", "", "", "test", imported)
    assert state.modified_since_import() is False


# ------------------------------------------------------------------ detach and remove


def test_detach_leaves_single_elements_that_can_be_edited():
    """The gaps stayed locked after Detach, in an assembly that had to be split as well."""
    model = model_with_relay()
    model.set_gap_locked(1, True)  # behind the instrument: not its own gap
    positions_mm = [element.z for element in model.state.elements]
    model.detach_instrument(1)
    assert model.state.instruments == {} and model.state.assembly_names == {}
    assert [element.assembly_id for element in model.state.elements] == [None] * 3
    assert [element.z for element in model.state.elements] == positions_mm
    assert [gap.locked for gap in model.air_gaps()[:2]] == [False, True]
    model.set_gap(0, 120.0)
    assert model.air_gaps()[0].width_mm == pytest.approx(120.0)
    model.set_paraxial_lens(0, 30.0, 20.0)  # allowed now
    assert relay_lenses(model)[0].paraxial_focal_length_mm == 30.0
    with pytest.raises(ValueError, match="not part of an instrument"):
        model.set_instrument_inputs(0, {"f1_mm": 10.0})


def test_remove_takes_every_element_of_it_off_the_bench():
    model = model_with_relay()
    model.remove_instrument(0)
    assert model.state.instruments == {}
    assert len(model.state.elements) == 1
    assert model.state.elements[0].paraxial_focal_length_mm == 80.0


# ------------------------------------------------------------------ the guard


REFUSED_EDITS = {
    "change a lens": lambda model: model.set_paraxial_lens(0, 30.0, 20.0),
    "delete an element": lambda model: model.delete_element(1),
    "fill its inner gap": lambda model: model.set_gap_medium(0, "WATER"),
    "split it": lambda model: model.split_assembly(0),
    "turn it round": lambda model: model.flip_assembly(0),
    "put an aperture inside": lambda model: model.insert_element(model.make_aperture(120.0, 5.0)),
    "make it part of a larger assembly": lambda model: model.make_assembly(0, 2),
    "replace a lens": lambda model: model.replace_lens(0, model.make_lens("AC254-050-A")),
}


@pytest.mark.parametrize("edit", REFUSED_EDITS.values(), ids=REFUSED_EDITS.keys())
def test_editing_an_element_of_an_instrument_is_refused_and_changes_nothing(edit):
    model = model_with_relay()
    before = copy.deepcopy(model.state)
    with pytest.raises(ValueError, match="change only through its inputs.*Detach"):
        edit(model)
    assert model.state == before


GAP_EDITS = {
    "type its inner gap": lambda model: model.set_gap(0, 120.0),
    "unlock its inner gap": lambda model: model.set_gap_locked(0, False),
}


@pytest.mark.parametrize("edit", GAP_EDITS.values(), ids=GAP_EDITS.keys())
def test_a_gap_inside_an_instrument_points_to_its_inputs_not_to_split(edit):
    """#398: the assembly's message said "split it", which the instrument then refuses."""
    model = model_with_relay()
    model.rename_assembly(0, "Relay A")
    before = copy.deepcopy(model.state)
    with pytest.raises(ValueError) as refusal:
        edit(model)
    message = str(refusal.value)
    assert message == (
        "The gaps inside the Relay A are set by its inputs: change those, or Detach it to "
        "edit it freely"
    )
    assert model.state == before


def test_a_gap_inside_a_plain_assembly_still_says_split_it():
    model = model_with_relay()
    model.detach_instrument(0)
    model.make_assembly(0, 1)
    with pytest.raises(ValueError, match="split it"):
        model.set_gap(0, 120.0)


ALLOWED_EDITS = {
    "move it whole": lambda model: model.move_element(1, 200.0),
    "set the gap in front": lambda model: (
        model.set_source_gap_locked(False),
        model.set_source_gap(20.0),
    ),
    "set the gap behind": lambda model: model.set_gap(1, 25.0),
    "fill the gap behind": lambda model: model.set_gap_medium(1, "WATER"),
    "name an element": lambda model: model.set_label(0, "Scan lens"),
    "name the instrument": lambda model: model.rename_assembly(0, "Relay"),
    "make a lens the stop": lambda model: model.set_stop(0),
    "edit the lens behind": lambda model: model.set_paraxial_lens(2, 60.0, 20.0),
}


@pytest.mark.parametrize("edit", ALLOWED_EDITS.values(), ids=ALLOWED_EDITS.keys())
def test_edits_that_leave_the_instrument_as_built_are_allowed(edit):
    model = model_with_relay()
    edit(model)
    assert len(model.state.instruments) == 1
    first, second = relay_lenses(model)
    assert second.z - first.z == pytest.approx(150.0)


def test_the_guard_compares_the_instrument_not_its_place():
    state = model_with_relay().state
    moved = copy.deepcopy(state)
    for element in moved.elements:
        element.z += 12.345678901
    assert instruments.edit_problem(state, moved) is None
    moved.elements[1].z += 1.0
    assert "4f relay" in instruments.edit_problem(state, moved)


def test_the_report_line_names_the_kind_and_inputs():
    state = model_with_relay().state
    assert instruments.describe(state, 1) == (
        "4f relay: f1 = 50 mm, f2 = 100 mm, Ø = 25.4 mm (M = -2, length = 300 mm)"
    )
    state.assembly_names[1] = "Relay"
    assert instruments.describe(state, 1).startswith("Relay (4f relay): ")


# Every public method of OpticalModel that is not guarded by ``keeps_instruments``, with why it
# cannot change an instrument's elements. A new method must be guarded or listed here.
UNGUARDED_METHODS = {
    # It reads the bench, or works on a copy of it, and changes nothing.
    **dict.fromkeys(
        [
            "air_gaps", "assembly_indices", "assembly_name", "block_indices", "build_scene",
            "can_reimport_original_zmx", "reimport_would_lose_edits", "current_design", "design_is_edited",
            "designs_as_shown", "evaluated_state", "evaluation_z", "free_front_z",
            "has_unsaved_changes", "highest_source_z", "in_plossl_pair", "is_nearly_afocal",
            "lens_focal_length_mm",
            "optimise_gap", "optimise_gaps", "part_from_file", "prepare_light_sheet",
            "prepare_two_photon_scan", "prepare_two_photon_spot", "reason_no_plossl", "source_gap",
            "source_image_z",
            "stop_clipped_by", "trace_at_evaluation_plane", "trace_fast",
            "unavailable_analyses", "user_part", "user_parts", "user_parts_and_problems",
            "export_scattered_rays",
            "save_project", "save_step", "save_svg", "save_zmx", "mark_saved",
        ],
        "reads only",
    ),
    # It makes an element that is not yet on the bench.
    **dict.fromkeys(
        ["make_aperture", "make_catalogue_part", "make_cube", "make_lens", "make_mirror", "make_objective",
         "make_obstruction", "make_paraxial_lens", "make_polarisation_plate", "make_polarisation_part", "make_window"],
        "not on the bench",
    ),
    # It changes the fields, light, planes, detector, phantom or tolerances: no element.
    **dict.fromkeys(
        [
            "add_field", "remove_fields", "select_field", "set_all_fields", "set_field_value",
            "set_source_polarisation", "set_source_power",
            "set_fields_value", "set_field_values",
            "set_field_wavelengths", "set_field_colour", "set_colour_rule", "set_rays_per_field",
            "set_finite_object", "set_beam_profile", "set_gaussian_fill_factor",
            "set_profile_and_fill_factor",
            "set_scan_pattern", "set_fast_scanner", "set_light_guide", "clear_light_guide",
            "switch_light_to_beams",
            "set_fields_fill_stop", "set_stop_fill_fraction", "set_detector", "place_detector",
            "remove_detector", "set_image_radius", "set_image_semi_aperture",
            "set_evaluation_plane", "separate_evaluation_plane", "couple_evaluation_plane",
            "move_evaluation_plane_to_nearest_focus", "set_tissue_phantom",
            "clear_tissue_phantom", "set_emitter", "set_tolerances", "set_source_gap_locked",
            "autofocus", "put_source_on_focus", "set_image_z",
            "set_ignore_field_curvature",
        ],
        "no element",
    ),
    # It changes only what an instrument's elements may change: names, marks, tolerances, or
    # the stop the fields fill (the stop mark and the fields).
    **dict.fromkeys(
        ["set_label", "rename_assembly", "set_back_aperture", "set_element_tolerances",
         "fit_beams_to_lens"],
        "free attributes",
    ),
    # It adds or releases the elements met on the way back, never one of an instrument.
    **dict.fromkeys(["send_light_back", "release_return_pass"], "the way back"),
    # It replaces the whole design (with its instruments), or keeps designs and parts aside.
    **dict.fromkeys(
        [
            "new_design", "new_design_from_example", "load_project", "load_zmx",
            "reimport_original_zmx", "undo", "redo", "record_undo_step", "amend_undo_step",
            "clear_undo_history", "add_named_design", "update_named_design",
            "edit_named_design", "remove_named_design", "delete_named_design",
            "choose_named_design", "replace_bench", "open_versions", "keep_bench_in_design",
            "save_user_part",
            "rename_user_part", "delete_user_part", "make_singlet_part", "make_mirror_part",
            "make_tunable_lens_part",
        ],
        "whole design or none",
    ),
    # The instrument framework itself: these are the edits that may change its elements
    # (``edits_instruments`` joins the gap media after them, as ``keeps_instruments`` does).
    # ``delete_element`` removes a cage cube whole, by ``remove_instrument``, and anything else
    # by the guarded ``_delete_one_element``.
    **dict.fromkeys(
        ["add_instrument", "set_instrument_inputs", "detach_instrument", "remove_instrument",
         "delete_element"],
        "instruments",
    ),
}  # fmt: skip


def test_every_model_method_that_can_edit_elements_is_guarded():
    """A method that edits elements must carry ``keeps_instruments`` (model_guards.py) or be listed
    in ``UNGUARDED_METHODS`` with its reason, so that none can skip the guard unnoticed."""
    unclassified = []
    for name, member in inspect.getmembers(OpticalModel):
        static = inspect.getattr_static(OpticalModel, name)
        if name.startswith("_") or isinstance(static, property) or not callable(member):
            continue
        if name.startswith("compute_"):  # an analysis: it reads the bench only
            continue
        guarded = getattr(member, "keeps_instruments", False)
        if guarded == (name in UNGUARDED_METHODS):  # neither, or both
            unclassified.append(name)
    assert unclassified == []


def test_a_refused_edit_restores_the_state_object_in_place():
    model = model_with_relay()
    held = model.state
    before = copy.deepcopy(held)
    with pytest.raises(ValueError, match="Detach"):
        model.delete_element(1)
    assert model.state is held and held == before


def test_an_evaluation_plane_inside_the_relay_keeps_its_place_in_it():
    """The Fourier plane of a relay of 50 and 100 mm (100 to 250 mm) stays its Fourier plane."""
    model = model_with_relay()
    front_z = model.state.elements[0].z
    model.set_evaluation_plane(front_z + 50.0)
    lens_behind_z = model.state.elements[2].z
    model.set_instrument_inputs(0, {"f1_mm": 10.0, "f2_mm": 10.0})
    assert model.state.evaluation_z == pytest.approx(front_z + 20.0 / 3.0)
    assert model.state.elements[2].z == pytest.approx(lens_behind_z - 130.0)


def test_only_a_live_telescope_counts_as_one():
    """The star pictures follow ``has_telescope``: a lens, a relay or a detached Newtonian is
    none."""
    from raycrafter.core import instruments
    from raycrafter.core.model import OpticalModel

    model = OpticalModel(empty=True)
    assert not instruments.has_telescope(model.state)
    model.record_undo_step()
    model.add_instrument("newtonian", {})
    model.record_undo_step()
    assert instruments.has_telescope(model.state)
    model.undo()
    assert not instruments.has_telescope(model.state)
    model.redo()
    model.detach_instrument(0)  # the Newtonian's first element
    assert not instruments.has_telescope(model.state)


def test_removing_an_instrument_joins_the_media_across_an_open_aperture():
    # The open aperture behind the relay was once left between the air in front and water
    # behind: the design said air, the trace used water.
    from raycrafter.core.materials import WATER

    model = OpticalModel(empty=True)
    model.add_instrument(RELAY)
    model.add_aperture()
    model.set_gap_medium(2, WATER)
    assert model.state.medium_behind(1) == WATER  # the aperture joins the gaps either side
    model.remove_instrument(0)
    aperture_index = len(model.state.elements) - 1
    assert model.state.medium_behind(aperture_index) == model.state.medium_behind(
        aperture_index - 1
    )


def test_a_relay_whose_focal_lengths_are_swapped_keeps_its_stop_on_the_first_lens():
    model = OpticalModel(empty=True)
    model.add_instrument("relay_4f", {"f1_mm": 100.0, "f2_mm": 200.0})
    first = model.state.elements[0]
    first.is_stop, first.label, first_id = True, "L1", first.element_id
    model.set_instrument_inputs(0, {"f1_mm": 200.0, "f2_mm": 100.0})
    first = model.state.elements[0]
    assert (first.is_stop, first.label, first.element_id) == (True, "L1", first_id)
