"""Re-import Original ZMX: rebuild a design from the file embedded in it (#61)."""

from dataclasses import replace

import pytest

from raycrafter.core.lens_coating import MGF2, make_coating
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict


@pytest.fixture
def imported_model(tmp_path) -> OpticalModel:
    """A design that went through a ZMX export and Import ZMX, so it carries its source."""
    model = OpticalModel()
    model.add_lens("AC254-050-A")
    zmx_path = tmp_path / "design.zmx"
    model.save_zmx(str(zmx_path))
    model.load_zmx(str(zmx_path))
    return model


def as_dict_without_import_record(model: OpticalModel) -> dict:
    """The design's data, leaving out the record of the import and the elements' random ids."""
    data = state_to_dict(replace(model.state, imported_from=None))
    for element in data["elements"]:
        del element["element_id"]
    return data


def test_reimporting_an_unmodified_design_gives_the_same_bench(imported_model):
    before = as_dict_without_import_record(imported_model)
    source_before = imported_model.state.imported_from

    notes = imported_model.reimport_original_zmx()

    assert as_dict_without_import_record(imported_model) == before
    source = imported_model.state.imported_from
    assert (source.file_name, source.sha256) == (source_before.file_name, source_before.sha256)
    assert imported_model.state.modified_since_import() is False
    assert notes == list(source.notes)
    assert imported_model.project_path is None and not imported_model.has_unsaved_changes()


def test_reimporting_replaces_only_the_bench_and_can_be_undone(imported_model, tmp_path):
    imported_model.add_named_design("kept")
    imported_model.add_lens("AC254-100-A")
    project_path = tmp_path / "design.raycrafter"
    imported_model.save_project(project_path)
    modified = state_to_dict(imported_model.state)
    assert not imported_model.has_unsaved_changes()

    imported_model.reimport_original_zmx(discard_changes=True)

    assert imported_model.project_path == project_path
    assert [design.name for design in imported_model.named_designs] == ["kept"]
    assert len(imported_model.state.elements) == 2
    assert imported_model.has_unsaved_changes()

    assert imported_model.undo()
    assert len(imported_model.state.elements) == 3
    assert state_to_dict(imported_model.state) == modified


def test_a_file_name_with_no_last_component_still_reimports(imported_model):
    source = imported_model.state.imported_from
    imported_model.state.imported_from = replace(source, file_name="/")
    imported_model.reimport_original_zmx()
    assert imported_model.state.imported_from.file_name == "original.zmx"


def test_a_modified_design_is_refused_unless_the_changes_may_be_discarded(imported_model):
    imported_model.add_lens("AC254-100-A")
    assert imported_model.state.modified_since_import()

    with pytest.raises(ValueError, match="discard_changes"):
        imported_model.reimport_original_zmx()
    assert len(imported_model.state.elements) == 3  # untouched

    imported_model.reimport_original_zmx(discard_changes=True)
    assert len(imported_model.state.elements) == 2
    assert imported_model.state.modified_since_import() is False


def give_first_lens_a_coating(model: OpticalModel) -> None:
    """Coat the first lens with MgF2, as the user would a lens the catalogue does not know.

    Set on the state directly: the imported doublet is matched to the catalogue, which gives
    its coating, so ``set_lens_coating`` would refuse it.
    """
    lens = model.state.elements[0]
    model.state.elements[0] = replace(lens, coating=make_coating(MGF2))


@pytest.mark.parametrize(
    "edit",
    [
        lambda model: give_first_lens_a_coating(model),
        lambda model: model.set_label(0, "Objective"),
    ],
    ids=["coating", "label"],
)
def test_an_edit_that_changes_no_optics_is_still_protected(imported_model, edit):
    # #544: coatings and names are left out of modified_since_import, as they change no
    # optics, but a re-import would still lose them.
    edit(imported_model)
    assert imported_model.state.modified_since_import() is False
    assert imported_model.reimport_would_lose_edits()

    with pytest.raises(ValueError, match="discard_changes"):
        imported_model.reimport_original_zmx()

    imported_model.reimport_original_zmx(discard_changes=True)
    assert not imported_model.reimport_would_lose_edits()


def test_choosing_a_field_or_the_ray_count_is_not_an_edit_to_protect(imported_model):
    imported_model.state.rays_per_field += 4
    assert not imported_model.reimport_would_lose_edits()
    imported_model.reimport_original_zmx()


def test_a_design_that_was_not_imported_is_refused():
    model = OpticalModel()
    assert not model.can_reimport_original_zmx()
    with pytest.raises(ValueError, match="not imported from a Zemax file"):
        model.reimport_original_zmx(discard_changes=True)


def test_only_a_zmx_original_can_be_reimported(imported_model):
    source = imported_model.state.imported_from
    imported_model.state.imported_from = replace(source, file_format="step")
    assert not imported_model.can_reimport_original_zmx()
    with pytest.raises(ValueError, match="not a Zemax file"):
        imported_model.reimport_original_zmx(discard_changes=True)
