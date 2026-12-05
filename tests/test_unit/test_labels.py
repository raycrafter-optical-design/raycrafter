"""The user's names for elements and assemblies (#109): set, shown, saved, and no optics."""

import copy

import pytest

from raycrafter.core import key_planes, project_file, user_parts
from raycrafter.core.model import OpticalModel
from raycrafter.core.project_upgrades import UPGRADES
from raycrafter.core.state import ImportedSource
from raycrafter.report.html_report import element_html


@pytest.fixture
def model(tmp_path) -> OpticalModel:
    """Two lenses and an aperture between them; user parts go in tmp_path."""
    bench_model = OpticalModel(add_default_lens=False)
    bench_model.parts_folder = tmp_path / "parts"
    bench_model.insert_element(bench_model.make_lens("AC254-050-A", 100.0))
    bench_model.insert_element(bench_model.make_lens("AC254-100-A", 200.0))
    bench_model.state.image_z = 400.0
    return bench_model


def test_a_label_replaces_the_usual_name_and_a_blank_one_restores_it(model):
    model.set_label(0, "  Scan lens ")
    lens = model.state.elements[0]
    assert lens.label == "Scan lens" and lens.name == "Scan lens"
    assert lens.part_number == "AC254-050-A"  # the part is still known
    model.set_label(0, "")
    assert lens.name == "AC254-050-A"


def test_a_replaced_lens_keeps_its_name_and_a_deleted_one_takes_it_away(model):
    model.set_label(0, "Scan lens")
    model.replace_lens(0, model.make_lens("AC254-075-A", 0.0))
    assert model.state.elements[0].part_number == "AC254-075-A"
    assert model.state.elements[0].name == "Scan lens"
    model.delete_element(0)
    assert all(element.label != "Scan lens" for element in model.state.elements)


def test_an_aperture_and_a_mirror_take_labels_too(model):
    aperture = model.add_aperture(5.0)
    mirror = model.add_mirror()
    index_of = {id(element): index for index, element in enumerate(model.state.elements)}
    model.set_label(index_of[id(aperture)], "Field iris")
    model.set_label(index_of[id(mirror)], "Periscope")
    assert aperture.name == "Field iris" and mirror.name == "Periscope"
    model.set_label(index_of[id(aperture)], "")
    assert aperture.name == "Aperture Ø5 mm"


def test_there_is_no_label_for_an_element_that_is_not_there(model):
    with pytest.raises(ValueError, match="no element 7"):
        model.set_label(7, "Scan lens")


def test_focal_points_are_named_after_the_label(model):
    model.set_label(0, "Scan lens")
    owners = {plane.owner for plane in key_planes.all_focal_planes(model.state)}
    assert "Scan lens" in owners and "AC254-050-A" not in owners


def test_an_assembly_is_renamed_and_a_blank_name_gives_its_usual_one(model):
    model.set_gap_locked(0, True)
    assembly_id = model.make_assembly(0, 1)
    model.rename_assembly(1, " Tube lens ")
    assert model.assembly_name(0) == "Tube lens"
    model.rename_assembly(0, "")
    assert model.assembly_name(0) == f"Assembly {assembly_id}"


def test_renaming_a_lens_in_no_assembly_is_refused(model):
    with pytest.raises(ValueError, match="in no assembly"):
        model.rename_assembly(0, "Tube lens")


def test_labels_are_saved_and_opened_with_the_project(model, tmp_path):
    model.set_label(0, "Scan lens")
    model.set_label(1, "Tube lens")
    file_path = model.save_project(tmp_path / "named.raycrafter")
    opened = project_file.load_project(file_path)
    assert [element.label for element in opened.elements] == ["Scan lens", "Tube lens"]


def test_a_version_20_file_opens_with_no_labels_but_the_mirrors(model):
    model.add_mirror(label="Periscope")
    data = project_file.project_to_dict(model.state)
    for element in data["elements"]:  # as version 20 wrote them: only mirrors had a label
        if element["type"] != "fold_mirror":
            del element["label"]
    data["format_version"] = 20
    upgraded = UPGRADES[20](copy.deepcopy(data))
    upgraded["format_version"] = 21
    state = project_file.project_from_dict(upgraded)
    assert [element.label for element in state.elements] == ["", "", "Periscope"]


def test_a_user_part_keeps_its_labels(model):
    model.set_label(0, "Scan lens")
    model.save_user_part(0, "Labelled singlet")
    (part,) = model.user_parts()
    assert part.elements[0].label == "Scan lens"
    assert user_parts.FORMAT_VERSION >= 9  # labels came in version 9


def test_names_are_not_changes_to_the_optics_of_an_imported_design(model):
    model.set_gap_locked(0, True)
    model.make_assembly(0, 1)
    imported = copy.deepcopy(model.state)
    model.state.imported_from = ImportedSource(
        file_format="zmx",
        file_name="made_up.zmx",
        content_base64="",
        sha256="0" * 64,
        imported_by="test",
        imported_design=imported,
    )
    model.set_label(0, "Scan lens")
    model.rename_assembly(0, "Tube lens")
    assert model.state.modified_since_import() is False


def test_the_report_gives_a_name_and_then_the_part(model):
    model.set_label(0, "Scan lens")
    assert element_html(model.state.elements[0]) == "Scan lens (AC254-050-A)"
    assert element_html(model.state.elements[1]) == "AC254-100-A"
