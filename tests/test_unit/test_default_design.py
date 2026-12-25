"""The packaged default design, which every new bench starts with (agent_docs/files.md)."""

import json

import anyio
import pytest

from raycrafter import Bench
from raycrafter.core.model import OpticalModel
from raycrafter.core.tolerance_set import ToleranceSet
from raycrafter.core.tolerances import tolerance_set_summary
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.mcp_server.server import build_server


def test_a_new_model_starts_with_the_default_design_untitled_and_unmodified():
    model = OpticalModel()
    lens = model.state.elements[0]
    assert [element.part_number for element in model.state.elements] == ["ACT508-200-A"]
    assert lens.z == pytest.approx(71.0, abs=0.01)
    assert [field.wavelength_nm for field in model.state.fields] == [488.0, 546.0, 647.0]
    assert all(field.diameter_mm == 25.0 for field in model.state.fields)
    assert model.project_path is None
    assert not model.has_unsaved_changes()
    assert not model.history.can_undo


def test_the_default_design_has_the_default_tolerances():
    """Its file holds numbers of its own: with 0.1.7's, a new window started in the wrong mount."""
    assert OpticalModel().state.tolerances == ToleranceSet()
    assert tolerance_set_summary(OpticalModel().state)["mount"] == "thorlabs_parts"


def test_each_model_has_a_design_of_its_own():
    first, second = OpticalModel(), OpticalModel()
    first.state.fields[0].diameter_mm = 5.0
    first.delete_element(0)
    assert second.state.fields[0].diameter_mm == 25.0
    assert len(second.state.elements) == 1


def test_an_empty_model_has_no_lens_and_one_default_field():
    model = OpticalModel(empty=True)
    assert model.state.elements == []
    assert len(model.state.fields) == 1
    assert not model.has_unsaved_changes()


def test_a_catalogue_without_the_default_lens_starts_empty():
    catalogue = LensCatalog([])
    assert OpticalModel(catalogue).state.elements == []


def test_the_default_bench_is_focused_as_saved_and_has_the_known_focal_lengths():
    """The ACT508-200-A of the default design: f = 200 mm (at its 647 nm selected beam), 25 mm
    beams so f/8, back focal length 190.8 mm, the image plane where Rob saved it (in focus)."""
    bench = Bench()
    summary = bench.summary()
    assert summary.effective_focal_length_mm == pytest.approx(200.13, abs=0.1)
    assert summary.back_focal_length_mm == pytest.approx(190.8, abs=0.2)
    assert summary.f_number == pytest.approx(8.0, abs=0.05)
    saved_image_z = bench.image_z_mm
    assert saved_image_z == pytest.approx(bench.elements[0].back_z_mm + 190.8, abs=0.2)
    assert bench.autofocus() == pytest.approx(saved_image_z, abs=0.2)  # saved in focus


def test_the_mcp_headless_model_starts_with_the_default_design():
    server = build_server()
    result = anyio.run(server.call_tool, "get_design", {})
    design = json.loads(result.content[0].text)
    assert [element["name"] for element in design["elements"]] == ["ACT508-200-A"]
    assert len(design["fields"]) == 3
