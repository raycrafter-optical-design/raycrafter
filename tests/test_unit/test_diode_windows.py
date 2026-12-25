"""Laser-diode windows of collimating aspheres: the lens and its window, placed as one part (#144)."""

import math

import pytest

from raycrafter.api import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import diode_windows, placement
from raycrafter.core.model import OpticalModel
from raycrafter.core.prescription import LensSurface
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.zmx_import import load_zmx

BEHIND = "A110"  # Thorlabs: the window 2.456 mm behind the lens, 0.275 mm of BK7
IN_FRONT = "68105"  # Edmund: the window first, 36.9 mm in front of the lens


def placed(part_number: str) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.add_lens(part_number)
    return model


def test_the_vendors_diode_windows_are_found_and_nothing_else():
    catalog = OpticalModel(empty=True).catalog
    vendors = [
        entry.vendor
        for entry in catalog.values()
        if not entry.is_mirror and entry.zmx_text and diode_windows.diode_window(entry)
    ]
    assert (vendors.count("Thorlabs"), vendors.count("Edmund Optics")) == (192, 153)
    assert len(vendors) == 345  # none of vendor "Other": their cover glasses are their own
    assert diode_windows.diode_window(catalog.find("LA1509-A")) is None


def test_a_plate_is_a_window_only_if_thin_and_beside_a_lens():
    lens = [LensSurface(5.0, 3.0, "N-BK7"), LensSurface(math.inf, 2.0, "air")]
    window = [LensSurface(math.inf, 0.25, "BK7"), LensSurface(math.inf, 1.0, "air")]
    found = diode_windows.split_diode_window(lens + window)
    assert (found.spec.material, found.spec.thickness_mm, found.gap_mm) == ("BK7", 0.25, 2.0)
    assert not found.in_front and found.lens_surfaces == lens

    thick = [LensSurface(math.inf, 3.0, "BK7"), LensSurface(math.inf, 1.0, "air")]
    assert diode_windows.split_diode_window(lens + thick) is None
    two_plates = [LensSurface(math.inf, 1.0, "BK7"), LensSurface(math.inf, 2.0, "air")]
    assert diode_windows.split_diode_window(two_plates + window) is None


def test_the_lens_and_its_window_go_on_as_a_locked_assembly_named_after_it():
    model = placed(BEHIND)
    lens, window = model.state.elements
    assert lens.part_number == BEHIND and len(lens.surfaces) == 2
    assert window.window.material == "BK7" and window.window.thickness_mm == 0.275
    assert window.z - lens.back_z == pytest.approx(2.456044241832)
    assert lens.assembly_id == window.assembly_id is not None and lens.locked_to_next
    assert model.state.assembly_names[lens.assembly_id] == BEHIND

    front_window, front_lens = placed(IN_FRONT).state.elements
    assert front_window.window is not None and front_lens.part_number == IN_FRONT
    assert front_lens.z - front_window.back_z == pytest.approx(36.91899519272)


def test_scripts_and_agents_are_given_the_lens():
    tools = DesignTools(OpticalModel(empty=True))
    assert tools.add_lens(IN_FRONT)["new_element_index"] == 1
    assert tools.insert_lens(BEHIND, 10.0)["new_element_index"] == 0
    bench = Bench(empty=True)
    assert bench.add_lens(BEHIND).part_number == BEHIND


def test_a_replacement_or_preview_is_the_lens_alone():
    model = OpticalModel(empty=True)
    assert [s.is_flat for s in model.make_lens(BEHIND).surfaces] == [False, False]
    elements, name = model.make_catalogue_part(BEHIND)
    assert len(elements) == 2 and name == BEHIND


@pytest.mark.parametrize("part_number", [BEHIND, IN_FRONT, "68117", "354340"])
def test_the_part_traces_as_its_vendor_s_whole_file(part_number):
    """Split or not, the same surfaces at the same places: the same focus and spot."""
    results = []
    for split in (False, True):
        bench = Bench(empty=True)
        model = bench._tools.model
        if split:
            model.insert_lens(part_number, 100.0)
        else:
            whole = placement._lens_from_file(model.catalog.find(part_number), 100.0)
            placement.insert_elements(model.state, [whole])
        bench.set_field(0, diameter_mm=2.0, wavelength_nm=780.0)
        bench.autofocus()
        results.append((bench.image_z_mm, bench.spots()[0].rms_radius))
    assert results[1] == pytest.approx(results[0], rel=1e-9, abs=1e-12)


def test_only_the_diode_windows_glasses_are_kept_beyond_those_offered():
    with pytest.raises(ValueError, match="not a window material"):
        OpticalModel.make_window(material="WATER")


def test_its_window_can_be_edited_in_its_maker_s_glass():
    model = placed(BEHIND)
    model.set_window(1, thickness_mm=0.3)
    assert model.state.elements[1].window.material == "BK7"
    assert model.state.elements[1].window.thickness_mm == 0.3


@pytest.mark.parametrize("part_number", [BEHIND, IN_FRONT, "68117", "N414-A"])  # N414: symmetric
@pytest.mark.parametrize("turned", [False, True])
def test_an_exported_part_loads_back_as_the_part_and_its_window(tmp_path, part_number, turned):
    model = placed(part_number)
    if turned:
        model.flip_assembly(0)
    zmx_path = tmp_path / "part.zmx"
    model.save_zmx(str(zmx_path))

    imported = load_zmx(str(zmx_path), model.catalog)

    state = imported.state
    assert [e.name for e in state.elements] == [e.name for e in model.state.elements]
    assert [e.z for e in state.elements] == pytest.approx([e.z for e in model.state.elements])
    assert len({e.assembly_id for e in state.elements}) == 1
    assert list(state.assembly_names.values()) == [part_number]
    assert not any("not in the catalogue" in note for note in imported.notes)


def test_a_project_keeps_the_part_and_its_window():
    model = placed(BEHIND)
    reopened = project_from_dict(project_to_dict(model.state))
    assert [e.name for e in reopened.elements] == [e.name for e in model.state.elements]
    assert reopened.elements[1].window == model.state.elements[1].window
    assert reopened.assembly_names == {reopened.elements[0].assembly_id: BEHIND}
