"""The design's fast axis (#451 stage 4): the scanner sweeps and plots against scan angle turn.
It is the user's choice, else the first rule that applies of ``scanners.automatic_fast_number``;
scanners are named by their element names."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel, assemblies, scanners
from raycrafter.core.field_sweep import _grid_lights
from raycrafter.core.fields import chief_ray_angle_deg, swung_to_angle
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.zmx_export import save_zmx
from raycrafter.core.zmx_import import load_zmx

from .test_zmx_scanner import xy_pair

MODEL = OpticalModel(empty=True)


def bench_of(*parts: str) -> OpticalModel:
    """A model with these catalogue scanners one behind the other."""
    model = OpticalModel(empty=True)
    for part in parts:
        model.add_scanner(part)
    return model


def fast_name(model: OpticalModel) -> str:
    return scanners.fast_mirror(model.state).name


# ---------------------------------------------------------------- the automatic rules


def test_a_resonant_scanner_is_fast_wherever_it_is():  # rule a
    model = bench_of("QS10X-AG", "CRS 8 kHz")
    assert scanners.fast_number(model.state) == 1
    assert fast_name(model) == "CRS 8 kHz"


def test_the_first_resonant_scanner_wins():  # rule a
    assert fast_name(bench_of("CRS 8 kHz", "CRS 4 kHz")) == "CRS 8 kHz"


def test_the_first_mirror_of_a_close_coupled_pair_is_fast():  # rule b
    model = bench_of("GVS002")
    assert fast_name(model) == "GVS002 fast"
    # also against a much smaller single galvo behind it, which rule c would pick
    model.add_scanner("QG4X-AG")
    assert fast_name(model) == "GVS002 fast"
    # but a resonant scanner is still first (rule a)
    model.add_scanner("CRS 4 kHz")
    assert fast_name(model) == "CRS 4 kHz"


def test_a_much_smaller_galvo_is_fast_whichever_comes_first():  # rule c
    smaller_first = bench_of("QG4X-AG", "QS10Y-AG")
    assert fast_name(smaller_first) == "QG4X-AG"
    smaller_second = bench_of("QS10Y-AG", "QG4X-AG")
    assert fast_name(smaller_second) == "QG4X-AG"
    assert scanners.fast_number(smaller_second.state) == 1
    assert scanners.slow_number(smaller_second.state) == 0


def test_equal_scanners_make_the_first_fast():  # rule d
    model = bench_of("QS7X-AG", "QS7X-AG")
    assert scanners.fast_number(model.state) == 0
    assert scanners.slow_number(model.state) == 1
    # a little smaller is not much smaller
    first, second = scanners.scanning_mirrors(model.state)
    assert scanners.face_area_mm2(first) == pytest.approx(scanners.face_area_mm2(second))
    assert bench_of("QS7X-AG").state.fast_scanner_id is None
    assert scanners.slow_number(bench_of("QS7X-AG").state) is None


def test_plain_scanning_mirrors_are_compared_by_their_face_area():  # rules c and d
    model = OpticalModel(empty=True)
    model.add_mirror(diameter_mm=30.0)
    model.add_mirror(diameter_mm=10.0)
    model.set_mirror_scan(0, True)
    model.set_mirror_scan(1, True)
    assert scanners.fast_number(model.state) == 1  # 10 mm against 30 mm
    model.set_mirror(1, diameter_mm=26.0)  # (26/30)^2 = 0.75 <= 0.8: still much smaller
    assert scanners.fast_number(model.state) == 1
    model.set_mirror(1, diameter_mm=28.0)  # (28/30)^2 = 0.87: not much smaller
    assert scanners.fast_number(model.state) == 0


# ---------------------------------------------------------------- what the choice turns


def test_a_sweep_turns_the_fast_scanner_when_it_is_second_on_the_path():
    state = bench_of("QS10Y-AG", "QG4X-AG").state
    mirrors = scanners.scanning_mirrors(state)
    light = next(each for each in state.fields if each.scan_angles_deg == (0.0, 0.0))

    swung = swung_to_angle(state, light, 3.0)
    assert swung.scan_angles_deg == (0.0, 3.0)  # the second mirror turned, the first at rest
    assert chief_ray_angle_deg(state, swung) == 3.0
    assert scanners.sweep_direction(state, swung) == scanners.scan_direction(mirrors[1])
    assert scanners.with_slow_angle(state, swung, -2.0).scan_angles_deg == (-2.0, 3.0)

    # A two-dimensional scan: the fast scanner's angle is y (rows), the slow one's x (columns).
    lights = _grid_lights(state, light, np.array([-1.0, 1.0]))
    assert [each.scan_angles_deg for each in lights] == [
        (-1.0, -1.0),
        (1.0, -1.0),
        (-1.0, 1.0),
        (1.0, 1.0),
    ]


def test_one_scanner_has_no_slow_one():
    model = bench_of("GVS001")
    with pytest.raises(ValueError, match="no slow scanner"):
        scanners.with_slow_angle(model.state, model.state.fields[0], 1.0)


# ---------------------------------------------------------------- the user's choice


def test_the_user_can_choose_the_fast_scanner_and_go_back_to_automatic():
    model = bench_of("QG4X-AG", "QS10Y-AG")
    assert scanners.fast_number(model.state) == 0
    model.set_fast_scanner(1)
    assert scanners.fast_number(model.state) == 1
    assert scanners.slow_number(model.state) == 0
    model.set_fast_scanner(None)
    assert model.state.fast_scanner_id is None
    assert scanners.fast_number(model.state) == 0
    plain = OpticalModel(empty=True)
    plain.add_mirror()
    with pytest.raises(ValueError, match="not a scanning mirror"):
        plain.set_fast_scanner(0)
    with pytest.raises(ValueError, match="no element"):
        model.set_fast_scanner(9)


def test_the_choice_follows_its_mirror_when_the_indices_change():
    model = bench_of("QS7X-AG", "QS7X-AG")
    model.add_mirror()  # a plain mirror, last
    model.set_fast_scanner(1)
    model.delete_element(2)
    assert scanners.fast_number(model.state) == 1
    model.delete_element(0)  # the first scanner goes: the chosen one is now the only one
    assert scanners.fast_number(model.state) == 0


def test_a_choice_whose_mirror_is_gone_or_stopped_scanning_is_automatic_again():
    model = OpticalModel(empty=True)
    model.add_mirror(diameter_mm=10.0)
    model.add_mirror(diameter_mm=30.0)
    for number in range(2):
        model.set_mirror_scan(number, True)
    assert scanners.fast_number(model.state) == 0  # the smaller
    model.set_fast_scanner(1)
    assert scanners.fast_number(model.state) == 1
    model.set_mirror_scan(1, False)
    assert scanners.fast_number(model.state) == 0
    model.set_mirror_scan(1, True)  # scans again: the choice (the same mirror) holds
    assert scanners.fast_number(model.state) == 1
    model.delete_element(1)
    assert scanners.fast_number(model.state) == 0


def test_the_choice_is_undone_and_redone():
    model = bench_of("QG4X-AG", "QS10Y-AG")
    model.record_undo_step()
    model.set_fast_scanner(1)
    model.record_undo_step()
    model.undo()
    assert scanners.fast_number(model.state) == 0
    model.redo()
    assert scanners.fast_number(model.state) == 1


def test_the_choice_is_saved_in_the_project_file():
    model = bench_of("QG4X-AG", "QS10Y-AG")
    model.set_fast_scanner(1)
    data = project_to_dict(model.state)
    assert data["fast_scanner"] == 1
    loaded = project_from_dict(data)
    assert scanners.fast_number(loaded) == 1
    model.set_fast_scanner(None)
    assert project_from_dict(project_to_dict(model.state)).fast_scanner_id is None


def test_a_file_without_the_key_is_automatic():
    data = project_to_dict(bench_of("QS10Y-AG", "QG4X-AG").state)
    del data["fast_scanner"]
    assert scanners.fast_number(project_from_dict(data)) == 1  # the smaller one


# ---------------------------------------------------------------- names and files


def test_pair_mirrors_and_singles_are_named_by_part():
    model = bench_of("GVS002", "QS7X-AG")
    assert [element.name for element in model.state.elements] == [
        "GVS002 fast",
        "GVS002 slow",
        "QS7X-AG",
    ]
    assemblies.split_assembly(model.state, 0)
    scanners.sync_fields(model.state)
    assert [element.name for element in model.state.elements][:2] == ["GVS002 fast", "GVS002 slow"]


def test_the_field_list_and_legends_name_the_scanners_by_element_name():
    from raycrafter.gui.field_editor_display import _list_name  # needs no window

    state = bench_of("QS10Y-AG", "QG4X-AG").state
    names = [_list_name(state, number) for number in range(len(state.fields))]
    assert any(name.endswith("scan QS10Y-AG -5°, QG4X-AG 5°") for name in names)


def test_get_design_names_the_fast_scanner_and_each_scanners_part_and_cap():
    model = bench_of("QS10Y-AG", "QG4X-AG")
    design = DesignTools(model).get_design()
    assert design["fast_scanner"] == "QG4X-AG"
    scans = [element["scan"] for element in design["elements"] if element.get("scan")]
    assert [scan["part"]["part_number"] for scan in scans] == ["QS10Y-AG", "QG4X-AG"]
    assert all(scan["angle_limit_deg"] > 0.0 for scan in scans)
    assert "role" not in scans[0]
    assert DesignTools(OpticalModel(empty=True)).get_design()["fast_scanner"] is None


def test_a_plain_scanner_has_no_part_and_no_cap():
    model = OpticalModel(empty=True)
    model.add_mirror()
    model.set_mirror_scan(0, True, max_angle_deg=4.0)
    scan = DesignTools(model).get_design()["elements"][0]["scan"]
    assert (scan["part"], scan["angle_limit_deg"]) == (None, None)


def test_zmx_comments_name_the_scanner_and_mark_the_fast_axis(tmp_path: Path):
    state = xy_pair()  # two plain scanners (a catalogue pair's polygon mirrors have no ZMX)
    first, second = scanners.scanning_mirrors(state)
    first.label, second.label = "Galvo A", "Galvo B"
    state.fast_scanner_id = second.element_id
    path = tmp_path / "pair.zmx"
    save_zmx(state, str(path))
    text = path.read_text(encoding="ascii")
    assert "COMM RayCrafter scanner Galvo A\n" in text
    assert "COMM RayCrafter scanner Galvo B (fast axis)\n" in text


def test_a_zmx_round_trip_resolves_the_fast_scanner_by_the_rules(tmp_path: Path):
    state = xy_pair()  # two equal plain mirrors: rule d, the first
    path = tmp_path / "pair.zmx"
    save_zmx(state, str(path))
    loaded = load_zmx(str(path), MODEL.catalog)
    assert scanners.fast_number(loaded.state) == scanners.fast_number(state) == 0
    assert loaded.state.fast_scanner_id is None  # no choice is stored in a ZMX file
    assert any("the fast axis" in note for note in loaded.notes)
