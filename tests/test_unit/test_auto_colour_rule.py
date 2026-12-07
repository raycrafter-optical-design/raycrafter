"""The automatic colour rule (#284, ``field_colours.update_automatic_rule``)."""

import json
from pathlib import Path

import pytest

from raycrafter import palette
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.core.examples import EXAMPLES
from raycrafter.core.field_colours import field_colours
from raycrafter.core.project_file import project_from_dict, project_to_dict
from raycrafter.core.state import ColourRule
from tests.act508 import act508_bench, act508_model

TWINKLE_SCAN_LENS = Path(__file__).parents[1] / "data" / "zemax" / "twinkle_scan_lens.zmx"


@pytest.fixture
def model() -> OpticalModel:
    return act508_model()


def add_beam(model: OpticalModel, **values: float) -> None:
    """Add a field and set its values, as the window does."""
    model.add_field()
    for attribute, value in values.items():
        model.set_field_value(model.state.selected_field_index, attribute, value)


def rule_and_automatic(model: OpticalModel) -> tuple[ColourRule, bool]:
    return model.state.colour_rule, model.state.colour_rule_automatic


def test_a_new_design_is_automatic_and_coloured_by_wavelength(model):
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)


def test_a_second_angle_with_one_wavelength_colours_by_angle(model):
    model.add_field()  # a copy: still one angle
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)
    model.set_field_value(1, "angle_deg", 3.0)
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)
    assert len(set(field_colours(model.state))) == 2


def test_it_goes_back_to_wavelength_when_the_angles_are_the_same_again(model):
    add_beam(model, angle_deg=3.0)
    model.set_field_value(1, "angle_deg", 0.0)
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)
    add_beam(model, angle_deg=2.0)
    model.remove_fields([2])
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)


def test_a_second_wavelength_with_one_angle_colours_by_wavelength(model):
    add_beam(model, wavelength_nm=650.0)
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)
    assert field_colours(model.state) == [
        palette.wavelength_colour(555.0),
        palette.wavelength_colour(650.0),
    ]


def test_object_points_are_coloured_by_position(model):
    model.set_finite_object(True)
    model.add_field()
    model.set_field_value(1, "height_y_mm", 2.0)
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)


def test_adding_a_wavelength_to_several_angles_colours_by_wavelength_for_good(model):
    """Rob (#284): "If the user starts to add wavelengths then it should switch to colour
    coding by wavelength. Once both wavelength and angle are on the bench the software no
    longer switches automatically." """
    add_beam(model, angle_deg=3.0)  # by angle
    add_beam(model, wavelength_nm=650.0)  # now both vary
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)

    model.set_field_value(2, "wavelength_nm", 555.0)  # one wavelength, several angles again
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)  # no longer follows


def test_adding_an_angle_to_several_wavelengths_stays_by_wavelength(model):
    add_beam(model, wavelength_nm=650.0)  # by wavelength
    add_beam(model, angle_deg=3.0)
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)


@pytest.mark.parametrize(
    "values",
    [{"angle_deg": 2.0, "wavelength_nm": 486.0}, {"wavelength_nm": 486.0, "angle_deg": 2.0}],
)
def test_a_new_field_with_both_values_colours_by_wavelength_whatever_their_order(values):
    bench = act508_bench()
    bench.add_field(**values)
    assert (bench.colour_rule, bench.colour_rule_automatic) == ("wavelength", False)


def test_the_scan_mirrors_angles_count(model):
    model.set_scan_mirror(True, max_scan_angle_deg=3.0, angle_count=3)
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)
    model.set_field_value(0, "wavelength_nm", 650.0)  # a wavelength under a mirror: at every angle
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)


def test_choosing_a_rule_or_a_colour_turns_it_off(model):
    model.set_colour_rule("wavelength")
    assert not model.state.colour_rule_automatic
    model.add_field()
    model.set_field_value(1, "angle_deg", 3.0)
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)  # no longer follows

    model.set_colour_rule("auto")
    model.set_field_colour(0, "#123456")
    assert rule_and_automatic(model) == (ColourRule.CUSTOM, False)


def test_auto_turns_it_back_on_and_applies_it_now(model):
    add_beam(model, angle_deg=3.0)
    model.set_colour_rule("wavelength")
    model.set_colour_rule("auto")
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)


def test_auto_with_both_varying_latches_off_again_by_wavelength(model):
    add_beam(model, angle_deg=3.0)
    add_beam(model, wavelength_nm=650.0)
    model.set_colour_rule("angle")
    model.set_colour_rule("auto")
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)


def test_a_bad_rule_is_refused_and_names_auto(model):
    with pytest.raises(ValueError, match="auto"):
        model.set_colour_rule("rainbow")


def test_it_follows_undo_and_redo(model):
    model.clear_undo_history()
    model.add_field()
    model.record_undo_step()
    model.set_field_value(1, "angle_deg", 3.0)
    model.record_undo_step()
    assert model.state.colour_rule == ColourRule.ANGLE
    model.set_colour_rule("wavelength")
    model.record_undo_step()
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)

    model.undo()
    assert rule_and_automatic(model) == (ColourRule.ANGLE, True)
    model.undo()
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, True)
    model.redo()
    model.redo()
    assert rule_and_automatic(model) == (ColourRule.WAVELENGTH, False)


def test_the_flag_is_saved_in_a_project(model, tmp_path):
    add_beam(model, angle_deg=3.0)
    path = model.save_project(tmp_path / "bench.raycrafter")
    assert json.loads(path.read_text())["colour_rule_automatic"] is True
    model.set_colour_rule("angle")
    model.save_project(path)
    other = act508_model()
    other.load_project(path)
    assert rule_and_automatic(other) == (ColourRule.ANGLE, False)


def test_an_older_project_keeps_its_rule_and_does_not_switch(model):
    add_beam(model, angle_deg=3.0)
    data = project_to_dict(model.state)
    data["format_version"] = 28
    del data["colour_rule_automatic"]
    data["colour_rule"] = "wavelength"
    loaded = project_from_dict(data)
    assert (loaded.colour_rule, loaded.colour_rule_automatic) == (ColourRule.WAVELENGTH, False)
    model.state = loaded
    model.set_field_value(1, "angle_deg", 5.0)
    assert model.state.colour_rule == ColourRule.WAVELENGTH


@pytest.mark.parametrize(
    ("name", "automatic"),
    [
        ("twinkle_scan_lens", True),  # one wavelength, many angles
        ("achromat", True),  # one of each
        ("US05917663-2_patent_lens", False),  # three wavelengths and several angles
    ],
)
def test_an_imported_design_starts_automatic_and_is_evaluated(name, automatic):
    model = act508_model()
    model.load_zmx(str(TWINKLE_SCAN_LENS.with_name(f"{name}.zmx")))
    state = model.state
    assert state.colour_rule_automatic == automatic
    assert state.colour_rule == (ColourRule.WAVELENGTH if name == "achromat" else ColourRule.ANGLE)
    assert state.imported_from.imported_design.colour_rule_automatic == automatic
    assert state.modified_since_import() is False


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_every_example_keeps_the_rule_it_was_made_with(name):
    model = act508_model()
    model.new_design_from_example(name)
    assert model.state.colour_rule == EXAMPLES[name]().colour_rule


def test_an_example_that_chooses_its_colours_keeps_them():
    model = act508_model()
    model.new_design_from_example("Galilean telescope")
    assert model.state.colour_rule == ColourRule.CUSTOM
    assert not model.state.colour_rule_automatic


def test_the_scripting_interface_and_agent_tools():
    bench = act508_bench()
    assert bench.colour_rule_automatic and bench.colour_rule == "wavelength"
    bench.add_field(angle_deg=3.0)
    assert bench.colour_rule == "angle" and bench.colour_rule_automatic
    bench.set_colour_rule("wavelength")
    assert not bench.colour_rule_automatic
    bench.set_colour_rule("auto")
    assert bench.colour_rule == "angle" and bench.colour_rule_automatic

    tools = DesignTools(act508_model())
    assert tools.get_design()["colour_rule_automatic"] is True
    tools.add_field()
    design = tools.set_field(1, angle_deg=2.0)
    assert (design["colour_rule"], design["colour_rule_automatic"]) == ("angle", True)
    design = tools.set_colour_rule("offset")
    assert design["colour_rule_automatic"] is False
    assert tools.set_colour_rule("auto")["colour_rule"] == "angle"
