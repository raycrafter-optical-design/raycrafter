"""Tests of how fields are coloured (``raycrafter.core.field_colours``)."""

import json

import pytest

from raycrafter import palette
from raycrafter.core import OpticalModel
from raycrafter.core.examples import basic_microscope
from raycrafter.core.field_colours import field_colours
from raycrafter.core.project_file import ProjectFileError, project_from_dict, project_to_dict
from raycrafter.core.state import BeamField, ColourRule, state_from_dict, state_to_dict

BLUE, GREEN, RED = palette.FIELD_COLOURS[:3]


@pytest.fixture
def model() -> OpticalModel:
    """Three beams: two angles, three offsets and two wavelengths."""
    bench = OpticalModel()
    bench.state.fields = [
        BeamField(angle_deg=2.0, offset_mm=0.0, wavelength_nm=486.0),
        BeamField(angle_deg=0.0, offset_mm=1.0, wavelength_nm=656.0),
        BeamField(angle_deg=2.0, offset_mm=2.0, wavelength_nm=656.0),
    ]
    return bench


def test_fields_are_coloured_by_wavelength_by_default(model):
    blue_light, red_light = palette.wavelength_colour(486.0), palette.wavelength_colour(656.0)
    assert field_colours(model.state) == [blue_light, red_light, red_light]


def test_equal_angles_share_a_colour_given_in_the_order_they_appear(model):
    model.set_colour_rule("angle")
    assert field_colours(model.state) == [BLUE, GREEN, BLUE]

    model.state.fields[0].angle_deg = -3.0  # the colours follow the values
    assert field_colours(model.state) == [BLUE, GREEN, RED]


def test_fields_can_be_coloured_by_offset(model):
    model.set_colour_rule("offset")
    assert field_colours(model.state) == [BLUE, GREEN, RED]


def test_a_new_field_is_coloured_by_the_rule(model):
    model.set_colour_rule("angle")
    model.select_field(1)
    model.add_field()  # a copy of the 0 degree beam
    assert field_colours(model.state)[-1] == GREEN


def test_choosing_my_choice_keeps_the_colours_shown(model):
    model.set_colour_rule("angle")
    model.set_colour_rule("custom")
    model.state.fields[1].angle_deg = 2.0  # no longer recolours anything
    assert field_colours(model.state) == [BLUE, GREEN, BLUE]


def test_choosing_one_colour_keeps_all_the_others(model):
    model.set_colour_rule("angle")
    model.set_field_colour(2, "#123456")
    assert model.state.colour_rule == ColourRule.CUSTOM
    assert field_colours(model.state) == [BLUE, GREEN, "#123456"]


def test_choosing_a_rule_again_discards_the_chosen_colours_and_undo_brings_them_back(model):
    model.set_field_colour(0, "#123456")
    model.clear_undo_history()
    model.set_colour_rule("wavelength")
    model.record_undo_step()
    assert all(light.colour is None for light in model.state.fields)
    assert model.undo() and field_colours(model.state)[0] == "#123456"


def test_asking_for_the_wavelength_colour_while_coloured_by_wavelength_changes_nothing(model):
    model.set_field_colour(0, None)
    assert model.state.colour_rule == ColourRule.WAVELENGTH


@pytest.mark.parametrize("rule", ["colour", "", "Angle"])
def test_an_unknown_rule_is_refused(model, rule):
    with pytest.raises(ValueError, match="colour rule must be one of"):
        model.set_colour_rule(rule)


def test_a_badly_written_colour_is_refused_without_changing_the_rule(model):
    with pytest.raises(ValueError, match="#ff8800"):
        model.set_field_colour(0, "red")
    assert model.state.colour_rule == ColourRule.WAVELENGTH


def test_object_points_are_coloured_by_position_and_cannot_be_coloured_by_offset(model):
    model.set_colour_rule("offset")
    model.set_finite_object(True)
    assert model.state.colour_rule == ColourRule.WAVELENGTH
    with pytest.raises(ValueError, match="no offset"):
        model.set_colour_rule("offset")

    model.set_colour_rule("angle")
    model.state.fields[2].height_x_mm = 1.0  # a different position at the same height
    assert len(set(field_colours(model.state))) == 3


def test_the_example_microscope_tells_its_points_apart():
    assert field_colours(basic_microscope()) == [BLUE, GREEN]


def test_the_rule_is_saved_and_crosses_the_agent_link(model):
    model.set_colour_rule("angle")
    assert project_from_dict(project_to_dict(model.state)).colour_rule == ColourRule.ANGLE
    copied = state_from_dict(json.loads(json.dumps(state_to_dict(model.state))))
    assert copied == model.state and field_colours(copied) == field_colours(model.state)


@pytest.mark.parametrize("rule", ["rainbow", 3])
def test_a_bad_rule_in_a_project_is_refused(model, rule):
    data = project_to_dict(model.state)
    data["colour_rule"] = rule
    with pytest.raises(ProjectFileError, match="colour_rule"):
        project_from_dict(data)


@pytest.mark.parametrize("hue", [step / 60 for step in range(60)])
def test_every_picked_hue_is_dark_enough_to_read_on_white(hue):
    luminance = palette.relative_luminance(palette.hue_colour(hue))
    assert (1.05 / (luminance + 0.05)) >= 2.3  # contrast against white


def scanned_model(*turns_deg: float):
    """An empty bench with one beam and a scanning mirror per turn (3 angles, +-5 deg each)."""
    from raycrafter.core import OpticalModel

    model = OpticalModel(empty=True)
    for turn_deg in turns_deg:
        mirror = model.add_mirror(turn_deg=turn_deg)
        model.set_mirror_scan(model.state.elements.index(mirror))
    return model


def test_one_scanner_is_coloured_by_its_angle():
    """With a scanner every field has the same typed angle: the colours follow the scan angle
    (the automatic rule too, as the bench has one wavelength)."""
    from raycrafter.core.field_colours import field_colours

    model = scanned_model(90.0)
    assert model.state.colour_rule == "angle"
    assert len(set(field_colours(model.state))) == 3
    model.set_colour_rule("wavelength")
    assert len(set(field_colours(model.state))) == 1
    model.set_colour_rule("angle")
    assert len(set(field_colours(model.state))) == 3


def check_coloured_by_scanner(state, number: int) -> None:
    """Each of the three angles of scanner ``number`` has a colour of its own, whatever the
    other scanner's angle."""
    from raycrafter.core.field_colours import field_colours

    colours = field_colours(state)
    colour_of_angle: dict[float, str] = {}
    for light, colour in zip(state.fields, colours, strict=True):
        assert colour_of_angle.setdefault(light.scan_angles_deg[number], colour) == colour
    assert len(set(colours)) == len(colour_of_angle) == 3


@pytest.mark.parametrize(("turns_deg", "number"), [((90.0, 0.0), 0), ((0.0, 90.0), 1)])
def test_two_scanners_are_coloured_by_the_one_that_scans_in_the_side_view(turns_deg, number):
    """The side view shows y, so the colours follow the scanner that scans in y, the fast one
    or not; fields that differ only in the other scanner's angle share a colour."""
    from raycrafter.core import scanners

    state = scanned_model(*turns_deg).state
    assert scanners.fast_number(state) == 0
    check_coloured_by_scanner(state, number)


def test_two_scanners_along_the_same_axis_are_coloured_by_the_fast_one():
    from raycrafter.core import scanners

    model = scanned_model(90.0, 270.0)
    assert scanners.drawn_number(model.state) == 0
    model.set_fast_scanner(1)
    assert scanners.drawn_number(model.state) == 1


def test_the_beams_a_close_coupled_pair_spreads_in_the_side_view_differ_in_colour():
    """Its fast mirror scans in x, across the view: by that one's angle, the three beams seen
    were all drawn in one colour."""
    from raycrafter.core import OpticalModel

    model = OpticalModel(empty=True)
    model.add_scanner("Saturn 5B-5mm")
    check_coloured_by_scanner(model.state, 1)
