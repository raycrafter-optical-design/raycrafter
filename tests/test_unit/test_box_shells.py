"""The drawn housing of a black box: the maker's size, ending at the box's output end."""

from __future__ import annotations

import pytest

from raycrafter.core.analysis import trace_fast
from raycrafter.core.box_shells import box_shell
from raycrafter.core.plot_geometry import axis_ranges
from raycrafter.report.ray_diagram_figures import draw_ray_diagram
from tests.act508 import act508_model


def test_the_cousa_housing_has_the_drawing_size_and_turns_round_with_the_box():
    model = act508_model()
    model.state.elements.clear()
    model.insert_elements([model.make_lens("Pacific Optica Cousa", front_z=100.0)])
    box = model.state.elements[0]

    shell = box_shell(box)
    assert shell.radius_mm == 32.5  # 65 mm across
    assert shell.back_z - shell.front_z == pytest.approx(78.64)
    assert shell.back_z == pytest.approx(box.back_z)
    assert axis_ranges(model.state)[1][1] > shell.radius_mm

    box.flipped = True
    assert box_shell(box).front_z == pytest.approx(box.z)


@pytest.mark.parametrize("name", ["LSM54-850", "LSM04-BB", "SL50-2P2"])
def test_each_scan_lens_has_a_housing_ending_at_its_output(name):
    box = act508_model().make_lens(f"Thorlabs {name}", front_z=100.0)

    shell = box_shell(box)
    assert shell.back_z == pytest.approx(box.back_z, abs=0.1)
    assert shell.front_z == pytest.approx(box.z, abs=5.0)  # only the thread sticks out


def test_the_axis_makes_room_for_a_part_about_to_be_placed():
    model = act508_model()
    model.state.elements.clear()
    cousa = model.make_lens("Pacific Optica Cousa", front_z=100.0)

    before = axis_ranges(model.state, incoming=[cousa])
    model.insert_elements([cousa])
    assert axis_ranges(model.state)[1] == before[1]


def test_the_report_draws_a_housing_to_shape():
    model = act508_model()
    model.state.elements.clear()
    model.insert_elements([model.make_lens("Pacific Optica Cousa", front_z=100.0)])

    figure = draw_ray_diagram(model.state, trace_fast(model.state))
    axes = figure.axes[0]
    origin, one_each_way = axes.transData.transform([(0.0, 0.0), (1.0, 1.0)])
    assert one_each_way[0] - origin[0] == pytest.approx(one_each_way[1] - origin[1], rel=0.01)


def test_a_part_without_an_outline_has_none():
    model = act508_model()
    assert box_shell(model.state.lenses[0]) is None
