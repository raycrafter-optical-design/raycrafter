"""The drawn housing of a black box: the maker's size, ending at the box's output end."""

from __future__ import annotations

import numpy as np
import pytest

from raycrafter.core.analysis import trace_fast
from raycrafter.core.box_shells import box_shell
from raycrafter.core.element_drawing import black_box_stamp, engraved_trace, lens_outline
from raycrafter.core.plot_geometry import axis_ranges
from raycrafter.lenscatalog import whitebox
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


def test_the_avocado_housing_ends_at_its_output_and_its_first_glass_is_where_the_box_begins():
    """Its maker's STEP file: 112.63 mm long, 67 mm across, the first glass 13.0 mm from the thread's
    end. That it is so near the box's input end is what says that the box ends at the front face."""
    box = act508_model().make_lens("Pacific Optica Avocado", front_z=100.0)

    shell = box_shell(box)
    assert shell.radius_mm == 33.5
    assert shell.back_z - shell.front_z == pytest.approx(112.63)
    assert shell.back_z == pytest.approx(box.back_z)
    assert shell.front_z + 13.0 == pytest.approx(box.z, abs=0.3)


@pytest.mark.parametrize("name", ["LSM54-850", "LSM54-1050", "LSM04-BB", "SL50-2P2", "FTH100-1064"])
def test_each_scan_lens_has_a_housing_ending_at_its_output(name):
    box = act508_model().make_lens(f"Thorlabs {name}", front_z=100.0)

    shell = box_shell(box)
    assert shell.back_z == pytest.approx(box.back_z, abs=0.1)
    assert shell.front_z == pytest.approx(box.z, abs=5.0)  # only the thread sticks out


@pytest.mark.parametrize("flipped", [False, True])
def test_the_lsm54_1050_is_the_size_of_its_drawing_and_shows_which_side_focuses(flipped):
    """Thorlabs' drawing: 43 mm across, 48.0 mm long and a 4.7 mm thread, on the parallel-light
    side."""
    box = act508_model().make_lens("Thorlabs LSM54-1050", front_z=100.0)
    box.flipped = flipped

    shell = box_shell(box)
    assert shell.radius_mm == 21.5
    assert shell.back_z - shell.front_z == pytest.approx(48.0 + 4.7)
    wide_end_z = shell.front_z if flipped else shell.back_z
    assert wide_end_z == pytest.approx(box.z if flipped else box.back_z)
    z, y = shell.silhouette
    towards_wide_end = -1.0 if flipped else 1.0
    thread = np.abs(z - wide_end_z) > 48.5
    assert np.abs(y[thread]).max() == pytest.approx(12.5, abs=0.2)  # M25

    stamp = black_box_stamp(box)
    assert stamp.text == "LSM54-1050"
    infinity_sign, _lens, *rays = engraved_trace(stamp, 12.0, (0.2, 0.2))
    focus_z = {float(ray_z[-1]) for ray_z, _ray_y in rays}
    assert len(focus_z) == 1  # the rays meet, towards the wide end
    assert towards_wide_end * (focus_z.pop() - infinity_sign[0].mean()) > 0.0


def test_the_tube_lens_is_a_plain_tube_with_its_thread_towards_the_objective():
    """It was drawn with a made-up taper. Sizes: Thorlabs' STEP file, 55.9 mm across, 38.56 mm
    long and a 3.05 mm thread."""
    box = act508_model().make_lens("Thorlabs TL200-2P2", front_z=100.0)
    assert box.flipped  # as it comes: the image side to the light, the objective behind

    shell = box_shell(box)
    assert shell.radius_mm == pytest.approx(27.94, abs=0.05)
    assert shell.front_z == pytest.approx(box.z)
    assert shell.back_z == pytest.approx(box.back_z + 3.05, abs=0.02)
    ((_z, y),) = lens_outline(box).bodies  # the folded view and the SVG: no taper either
    assert set(np.abs(y)) == {box.semi_aperture}


@pytest.mark.parametrize("flipped", [False, True])
def test_the_f_theta_lens_ends_in_the_curve_of_its_red_ring(flipped):
    """A flat end left slim slivers of housing beyond the ring, at the top and bottom."""
    box = act508_model().make_lens("Thorlabs FTH100-1064", front_z=100.0)
    box.flipped = flipped
    shell = box_shell(box)
    end_z = box.z if flipped else box.back_z
    ((band_z, _band_y),) = shell.bands
    z, _y = shell.silhouette
    # the ring's curve reaches the lens's true end, and nothing of the outline is beyond it
    for drawn_z in (band_z, z):
        assert np.abs(drawn_z - end_z).min() == pytest.approx(0.0, abs=0.01)
    top_of_ring = shell.radius_mm * 0.98
    outline_top = z[_y > top_of_ring]
    ring_top = band_z[_band_y > top_of_ring * 44.5 / shell.radius_mm]
    outermost = np.min if flipped else np.max
    assert outermost(outline_top) == pytest.approx(outermost(ring_top), abs=0.5)


def test_every_packaged_box_has_its_real_housing():
    for part in whitebox.load_lenses():
        assert box_shell(act508_model().make_lens(part, front_z=100.0)) is not None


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
