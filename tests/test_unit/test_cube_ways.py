"""The light that leaves a beam splitter cube the other way, for the drawings (#592)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from raycrafter import Bench
from raycrafter.core import fold_path
from raycrafter.core.analysis import trace_fast, trace_ray_bundles
from raycrafter.core.cube_ways import (
    AWAY,
    STUB_MM,
    TOWARDS,
    aside_in_space,
    cube_ways,
    dashes,
    strength,
    way_text,
    ways_drawing,
)
from raycrafter.core.scene import build_scene
from raycrafter.report import figures
from raycrafter.report.tag_placement import tag_box
from tests.test_unit.test_light_on_target import by_malus, example
from tests.test_unit.test_polarisation import double_pass


def state_of(bench):
    return bench._tools.model.state


def drawn(bench, folded: bool = False):
    """The drawings of a bench's cubes, straight or folded."""
    state = state_of(bench)
    legs = fold_path.legs(state) if folded else None
    return ways_drawing(state, cube_ways(state), trace_fast(state).paths, legs)


# ------------------------------------------------------------------------- the shares


@pytest.mark.parametrize(
    ("angle_deg", "ahead", "aside"),
    [(0.0, "95%", "5%"), (11.25, "81%", "19%"), (22.5, "48%", "52%"), (45.0, "<1%", ">99%")],
)
def test_the_two_shares_are_of_the_light_at_the_diagonal(angle_deg, ahead, aside) -> None:
    (ways,) = cube_ways(state_of(example(angle_deg)))
    assert (ways.ahead_text, ways.aside_text) == (ahead, aside)
    assert ways.ahead + ways.aside == pytest.approx(1.0)
    assert ways.ahead == pytest.approx(by_malus(angle_deg))
    assert ways.field_shares == (pytest.approx(ways.aside),)


def test_a_polariser_before_the_cube_does_not_change_what_the_cube_does() -> None:
    bench = example(0.0)
    bench.add_polarisation_plate("linear_polariser", axis_deg=45.0, front_z_mm=60.0)
    (ways,) = cube_ways(state_of(bench))
    assert bench.polarisation()[0].share < 0.3
    assert ways.ahead == pytest.approx(0.5 * (0.95 + 0.005), abs=1e-3)


def test_each_pass_of_the_return_has_its_own_shares() -> None:
    perfect = cube_ways(state_of(double_pass(30.0)))
    assert [(each.is_return, each.ahead_text) for each in perfect] == [(True, "75%")]
    real = cube_ways(state_of(double_pass(30.0, p_transmitted=0.95, s_turned=0.995)))
    assert [(each.is_return, each.aside_text) for each in real] == [(False, "5%"), (True, "24%")]


def test_a_cube_that_sends_all_one_way_says_nothing() -> None:
    assert cube_ways(state_of(example(0.0, p_transmitted=1.0, s_turned=1.0))) == []
    assert cube_ways(state_of(example(3.0, kind="split", turned_share=0.0))) == []


def test_a_share_with_a_range_says_so() -> None:
    assert way_text(0.25, (0.22, 0.28)) == "about 25%"
    assert way_text(0.25, (0.245, 0.255)) == "25%"
    assert way_text(0.95, (0.005, 0.95)) == "0 to 95%"
    assert way_text(0.004) == "<1%"


def test_a_stub_fades_with_its_share_and_goes_below_half_a_percent() -> None:
    assert strength(0.004) == 0.0
    assert 0.0 < strength(0.05) < strength(0.5) < strength(1.0) < 1.0
    (drawing,) = drawn(example(0.0, p_transmitted=0.997))
    assert drawing.lines == [[]]


# ------------------------------------------------------------------------- the places


@pytest.mark.parametrize("folded", [False, True])
def test_the_stub_of_a_cube_the_light_goes_straight_through(folded: bool) -> None:
    (drawing,) = drawn(example(22.5), folded)
    (z, y), side_y = drawing.aside, -12.7
    assert z == pytest.approx([92.7, 92.7])
    assert y == pytest.approx([side_y, side_y - STUB_MM])  # its diagonal turns light down
    (rays,) = drawing.lines
    ends = np.array([(line[0][-1], line[1][-1]) for line in rays])
    assert ends[:, 1] == pytest.approx(side_y - STUB_MM)
    assert np.ptp(ends[:, 0]) == pytest.approx(3.0)  # as wide as the beam
    for ray_z, ray_y in rays:  # the bend is on the diagonal, where the ray meets it
        assert ray_z[0] - 92.7 == pytest.approx(-ray_y[0])


def test_the_stub_of_a_cube_that_turns_the_design_goes_straight_on_in_space() -> None:
    bench = example(22.5, turns=True)
    (straight,), (folded,) = drawn(bench), drawn(bench, folded=True)
    assert straight.aside[1] == pytest.approx([12.7, 12.7 + STUB_MM])
    assert folded.aside[0] == pytest.approx([105.4, 105.4 + STUB_MM])
    assert folded.aside[1] == pytest.approx([0.0, 0.0])
    assert folded.ahead[1] == pytest.approx([12.7, 12.7 + STUB_MM])


@pytest.mark.parametrize("side_deg", [0.0, 180.0])
def test_light_that_leaves_the_page_is_marked_not_drawn(side_deg: float) -> None:
    (drawing,) = drawn(example(22.5, side_deg=side_deg))
    assert drawing.aside is None and drawing.lines == [[]]
    turned = state_of(example(22.5, side_deg=side_deg)).elements[1].cube.turn_deg
    assert drawing.out_of_page == (AWAY if turned == 0.0 else TOWARDS)


def test_light_that_goes_back_to_the_source_is_not_drawn_over_the_design() -> None:
    bench = double_pass(30.0)
    (folded,) = drawn(bench, folded=True)
    assert folded.lines == [[]]
    assert folded.aside[0][1] < folded.aside[0][0] == pytest.approx(50.0)
    (straight,) = drawn(bench)
    assert straight.lines[0]  # the straight drawing has nothing there


def test_the_stubs_in_space_agree_with_the_drawing() -> None:
    state = state_of(example(22.5))
    (aside,) = aside_in_space(state, fold_path.legs(state), trace_ray_bundles(state, 3))
    assert aside.direction == pytest.approx([0.0, -1.0, 0.0])
    assert aside.tip == pytest.approx([0.0, -12.7 - STUB_MM, 92.7], abs=1e-6)
    names = [each.name for each in build_scene(state).objects]
    shown = [name for name in names if "leaving" in name]
    assert len(shown) == 1 and shown[0].startswith("Field 0, leaving")
    hidden = build_scene(state, show_cube_ways=False).objects
    assert len(hidden) == len(names) - 1


def test_dashes_cover_a_line_with_gaps() -> None:
    pieces = dashes(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]]), on_mm=2.0, off_mm=1.0)
    assert [(piece[0, 2], piece[-1, 2]) for piece in pieces] == [(0, 2), (3, 5), (6, 8), (9, 10)]


# ------------------------------------------------------------------------- the report's words


def labels_of(figure) -> list:
    """Each view's labels (the shares and the tags) with the pixels they take."""
    renderer = FigureCanvasAgg(figure).get_renderer()
    return [
        [(text, tag_box(text, renderer)) for text in axes.texts if text.get_text()]
        for axes in figure.axes
    ]


@pytest.mark.parametrize("system", ["rupprecht_2", "same_objective", "matched_pair"])
def test_no_label_is_written_over_another_on_a_long_bench(system) -> None:
    """On a bench of 2 m the cube is drawn so small that its two shares lay over each other."""
    bench = Bench(empty=True)
    bench.add_instrument("remote_focusing", system=system)
    views = labels_of(figures.draw_named_plot(state_of(bench), "ray_diagram"))
    assert views
    for labels in views:
        assert sum(text.get_text().endswith("%") for text, _ in labels) == 4  # two passes
        for (one, box), (other, other_box) in itertools.combinations(labels, 2):
            assert not box.overlaps(other_box), (one.get_text(), other.get_text())


def test_the_words_of_a_large_cube_stay_where_they_are_written() -> None:
    (labels,) = labels_of(figures.draw_named_plot(state_of(example(22.5)), "ray_diagram"))
    shares = [text for text, _ in labels if text.get_text().endswith("%")]
    assert sorted(text.get_text() for text in shares) == ["48%", "52%"]
    for text in shares:
        assert text.get_position() == (0.0, 0.0)  # not moved from its place by the cube
        assert not text.arrow_patch.get_visible()
    for (_, box), (_, other_box) in itertools.combinations(labels, 2):
        assert not box.overlaps(other_box)
