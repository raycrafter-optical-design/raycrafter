"""Pictures of benches with scanners: what their tags say, that none covers another, and the section
and the light drawn."""

import itertools

import matplotlib
import numpy as np
import pytest

from raycrafter import Bench
from raycrafter.core import examples
from raycrafter.core.analysis import trace_fast
from raycrafter.core.mirror_tags import mirror_tags
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_view import opening_section, scan_views, swept_sections
from raycrafter.core.scanned_light import drawn_light
from raycrafter.core.state import ColourRule, OpticalState, PlacedMirror, ScanPattern
from raycrafter.lenscatalog.scanners import load_scanners
from raycrafter.report import comparison, figures
from raycrafter.report.tag_placement import FigureCanvasAgg, tag_box

FONTS = ("DejaVu Sans", "DejaVu Serif")  # as Linux has: wider than the Mac's


def scanner_pair(part: str = "GVS002", reach_deg: float = 10.0) -> OpticalState:
    """A close-coupled pair and a lens behind it."""
    model = OpticalModel(empty=True)
    for index in model.insert_scanner(part, 40.0):
        model.set_mirror_scan(index, max_angle_deg=reach_deg)
    model.insert_lens("AC508-100-A", 110.0)
    model.state.image_z = 230.0
    return model.state


def one_scanner(turn_deg: float) -> OpticalState:
    """One plain scanning mirror in front of a lens."""
    model = OpticalModel(empty=True)
    model.add_mirror(turn_deg=turn_deg)
    model.set_mirror_scan(0, max_angle_deg=8.0, angle_count=5)
    model.insert_lens("AC254-100-A", model.state.elements[0].z + 90.0)
    model.state.image_z = model.state.last_back_z() + 97.0
    return model.state


def has_scanner(state: OpticalState) -> bool:
    return any(isinstance(each, PlacedMirror) and each.scan is not None for each in state.elements)


SCANNING_EXAMPLES = [name for name, make in examples.EXAMPLES.items() if has_scanner(make())]


def tag_texts(state: OpticalState, **choices) -> list[str]:
    return [tag.text for tag in mirror_tags(state, **choices)]


def assert_no_tag_covers_another(figure) -> None:
    renderer = FigureCanvasAgg(figure).get_renderer()
    for axes in figure.axes:
        left_px = axes.get_window_extent(renderer).x0
        boxes = [
            (text.get_text(), tag_box(text, renderer))
            for text in axes.texts
            if text.get_bbox_patch() is not None
        ]
        for (name, box), (other, other_box) in itertools.combinations(boxes, 2):
            assert not box.overlaps(other_box), f"{name!r} covers {other!r}"
        for name, box in boxes:
            assert box.x0 >= left_px - 1.0, f"{name!r} is over the numbers of the axis"


# ----------------------------------------------------------------- what the tags say


def test_a_pair_has_one_tag_and_says_no_direction():
    assert tag_texts(scanner_pair()) == ["X and Y galvos"]


@pytest.mark.parametrize(("turn_deg", "text"), [(0.0, "X scanner"), (270.0, "Y scanner")])
def test_a_plain_scanning_mirror_is_called_by_its_axis_in_either_section(turn_deg, text):
    state = one_scanner(turn_deg)
    assert tag_texts(state, section="y") == tag_texts(state, section="x") == [text]


def test_a_scanner_keeps_the_name_the_user_gave_it():
    state = scanner_pair()
    state.elements[0].label = "fast one"
    assert tag_texts(state) == ["fast one and Y galvo"]
    lone = one_scanner(90.0)
    lone.elements[0].label = "resonant"
    assert tag_texts(lone) == ["resonant"]


def test_a_catalogue_resonant_scanner_is_called_resonant():
    part = next(entry for entry in load_scanners().values() if entry.kind == "resonant")
    model = OpticalModel(empty=True)
    model.insert_scanner(part.part_number, 40.0)
    assert tag_texts(model.state) == ["resonant"]


@pytest.mark.parametrize(
    ("turn_deg", "from_side", "from_above"),
    [
        (90.0, [], ["turns light towards you"]),  # up, at one who looks down
        (270.0, [], ["turns light away from you"]),
        (0.0, ["turns light away from you"], []),
        (180.0, ["turns light towards you"], []),
    ],
)
def test_a_fold_is_tagged_only_where_it_leaves_the_drawing(turn_deg, from_side, from_above):
    model = OpticalModel(empty=True)
    model.add_mirror(turn_deg=turn_deg)
    assert tag_texts(model.state, section="y") == from_side
    assert tag_texts(model.state, section="x") == from_above
    assert tag_texts(model.state, section="y", turns_shown=True) == []


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize("name", SCANNING_EXAMPLES)
def test_the_tags_of_every_example_are_clear_and_none_says_fold(name, font):
    with matplotlib.rc_context({"font.family": font}):
        figure = figures.draw_named_plot(examples.EXAMPLES[name](), "ray_diagram")
        assert_no_tag_covers_another(figure)
    texts = [text.get_text() for axes in figure.axes for text in axes.texts]
    assert not any("fold" in text for text in texts)


@pytest.mark.parametrize("font", FONTS)
@pytest.mark.parametrize("section", ["auto", "x", "y"])
def test_the_tags_of_a_pair_are_clear_in_every_section(section, font):
    choices = figures.PlotChoices(section=section)
    state = scanner_pair("Saturn 5B-5mm")
    with matplotlib.rc_context({"font.family": font}):
        assert_no_tag_covers_another(figures.draw_named_plot(state, "ray_diagram", choices=choices))


# -------------------------------------------------------------- the section, and the light


def test_a_design_is_drawn_in_the_sections_it_scans_in():
    assert list(swept_sections(one_scanner(180.0))) == ["x"]
    assert list(swept_sections(one_scanner(90.0))) == ["y"]
    assert list(swept_sections(scanner_pair())) == ["x", "y"]  # from above, on top
    assert opening_section(one_scanner(0.0)) == "x"
    assert opening_section(scanner_pair()) == opening_section(OpticalModel().state) == "y"

    figure = figures.draw_named_plot(scanner_pair(), "ray_diagram")
    assert [axes.get_ylabel() for axes in figure.axes] == ["x (mm)", "y (mm)"]
    assert figure.axes[0].get_xlim() == figure.axes[1].get_xlim()
    titles = ["From above: the X scan", "From the side: the Y scan"]
    for axes, title in zip(figure.axes, titles, strict=True):
        texts = [text.get_text() for text in axes.texts]
        assert title in texts and {"\u221210\u00b0", "0\u00b0", "+10\u00b0"} <= set(texts)


@pytest.mark.parametrize("pattern", list(ScanPattern))
def test_a_view_draws_the_ends_and_the_middle_of_its_own_scan(pattern):
    model = OpticalModel(empty=True)
    model.insert_scanner("GVS002", 40.0)
    model.set_mirror_scan(0, max_angle_deg=10.0, angle_count=5)
    model.set_scan_pattern(pattern.value)
    state = model.state
    for view, own in zip(scan_views(state), (0, 1), strict=True):
        reach = state.elements[own].scan.max_angle_deg
        assert view.angles_deg == (-reach, 0.0, reach)
        assert len(set(view.colours)) == 3
        for index in view.field_indices:
            assert state.fields[index].scan_angles_deg[1 - own] == 0.0


def test_the_users_own_colours_are_kept():
    state = scanner_pair()
    state.colour_rule = ColourRule.CUSTOM
    for light in state.fields:
        light.colour = "#123456"
    assert {colour for view in scan_views(state) for colour in view.colours} == {"#123456"}


def test_z_and_the_height_have_one_scale():
    figure = figures.draw_named_plot(scanner_pair(), "ray_diagram")
    for axes in figure.axes:
        origin, along, up = axes.transData.transform([(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)])
        np.testing.assert_allclose(along[0] - origin[0], up[1] - origin[1], rtol=1e-6)


def test_a_bench_can_be_plotted_in_a_section_of_choice():
    bench = Bench()
    assert [axes.get_ylabel() for axes in bench.plot("ray_diagram").axes] == ["y (mm)"]
    figure = bench.plot("ray_diagram", section="x")
    assert [axes.get_ylabel() for axes in figure.axes] == ["x (mm)"]
    with pytest.raises(ValueError, match="section must be one of"):
        bench.plot("ray_diagram", section="z")


def test_compared_designs_share_a_section():
    assert comparison._compared_section([one_scanner(0.0), OpticalModel().state]) == "x"
    assert comparison._compared_section([one_scanner(0.0), one_scanner(90.0)]) == "y"


@pytest.mark.parametrize(("turn_deg", "section"), [(0.0, "x"), (90.0, "y"), (270.0, "y")])
def test_light_is_drawn_parallel_up_to_a_scanner(turn_deg, section):
    """A beam along the axis keeps its height until it is turned, and leaves by its scan angle.
    The traced point, on the unfolded face, is off that line: joined to it, the beam seemed to
    spread or narrow on its way in."""
    state = one_scanner(turn_deg)
    trace = trace_fast(state, fan_along=section)
    row = state.surface_range(0)[0]
    traced_off = 0.0
    drawn_paths = drawn_light(state, trace.paths, section)
    for light, traced, drawn in zip(state.fields, trace.paths, drawn_paths, strict=True):
        traced_across, across = getattr(traced, section), getattr(drawn, section)
        np.testing.assert_allclose(across[row], across[row - 1], atol=1e-9)
        traced_off = max(traced_off, np.abs(traced_across[row] - across[row - 1]).max())
        slope = (across[row + 1] - across[row]) / (drawn.z[row + 1] - drawn.z[row])
        np.testing.assert_allclose(
            np.degrees(np.arctan(np.abs(slope))), abs(light.scan_angles_deg[0]), atol=1e-6
        )
        np.testing.assert_array_equal(across[row + 1 :], traced_across[row + 1 :])
    assert traced_off > 0.05  # what was drawn before
