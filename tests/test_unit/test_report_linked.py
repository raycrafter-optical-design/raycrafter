"""The links between the design report's parts: tagged drawings, the table of parts, the fields."""

import re

import pytest

from raycrafter.core.parts_list import element_texts, parts_list
from raycrafter.report import build_report_html, linking, report_linked, viewer_3d
from raycrafter.report.parts_list_report import parts_list_card


def test_link_ids_become_attributes_in_the_inline_svg():
    text = '<g id="field-2"><path/></g><g id="element-0"/><g id="figure_1"/>'
    assert linking.link_attributes(text) == (
        '<g class="linked" data-field="2"><path/></g><g class="linked" data-element="0"/><g id="figure_1"/>'
    )


@pytest.fixture
def two_field_model(focused_model):
    focused_model.add_field().angle_deg = 3.0
    return focused_model


def test_the_ray_diagram_and_spot_tag_every_field_and_every_element(two_field_model):
    page = build_report_html(two_field_model)
    ray_card = re.search(
        r'<section class="card span-6" data-card="rays".*?</section>', page, re.S
    ).group(0)
    assert set(re.findall(r'data-field="(\d)"', ray_card)) == {"0", "1"}
    assert set(re.findall(r'data-element="(\d)"', ray_card)) == {"0"}
    spot_card = re.search(r'data-card="spot".*?</section>', page, re.S).group(0)
    assert set(re.findall(r'data-field="(\d)"', spot_card)) == {"0", "1"}


def test_the_parts_table_has_a_row_for_each_element_with_the_cores_numbers(two_field_model):
    table = report_linked.parts_table_html(two_field_model.state)
    assert table.count('class="part-row"') == len(two_field_model.state.elements) == 1
    assert "ACT508-200-A" in table and "200" in table
    assert 'data-tip="ACT508-200-A' in table and "f = 200" in table


def test_parts_are_numbered_from_0_in_the_report_as_in_the_window(two_field_model):
    """The report's tables counted from 1, so its lens 1 was the lens 0 of every message."""
    table = report_linked.parts_table_html(two_field_model.state)
    assert re.findall(r'<td class="num">(\d+)</td>', table)[0] == "0"
    card = parts_list_card(two_field_model)
    (order,) = parts_list(two_field_model.state, two_field_model.catalog).to_order
    assert order.elements == (0,)
    assert f"<td>{element_texts(order.elements)}</td>" in card


def test_the_parts_table_names_ideal_lenses_apertures_and_mirrors():
    from raycrafter import Bench

    bench = Bench(empty=True)
    bench.add_paraxial_lens(50.0, 100.0)
    bench.set_field(0, diameter_mm=10.0)
    values = report_linked.row_values(bench.state().elements[0], 555.0)
    assert values["kind"] == "ideal lens" and values["focal"].startswith("50")
    assert values["glass"] == ""


def test_one_field_has_no_row_of_fields(focused_model):
    assert report_linked.field_legend_html(focused_model.state) == ""
    assert 'class="field-chip"' not in build_report_html(focused_model)


def test_each_field_has_a_chip_in_its_colour(two_field_model):
    legend = report_linked.field_legend_html(two_field_model.state)
    assert legend.count("field-chip") == 2 and "Field 0" in legend and "+3.0 deg" in legend


def test_the_3d_buttons_cover_every_kind_of_scene_object():
    from raycrafter.core import scene

    kinds = {kind for kinds in viewer_3d.LAYERS.values() for kind in kinds}
    assert kinds == {
        scene.LENS,
        scene.APERTURE,
        scene.MIRROR,
        scene.OBSTRUCTION,
        scene.DETECTOR,
        scene.RAYS,
        scene.PLANE,
        scene.AXIS,
        scene.MOUNT,  # a cage cube's body (#450)
    }
