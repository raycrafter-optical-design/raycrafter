"""The bench as an SVG drawing: a named group per field, element and plane, to scale."""

import xml.etree.ElementTree as ElementTree

import pytest

from raycrafter.core.examples import EXAMPLES
from raycrafter.core.model import OpticalModel
from tests.act508 import act508_model

SVG = "{http://www.w3.org/2000/svg}"
AFFINITY_NAME = "{http://www.serif.com/}id"


def layers(element) -> dict:
    """The groups directly inside ``element``, by layer name."""
    return {group.get(AFFINITY_NAME): group for group in element.findall(f"{SVG}g")}


def exported(model: OpticalModel, tmp_path):
    return ElementTree.parse(model.save_svg(tmp_path / "bench.svg")).getroot()


def test_each_field_and_element_is_its_own_group(tmp_path):
    model = act508_model()
    model.add_field()
    model.state.fields[1].angle_deg = 2.0
    model.autofocus()

    root = exported(model, tmp_path)

    top = layers(root)
    assert {"Optical axis", "Fields", "Elements", "Plane: image"} <= set(top)
    fields = layers(top["Fields"])
    assert list(fields) == ["Field 1: +0.0 deg, 555 nm", "Field 2: +2.0 deg, 555 nm"]
    for field in fields.values():
        assert len(field.findall(f"{SVG}path")) == model.state.rays_per_field
    assert "ACT508-200-A" in layers(top["Elements"])
    assert not root.findall(f".//{SVG}text")

    ids = [each.get("id") for each in root.iter() if each.get("id")]
    assert len(ids) == len(set(ids))
    assert not root.findall(f".//{SVG}rect")  # no background


def test_it_is_to_scale_in_mm(tmp_path):
    root = exported(act508_model(), tmp_path)
    _left, _top, width, height = (float(value) for value in root.get("viewBox").split())
    assert float(root.get("width").removesuffix("mm")) == pytest.approx(width)
    assert float(root.get("height").removesuffix("mm")) == pytest.approx(height)


def test_an_empty_bench_can_be_exported(tmp_path):
    model = OpticalModel()
    model.new_design()
    assert "Elements" not in layers(exported(model, tmp_path))


@pytest.mark.parametrize("name", list(EXAMPLES))
def test_every_example_can_be_exported(name, tmp_path):
    model = OpticalModel()
    model.new_design_from_example(name)
    assert "Elements" in layers(exported(model, tmp_path))
