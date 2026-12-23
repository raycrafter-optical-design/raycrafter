"""The report's transmission table: one row per lens, not per surface."""

from __future__ import annotations

import re

import pytest

from raycrafter.core.transmission import (
    CEMENTED,
    COATED,
    IMMERSED,
    UNCOATED_SURFACE,
    SurfaceLoss,
    objective_to_leave_out,
)
from raycrafter.lenscatalog.catalog import COATING_NOT_STATED, UNCOATED
from raycrafter.report.glass_report import (
    _transmission_table,
    coating_text,
    glass_cards,
)
from tests.act508 import act508_model


def surface(kind: str, coating: str) -> SurfaceLoss:
    return SurfaceLoss(0, "lens", 1, kind, coating, 0.04)


def test_an_achromat_is_one_row_with_its_three_surfaces_and_two_glasses_together():
    model = act508_model()
    result = model.compute_transmission()
    (lens,) = result.lenses
    table = _transmission_table(result)
    rows = re.findall(r"<tr>(.*?)</tr>", table)[1:]  # the first is the heading
    assert len(rows) == 1
    cells = re.findall(r"<td>(.*?)</td>", rows[0])
    assert cells[0] == lens.lens_name
    assert cells[1].startswith("A")  # its catalogue coating
    assert float(cells[2].rstrip("%")) == pytest.approx(100 * (1 - lens.surfaces), abs=0.01)
    assert float(cells[3].rstrip("%")) == pytest.approx(100 * (1 - lens.glass), abs=0.01)
    assert "surface" not in table


def test_the_coating_says_why_a_lens_is_taken_as_bare():
    assert coating_text([surface(COATED, "A: 350-700 nm")] * 2) == "A: 350-700 nm"
    assert coating_text([surface(UNCOATED_SURFACE, UNCOATED)] * 2) == "Uncoated"
    assert coating_text([surface(UNCOATED_SURFACE, "")] * 2) == "Assumed uncoated (coating unknown)"
    assert coating_text([surface(UNCOATED_SURFACE, COATING_NOT_STATED)]) == (
        "Assumed uncoated (coating unknown)"
    )
    assert "no reflectance value" in coating_text([surface(UNCOATED_SURFACE, "B")])
    # A cemented face does not decide it; a coating is designed for air, not a medium.
    assert coating_text([surface(CEMENTED, "A"), surface(COATED, "A")]) == "A"
    assert coating_text([surface(IMMERSED, "A")]) == "In a medium: taken as uncoated"


def test_the_objective_is_counted_only_when_the_box_is_ticked():
    """#429: with beams, the elements from the back aperture to the sample are the objective."""
    model = act508_model()
    alone = model.compute_transmission().total
    model.insert_element(model.make_lens("AC254-100-A", model.state.elements[0].back_z + 50.0))
    both = model.compute_transmission().total
    assert objective_to_leave_out(model.state) == frozenset()  # nothing says which is the objective
    assert "count-objective" not in glass_cards(model)[0]["body"]

    model.set_back_aperture(1)
    assert objective_to_leave_out(model.state) == {1}
    assert model.compute_transmission({1}).total == pytest.approx(alone)
    spectrum = model.compute_transmission_spectrum({1})
    at_field = spectrum.wavelengths_nm == model.state.selected_field.wavelength_nm
    assert spectrum.total[at_field] == pytest.approx(alone)
    card = glass_cards(model)[0]
    assert f"{100 * alone:.1f}%" in card["subtitle_html"]
    assert "objective not counted" in card["subtitle_html"]
    assert 'type="checkbox"' in card["body"] and f"{100 * both:.1f}%" in card["body"]

    model.set_back_aperture(0)  # every lens is the objective's: it is counted after all
    assert objective_to_leave_out(model.state) == frozenset()


def test_with_an_object_the_objective_is_in_front_of_its_back_aperture():
    model = act508_model()
    model.insert_element(model.make_lens("AC254-100-A", model.state.elements[0].back_z + 50.0))
    model.set_finite_object(True)
    model.set_back_aperture(0)
    assert objective_to_leave_out(model.state) == {0}


def test_a_medium_between_the_objective_and_the_sample_goes_with_the_objective():
    model = act508_model()
    model.insert_element(model.make_lens("AC254-100-A", model.state.elements[0].back_z + 50.0))
    model.set_gap_medium(1, "WATER")  # the sample's side
    model.set_back_aperture(1)
    assert model.compute_transmission().media and not model.compute_transmission({1}).media
    assert model.compute_transmission({0}).media
