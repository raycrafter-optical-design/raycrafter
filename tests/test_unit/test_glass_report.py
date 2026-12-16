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
)
from raycrafter.lenscatalog.catalog import COATING_NOT_STATED, UNCOATED
from raycrafter.report.glass_report import _transmission_table, coating_text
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
    assert coating_text([surface(UNCOATED_SURFACE, "")] * 2) == "Unknown: taken as uncoated"
    assert coating_text([surface(UNCOATED_SURFACE, COATING_NOT_STATED)]) == (
        "Unknown: taken as uncoated"
    )
    assert "no reflectance value" in coating_text([surface(UNCOATED_SURFACE, "B")])
    # A cemented face does not decide it; a coating is designed for air, not a medium.
    assert coating_text([surface(CEMENTED, "A"), surface(COATED, "A")]) == "A"
    assert coating_text([surface(IMMERSED, "A")]) == "In a medium: taken as uncoated"
