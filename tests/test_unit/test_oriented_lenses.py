"""The lenses of a search among catalogue lenses (#593): which are taken, which part is bought,
and their arrays both ways round."""

import numpy as np

from raycrafter.core import oriented_lenses
from raycrafter.core.lens_shapes import LensShapeTable
from raycrafter.core.oriented_lenses import MAX_SURFACES, lenses_for_search
from tests.small_lens_table import NEAR_INFRARED_NM, small_catalog

NARROW = "too narrow"


def chosen(any_coating: bool = False, wanted=lambda part: None, least_clear_radius_mm=17.8):
    table = LensShapeTable(small_catalog())
    return lenses_for_search(
        table, NEAR_INFRARED_NM, wanted, least_clear_radius_mm, any_coating, too_narrow=NARROW
    )


def names(lenses) -> list[str]:
    return [part.part_number for part in lenses.parts]


def test_only_round_spherical_lenses_wide_enough_and_coated_for_the_light_are_taken():
    lenses = chosen()
    assert "ACT508-200-B" in names(lenses) and "47319" in names(lenses)
    assert "ACT508-200-A" not in names(lenses)  # coated for the visible
    assert "AC254-200-B" not in names(lenses)
    assert not any("TL200" in name for name in names(lenses))  # a black box cannot be traced
    left_out = lenses.left_out
    assert left_out[oriented_lenses.COATING_UNSUITABLE] == 1
    assert left_out[NARROW] == 1
    assert left_out[oriented_lenses.NOT_A_ROUND_SPHERICAL_LENS] == 1


def test_any_coating_takes_the_others_too_and_a_part_can_be_refused_with_its_reason():
    assert "ACT508-200-A" in names(chosen(any_coating=True))
    by_name = chosen(wanted=lambda part: "not this" if part.part_number == "47319" else None)
    assert "47319" not in names(by_name)
    assert by_name.left_out["not this"] == 1


def test_each_lens_is_there_both_ways_round_in_four_slots():
    lenses = chosen()
    oriented = lenses.oriented
    assert len(oriented) == 2 * len(oriented.shapes)  # none of these is symmetric
    assert oriented.curvatures.shape == (len(oriented), MAX_SURFACES)
    there = int(np.flatnonzero(oriented.shape_index == names(lenses).index("ACT508-200-B"))[0])
    back = there + 1
    assert not oriented.reversed[there] and oriented.reversed[back]
    used = 3  # a cemented doublet
    np.testing.assert_allclose(
        oriented.curvatures[back, :used], -oriented.curvatures[there, :used][::-1]
    )
    assert np.all(oriented.curvatures[there, used:] == 0.0)
    assert np.all(oriented.indices[there, used - 1 :] == 1.0)  # air behind the last surface
    # The same focal length either way round, near the catalogue's 200 mm
    np.testing.assert_allclose(oriented.power[there], oriented.power[back], rtol=1e-12)
    assert abs(1.0 / oriented.power[there, 1] - 200.0) < 3.0
    assert oriented.front_curvature[back] == -oriented.back_curvature[there]


def test_the_clear_radius_is_the_makers_where_stated():
    lenses = chosen()
    shape = lenses.oriented.shapes[names(lenses).index("ACT508-200-B")]
    part = lenses.parts[names(lenses).index("ACT508-200-B")]
    radius_mm = oriented_lenses.clear_radius_mm(shape)
    assert radius_mm <= shape.outer_diameter_mm / 2.0
    if part.stated_clear_mm:
        assert radius_mm <= min(part.stated_clear_mm) / 2.0


def test_narrowest_keeps_the_parts_with_their_shapes():
    lenses = chosen()
    fewer = lenses.narrowest(6)
    assert len(fewer.oriented) == 6 and len(fewer.parts) == 3
    for shape, part in zip(fewer.oriented.shapes, fewer.parts, strict=True):
        assert part in shape.parts
