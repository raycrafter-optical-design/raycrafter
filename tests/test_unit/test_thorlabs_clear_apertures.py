"""The clear aperture Thorlabs states for a lens (#145): known to the catalogue, though light
passes through the whole glass.

The values expected are those on the families' pages of thorlabs.com, read on 2026-12-25.
"""

from __future__ import annotations

import pytest

from raycrafter.core.placement import make_lens
from raycrafter.lenscatalog import edmund_optics, thorlabs

LENSES = thorlabs.load_lenses()


@pytest.mark.parametrize(
    ("part_number", "stated_mm", "outer_mm"),
    [
        ("LA1509-A", 22.86, 25.4),  # "> 90% of Diameter"
        ("LB1676-A", 22.86, 25.4),
        ("LBF254-100-A", 22.86, 25.4),
        ("AC254-100-A", 22.86, 25.4),
        ("ACT508-200-A", 45.72, 50.8),
        ("LA9977-E3", 20.32, 25.4),  # germanium: "> 20.32 mm"
        ("LC7142-E3", 20.3, 25.4),  # zinc selenide: "> 20.3 mm"
        ("ACL2520U", 22.5, 25.0),  # "> 22.5"
        ("AL2550-A", 23.0, 25.0),  # 92%: the page's table gives each part its own
        ("AL2520G", 21.9, 25.0),
        ("AL2520G-A", 21.6, 25.0),
        ("ACA254-100-A", 20.0, 22.25),
        ("ACA254-100-532", 18.0, 22.25),
        ("ACA254-100-1064", 18.0, 22.25),
        ("AC254-050-E", 20.0, 24.0),
        ("ACY254-100-A", 21.0, 23.37),
        ("LJ1144RM", 21.0, 23.4),
        ("LJ5386RM", 10.5, 12.0),
        ("A240TM-A", 8.0, 9.94),
        ("N414-A", 3.52, 4.5),
        ("354240-A", 8.0, 9.936),
        ("354171-AB", 3.7, 4.7),
        ("354220-1064", 5.5, 7.2),
        ("390037-D", 4.0, 5.5),
    ],
)
def test_a_lens_has_the_clear_aperture_its_page_states(part_number, stated_mm, outer_mm):
    entry = LENSES[part_number]
    assert entry.stated_clear_mm == pytest.approx((stated_mm,))
    assert entry.outer_diameter_mm == pytest.approx(outer_mm)  # listed by its outside


@pytest.mark.parametrize(
    ("part_number", "passes_mm", "outer_mm"),
    [
        ("C220TMD-A", 1.0, 7.22),  # its page states 5.5, its name 7.22
        ("110VM-F", 4.0, 5.1),  # its page states 4.0 too
    ],
)
def test_an_asphere_whose_file_stops_light_by_the_stated_size_has_no_warning(
    part_number, passes_mm, outer_mm
):
    entry = LENSES[part_number]
    assert entry.stated_clear_mm is None
    assert (entry.clear_diameter_mm, entry.outer_diameter_mm) == (passes_mm, outer_mm)


def test_light_passes_as_far_as_the_lens_file_lets_it():
    """Not only as far as the page states: 25.4 mm for a 1 inch lens."""
    for entry in LENSES.values():
        if entry.off_axis is None and entry.on_axis is None:
            assert make_lens(entry).semi_aperture == entry.semi_aperture
    assert LENSES["LA1509-A"].clear_diameter_mm == 25.4
    assert LENSES["354060-A"].clear_diameter_mm == 5.95  # its file's, of 6.325 mm of glass


def test_only_the_parts_without_a_statement_have_none():
    """No family slips through: a new one, or a new model of asphere, needs its page's value.
    Some molded aspheres' files stop light at the stated aperture or before it."""
    without = {
        entry.family if entry.part_number[-3:] != "-E3" else "-E3 doublets"
        for entry in LENSES.values()
        if entry.stated_clear_mm is None
        and entry.clear_diameter_mm >= entry.outer_diameter_mm - 1e-3
    }
    assert without == {"Matched achromatic pairs", "-E3 doublets"}


def test_every_stated_aperture_is_less_than_what_lets_light_through():
    for entry in LENSES.values():
        if entry.stated_clear_mm is not None:
            passes_mm = entry.rectangle_mm or (entry.clear_diameter_mm,)
            assert len(entry.stated_clear_mm) == len(passes_mm), entry.part_number
            assert min(s / p for s, p in zip(entry.stated_clear_mm, passes_mm)) < 1.0


def test_a_rectangular_lens_is_stated_clear_over_nine_tenths_of_each_side():
    entry = LENSES["LJ1144L1"]
    width_mm, height_mm = entry.rectangle_mm
    assert entry.stated_clear_mm == pytest.approx((0.9 * width_mm, 0.9 * height_mm))
    # The page of the acylindrical ones gives 28 x 28 mm for a 30 x 30 mm lens
    assert LENSES["AYL3026-A"].stated_clear_mm == (28.0, 28.0)


def test_edmund_optics_lenses_stop_light_at_the_stated_aperture():
    assert all(entry.stated_clear_mm is None for entry in edmund_optics.load_lenses().values())
