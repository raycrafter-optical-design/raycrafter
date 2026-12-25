"""Thorlabs lenses have the clear aperture Thorlabs states, not the whole glass (#145).

The values expected are those on the families' pages of thorlabs.com, read on 2026-12-25.
"""

from __future__ import annotations

import pytest

from raycrafter.api import Bench
from raycrafter.core.model import OpticalModel
from raycrafter.core.placement import make_lens
from raycrafter.core.state import PlacedLens
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.lenscatalog.selection import size_key

LENSES = thorlabs.load_lenses()


@pytest.mark.parametrize(
    ("part_number", "clear_mm", "outer_mm"),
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
        ("354220-1064", 5.5, 7.215),
        ("390037-D", 4.0, 5.5),
        ("C220TMD-A", 5.5, 5.5),  # its file lets only the central 1 mm through
        ("110VM-F", 4.0, 5.1),
    ],
)
def test_a_lens_has_the_clear_aperture_its_page_states(part_number, clear_mm, outer_mm):
    entry = LENSES[part_number]
    assert entry.clear_diameter_mm == pytest.approx(clear_mm)
    assert entry.outer_diameter_mm == pytest.approx(outer_mm)  # listed by its outside
    assert make_lens(entry).semi_aperture == pytest.approx(0.5 * clear_mm)


@pytest.mark.parametrize("part_number", ["MAP105050-A", "AC254-050-E3"])
def test_a_lens_whose_page_states_none_keeps_its_file_s(part_number):
    entry = LENSES[part_number]
    assert entry.semi_aperture == entry.file_semi_aperture


def test_only_the_parts_without_a_statement_are_clear_over_the_whole_glass():
    """No family slips through: a new one, or a new model of asphere, needs its page's value."""
    unchanged = {
        entry.family if entry.part_number[-3:] != "-E3" else "-E3 doublets"
        for entry in LENSES.values()
        if entry.semi_aperture == entry.file_semi_aperture
        and entry.clear_diameter_mm >= (entry.mechanical_diameter_mm or 0.0) - 1e-3
    }
    assert unchanged == {"Matched achromatic pairs", "-E3 doublets"}


def test_every_stated_aperture_fits_the_lens():
    """Within the glass, and on every surface's sphere or asphere."""
    checked = set()
    for entry in LENSES.values():
        clear_mm = entry.clear_diameter_mm
        assert clear_mm <= entry.outer_diameter_mm + 1e-9, entry.part_number
        # The molded aspheres are the only ones a page may give more than the file does.
        if clear_mm <= 2.0 * entry.file_semi_aperture or entry.zmx_text in checked:
            continue
        checked.add(entry.zmx_text)
        assert entry.family.startswith("Molded glass aspheres"), entry.part_number
        for surface in make_lens(entry).surfaces:
            assert surface.reach_mm > entry.semi_aperture, entry.part_number
    assert checked


def test_a_rectangular_lens_is_clear_over_nine_tenths_of_each_side():
    entry = LENSES["LJ1144L1"]
    width_mm, height_mm = entry.outer_rectangle_mm
    assert entry.rectangle_mm == pytest.approx((0.9 * width_mm, 0.9 * height_mm))
    assert entry.clear_diameter_mm == pytest.approx(0.9 * height_mm)
    assert size_key(entry) == (width_mm, height_mm)  # listed by the size of the glass
    # The page of the acylindrical ones gives 28 x 28 mm for a 30 x 30 mm lens
    assert LENSES["AYL3026-A"].rectangle_mm == (28.0, 28.0)


def test_edmund_optics_lenses_keep_their_files_apertures():
    for entry in edmund_optics.load_lenses().values():
        assert entry.file_semi_aperture is None and entry.file_rectangle_mm is None


def bench_with(part_number: str) -> tuple[Bench, PlacedLens]:
    """An empty bench with this catalogue lens, and the lens."""
    bench = Bench(empty=True)
    bench.add_lens(part_number, 100.0)
    return bench, bench._tools.model.state.lenses[0]


def test_rays_outside_the_stated_aperture_are_blocked():
    bench, _lens = bench_with("LA1509-A")
    bench.set_field(0, diameter_mm=25.4)  # a beam as wide as the glass

    transmitted = bench.vignetting(max_angle_deg=1.0, points=2).transmitted[0]

    assert transmitted == pytest.approx(0.81, abs=0.01)  # (22.86 / 25.4)^2


@pytest.mark.parametrize("part_number", ["AC254-100-A", "AL2550-A"])
@pytest.mark.parametrize("from_file", [True, False])
def test_an_imported_file_keeps_the_aperture_it_has(tmp_path, part_number, from_file):
    """A file with the vendor's file's aperture (an earlier Save ZMX, say), or with the stated
    one, is the catalogue lens, and as wide as in the file."""
    bench, lens = bench_with(part_number)
    entry = LENSES[part_number]
    lens.semi_aperture = entry.file_semi_aperture if from_file else entry.semi_aperture
    path = str(tmp_path / "lens.zmx")
    bench._tools.model.save_zmx(path)

    imported = OpticalModel()
    imported.load_zmx(path)

    (found,) = imported.state.lenses
    assert (found.vendor, found.part_number) == ("Thorlabs", part_number)
    assert found.semi_aperture == pytest.approx(lens.semi_aperture)


@pytest.mark.parametrize("from_file", [True, False])
def test_an_imported_rectangular_lens_keeps_its_rectangle(tmp_path, from_file):
    bench, lens = bench_with("LJ1144L1")
    entry = LENSES["LJ1144L1"]
    lens.rectangle_mm = entry.file_rectangle_mm if from_file else entry.rectangle_mm
    lens.semi_aperture = 0.5 * lens.rectangle_mm[1]
    path = str(tmp_path / "lens.zmx")
    bench._tools.model.save_zmx(path)

    imported = OpticalModel()
    imported.load_zmx(path)

    (found,) = imported.state.lenses
    assert found.part_number == "LJ1144L1"
    assert found.rectangle_mm == pytest.approx(lens.rectangle_mm)
    assert found.semi_aperture == pytest.approx(lens.semi_aperture)


def test_a_saved_design_keeps_its_apertures(tmp_path):
    """Designs made before #145 do not change when opened."""
    bench, lens = bench_with("AC254-100-A")
    lens.semi_aperture = 12.7
    path = tmp_path / "old.raycrafter"
    bench._tools.model.save_project(path)

    opened = OpticalModel()
    opened.load_project(path)

    assert opened.state.lenses[0].semi_aperture == 12.7
