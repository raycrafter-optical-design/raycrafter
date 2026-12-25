"""Lenses their maker no longer sells: Thorlabs' discontinued Ø2" achromats.

They are listed as "Discontinued", stay usable, and are offered after the lenses still sold.
"""

import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import OpticalModel
from raycrafter.gui.bench_viewer import part_details
from raycrafter.lenscatalog import thorlabs, vendors
from raycrafter.lenscatalog.selection import group_for_tree, search_catalog

DISCONTINUED_PARTS = {
    "AC508-200-A",
    "AC508-200-B",
    "AC508-200-C",
    "AC508-250-A",
    "AC508-250-B",
    "AC508-250-C",
    "AC508-300-A",
    "AC508-300-B",
    "AC508-300-C",
    "AC508-400-A",
    "AC508-400-B",
    "AC508-400-C",
    "AC508-500-A",
    "AC508-500-B",
    "AC508-500-C",
}


@pytest.fixture(scope="module")
def lenses():
    return thorlabs.load_lenses()


def test_the_discontinued_thorlabs_lenses(lenses):
    assert {part for part, entry in lenses.items() if entry.discontinued} == DISCONTINUED_PARTS


def test_they_are_listed_coated_and_sized_as_other_ac508_lenses(lenses):
    old, current = lenses["AC508-300-C"], lenses["AC508-150-C"]

    assert old.category == current.category and old.family == current.family
    assert old.coating == current.coating == "C: 1050-1700 nm"
    assert old.coating_range_nm == current.coating_range_nm
    assert old.reflectance_bands == current.reflectance_bands
    assert old.outer_diameter_mm == current.outer_diameter_mm == 50.8
    assert old.clear_diameter_mm == current.clear_diameter_mm
    assert old.mount_type == current.mount_type
    assert old.focal_length == pytest.approx(301.4)


def test_a_record_without_the_field_is_still_sold():
    record = {
        "zmx": "",
        "max_clear_diameter_mm": 25.4,
        "efl_mm": 100.0,
        "category": "Achromats",
        "family": "Achromatic doublets",
        "coating": "A",
        "description": "",
        "mechanical_diameter_mm": None,
    }

    assert not thorlabs.entry_from_lens_record("AC1", record).discontinued
    marked = thorlabs.entry_from_lens_record("AC1", {**record, "discontinued": True})
    assert marked.discontinued


def test_search_offers_the_lenses_still_sold_first(lenses):
    found = search_catalog(lenses.values(), "achromat", 295.0, 305.0, min_diameter_mm=50.0)

    marks = [entry.discontinued for entry in found]
    assert True in marks and False in marks
    assert marks == sorted(marks)
    assert "AC508-300-C" in [entry.part_number for entry in found]


def test_a_search_for_the_part_number_is_not_cut_short_by_the_lenses_still_sold(lenses):
    found = search_catalog(lenses.values(), "ac508")
    focal_lengths_mm = [entry.focal_length for entry in found]
    assert focal_lengths_mm == sorted(focal_lengths_mm)  # the discontinued ones among the others

    tools = DesignTools(OpticalModel(empty=True))
    named = tools.search_lenses("AC508-200")
    assert named["total_matches"] == named["discontinued_matches"] == 3
    assert {lens["part_number"] for lens in named["lenses"]} == {
        "AC508-200-A",
        "AC508-200-B",
        "AC508-200-C",
    }

    # With no part number they come last, and may be past the limit: the result says there are some.
    offered = tools.search_lenses("achromat", 195.0, 205.0, limit=5)
    assert not any(lens.get("discontinued") for lens in offered["lenses"])
    assert offered["discontinued_matches"] == 3


def test_the_400_mm_lenses_have_the_focal_length_thorlabs_states(lenses):
    # Thorlabs' drawings 7426-E0W (at 855 nm) and 7468-E0W (at 1330 nm), not the nominal 400 mm.
    assert lenses["AC508-400-B"].focal_length == pytest.approx(397.0)
    assert lenses["AC508-400-C"].focal_length == pytest.approx(402.7)


def test_replacements_still_sold_are_listed_first(lenses):
    chosen = [lenses["AC508-200-A"], lenses["ACT508-200-A"], lenses["ACT508-250-A"]]

    def listed(**options):
        [by_size] = group_for_tree(chosen, **options).values()
        return [entry.part_number for entry in by_size[50.8]]

    assert listed() == ["AC508-200-A", "ACT508-200-A", "ACT508-250-A"]
    assert listed(current_first=True) == ["ACT508-200-A", "ACT508-250-A", "AC508-200-A"]


def test_agents_are_told():
    tools = DesignTools(OpticalModel(empty=True))

    [found] = tools.search_lenses("AC508-300-C")["lenses"]
    assert found["discontinued"] is True
    assert tools.get_lens("AC508-300-C")["discontinued"] is True
    assert "discontinued" not in tools.get_lens("AC508-150-C")

    old = tools.add_lens("AC508-300-C")["elements"][0]
    assert old["discontinued"] is True
    assert tools.add_lens("AC508-150-C")["elements"][1]["discontinued"] is False


def test_scripts_and_the_bench_list_say_so():
    bench = Bench(empty=True)
    assert [entry.discontinued for entry in bench.search_lenses("AC508-300-C")] == [True]

    bench.add_lens("AC508-300-C")
    bench.add_lens("AC508-150-C")

    assert [element.discontinued for element in bench.elements] == [True, False]
    old, current = bench.state().elements
    assert "Discontinued" in part_details(old, 301.4)
    assert "Discontinued" not in part_details(current, 150.2)
    assert not vendors.is_discontinued("Imported lens", None)


@pytest.mark.parametrize("part_number", sorted(DISCONTINUED_PARTS))
def test_an_imported_zmx_file_names_the_lens(tmp_path, lenses, part_number):
    # The catalogue's text is Thorlabs' own file for the part.
    zmx_path = tmp_path / "lens.zmx"
    zmx_path.write_text(lenses[part_number].zmx_text, encoding="utf-8")
    bench = Bench(empty=True)

    bench.load_zmx(str(zmx_path))

    [element] = bench.elements
    assert (element.vendor, element.part_number) == ("Thorlabs", part_number)
    assert element.discontinued
    assert element.clear_diameter_mm == pytest.approx(50.8)
