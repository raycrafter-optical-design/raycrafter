"""The parts list (#594): what to buy for a design, and the text copied and saved."""

import csv
import io

import anyio
import pytest

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core import diode_windows
from raycrafter.core.model import OpticalModel
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.parts_list import (
    BLACK_BOX_MAKERS,
    COLUMNS,
    FAMILY_NAMES,
    OTHER_HEADING,
    OrderRow,
    OtherRow,
    PartsList,
    csv_text,
    element_texts,
    link_for,
    parts_list,
    printed_number,
    tab_separated_text,
)
from raycrafter.core.state import LensCoating
from raycrafter.mcp_server.server import build_server
from raycrafter.report.html_report import build_report_html

SINGLET = "LA1509-A"
DOUBLET = "AC254-100-A"
DISCONTINUED_LENS = "AC508-200-A"


def listed(model: OpticalModel) -> PartsList:
    return parts_list(model.state, model.catalog)


def empty_model() -> OpticalModel:
    return OpticalModel(empty=True)


def test_equal_lenses_are_one_row_with_a_quantity_in_bench_order():
    model = empty_model()
    for part_number in (DOUBLET, SINGLET, DOUBLET):
        model.add_lens(part_number)

    rows = listed(model).to_order

    assert [(row.quantity, row.part_number, row.elements) for row in rows] == [
        (2, DOUBLET, (0, 2)),
        (1, SINGLET, (1,)),
    ]
    assert rows[0].supplier == "Thorlabs"
    assert rows[0].link == f"https://www.thorlabs.com/thorproduct.cfm?partnumber={DOUBLET}"


def test_a_part_met_again_on_a_return_pass_is_counted_once():
    model = empty_model()
    model.add_lens(DOUBLET)
    model.add_mirror(incidence_deg=0.0)
    model.send_light_back(1)
    assert len(model.state.elements) == 3  # the lens, the mirror and the lens again

    parts = listed(model)

    assert [(row.quantity, row.elements) for row in parts.to_order] == [(1, (0,))]
    assert [row.elements for row in parts.not_to_order] == [(1,)]


def test_a_cube_given_by_size_and_glass_is_not_to_be_ordered():
    bench = Bench(empty=True)
    bench.add_beam_splitter_cube(size_mm=25.0, material="N-BK7")

    (row,) = bench.parts_list().not_to_order

    assert row.glass == "N-BK7" and "size and glass" in row.reason
    assert bench.parts_list().to_order == ()


def test_a_cage_cube_and_a_scanner_pair_are_one_unit_each():
    bench = Bench(empty=True)
    bench.add_instrument("cage_cube")
    bench.add_scanner("GVS002")

    rows = {row.part_number: row for row in bench.parts_list().to_order}

    assert rows["DFM1/M"].quantity == 1 and rows["DFM1/M"].supplier == "Thorlabs"
    assert rows["DFM1/M"].link.endswith("partnumber=DFM1%2FM")
    assert rows["GVS002"].quantity == 1 and len(rows["GVS002"].elements) == 2


def test_two_cubes_and_two_scanners_of_one_kind_are_two():
    bench = Bench(empty=True)
    for _ in range(2):
        bench.add_instrument("cage_cube")
        bench.add_scanner("GVS002")

    quantities = {row.part_number: row.quantity for row in bench.parts_list().to_order}

    assert quantities == {"DFM1/M": 2, "GVS002": 2}


def test_a_named_detector_is_to_be_ordered_and_a_custom_one_is_not():
    model = empty_model()
    model.add_lens(DOUBLET)
    model.set_detector(part_number="PDA45")

    detector = listed(model).to_order[-1]

    assert (detector.supplier, detector.part_number, detector.elements) == ("Thorlabs", "PDA45", ())
    model.set_detector(part_number="custom")
    assert listed(model).not_to_order[-1].description == "Detector"


def test_a_discontinued_lens_is_marked_and_no_replacement_is_guessed():
    model = empty_model()
    model.add_lens(DISCONTINUED_LENS)

    (row,) = listed(model).to_order

    assert row.discontinued and row.replacement is None


def test_a_user_part_of_no_catalogue_lens_is_not_to_be_ordered(tmp_path):
    model = empty_model()
    model.parts_folder = tmp_path
    model.add_lens(SINGLET)
    model.save_user_part(0, "My lens", vendor="Newport", part_number="KPX100")
    model.state.elements = []
    (saved,) = model.user_part("My lens").elements
    saved.z = 50.0  # a part is saved with its front at 0
    model.insert_element(saved)

    parts = listed(model)

    assert parts.to_order == ()
    (row,) = parts.not_to_order
    assert "Newport KPX100" in row.reason
    assert row.glass == "N-BK7" and 99.0 < row.focal_length_mm < 101.0


def test_a_zmx_lens_that_matches_no_catalogue_part_is_not_to_be_ordered(tmp_path):
    model = empty_model()
    lens = model.add_lens(SINGLET)
    lens.vendor, lens.part_number = None, "Unknown glass"
    lens.surfaces[0].radius *= 1.1  # no catalogue lens has this shape
    path = str(tmp_path / "unmatched.zmx")
    model.save_zmx(path)
    model.load_zmx(path)

    parts = listed(model)

    assert parts.to_order == ()
    assert "Matches no catalogue part" in parts.not_to_order[0].reason


def test_an_ideal_lens_gives_its_focal_length_and_diameter():
    model = empty_model()
    model.insert_element(model.make_paraxial_lens(100.0, 50.0))

    (row,) = listed(model).not_to_order

    assert row.focal_length_mm == 100.0 and row.size == "\u230050.8 mm"


def test_the_window_of_a_laser_diode_comes_with_the_diode():
    model = empty_model()
    model.add_lens("C230TMD-B")

    parts = listed(model)

    assert [row.part_number for row in parts.to_order] == ["C230TMD-B"]
    assert "laser diode" in parts.not_to_order[0].reason


def test_an_edmund_number_is_written_as_edmund_prints_it():
    model = empty_model()
    model.add_lens("08068")

    (row,) = listed(model).to_order

    assert (row.part_number, row.catalogue_number) == ("#08-068", "08068")
    assert row.link.endswith("criteria=%2308-068")
    assert "#08-068" in csv_text(listed(model))
    assert printed_number("Edmund Optics", "32064000") == "32064000"
    assert printed_number("Thorlabs", "12345") == "12345"


def test_every_family_of_the_catalogue_has_a_name_for_one_part():
    families = {entry.family for entry in empty_model().catalog.values()}

    assert families - set(FAMILY_NAMES) == set()


def test_a_description_names_one_part_and_begins_with_a_capital():
    model = empty_model()
    model.add_lens(SINGLET)
    model.set_detector(part_number="PDA45")

    lens, detector = listed(model).to_order

    assert lens.description.startswith("Plano-convex lens, ")
    assert detector.description.startswith("Silicon photomultiplier (SiPM)")
    assert element_texts(detector.elements) == "detector"


def test_links_are_only_for_suppliers_that_were_seen_to_work():
    assert link_for("Edmund Optics", "08068").endswith("criteria=08068")
    assert link_for("ScannerMAX", "Saturn 5B-5mm") is None


def example_list() -> PartsList:
    order = OrderRow(
        2, "Maker, Inc.", '=cmd|"x"', "x", "-1 lens\twith\na break", (0, 1), "http://a"
    )
    other = OtherRow(1, "@name", (2,), 100.0, "\u230025 mm", "N-BK7", "+1 reason")
    return PartsList((order,), (other,))


def test_csv_quotes_fields_and_keeps_formulas_as_text():
    rows = list(csv.reader(io.StringIO(csv_text(example_list()), newline="")))

    assert rows[0] == list(COLUMNS)
    assert rows[1][:5] == ["2", "Maker, Inc.", '\'=cmd|"x"', "'-1 lens\twith\na break", "0, 1"]
    assert rows[2:4] == [[], [OTHER_HEADING]]
    assert rows[4][3].startswith("'@name") and rows[4][5] == "'+1 reason"


def test_copied_text_is_one_line_for_each_row_with_a_header():
    lines = tab_separated_text(example_list()).splitlines()

    assert lines[0].split("\t") == list(COLUMNS)
    assert len(lines) == 5  # header, part, blank, heading, other part
    assert len(lines[1].split("\t")) == len(COLUMNS)


def test_the_agents_tool_and_the_report_list_the_same_parts():
    model = empty_model()
    model.add_lens(DOUBLET)

    result = DesignTools(model).get_parts_list()

    assert result["to_order"][0]["part_number"] == DOUBLET
    assert "Mounts" in result["note"]
    tools = [tool.name for tool in anyio.run(build_server().list_tools)]
    assert "get_parts_list" in tools
    report = build_report_html(model)
    assert 'id="card-parts_list"' in report and f"partnumber={DOUBLET}" in report


# ------------------------------------------------------- found by the review of #594


def test_equal_lenses_of_a_zmx_file_are_one_row_whichever_way_round(tmp_path):
    """The import numbers the lenses it does not know, and gives each its surfaces as it stands."""
    model = empty_model()
    for _ in range(2):
        lens = model.add_lens(SINGLET)
        lens.vendor, lens.part_number = None, "Unknown glass"
        lens.surfaces[0].radius *= 1.1
    model.flip_lens(1)
    path = str(tmp_path / "two.zmx")
    model.save_zmx(path)
    model.load_zmx(path)
    first, second = model.state.elements
    assert first.name != second.name and first.surfaces != second.surfaces

    (row,) = listed(model).not_to_order

    assert (row.quantity, row.description, row.elements) == (2, "Imported lens", (0, 1))


def test_lenses_that_differ_only_in_shape_or_coating_are_not_equal():
    model = empty_model()
    for _ in range(3):
        lens = model.add_lens(SINGLET)
        lens.vendor, lens.part_number = None, "Mine"
    model.state.elements[1].surfaces[0].radius *= 1.001
    model.set_lens_coating(2, LensCoating("MgF2", 550.0))

    rows = listed(model).not_to_order

    assert [row.quantity for row in rows] == [1, 1, 1]
    assert "MgF2" in rows[2].reason


def test_windows_of_other_coatings_are_not_equal_and_say_so():
    model = empty_model()
    for z, coating in ((10.0, "Uncoated"), (30.0, "Thorlabs A"), (50.0, "Thorlabs A")):
        model.insert_element(model.make_window(z=z, coating=coating))

    plain, coated = listed(model).not_to_order

    assert (plain.quantity, coated.quantity) == (1, 2)
    assert "uncoated" in plain.reason and "Thorlabs A" in coated.reason


def test_cubes_that_share_the_light_otherwise_are_told_apart():
    bench = Bench(empty=True)
    bench.add_beam_splitter_cube(size_mm=25.0)
    bench.add_beam_splitter_cube(size_mm=25.0, kind="polarising")

    split, polarising = bench.parts_list().not_to_order

    assert "50% turned" in split.reason and "polarising" in polarising.reason


@pytest.mark.parametrize(
    ("part", "insert", "name", "size"),
    [
        ("C4W", "mirror", "Fold mirror", "\u230025.4 mm"),
        ("C4W", "dichroic_passes", "Dichroic", "\u230025.4 mm, 1 mm thick"),
        ("DFM1/M", "dichroic_reflects", "Dichroic", "25 x 36 mm"),
        ("DFM1/M", "dichroic_passes", "Dichroic", "25 x 36 mm, 1 mm thick"),
    ],
)
def test_the_optic_of_a_cage_cube_is_listed_in_the_size_the_cube_takes(part, insert, name, size):
    """It is traced wider, as wide as the cube's bore needs."""
    bench = Bench(empty=True)
    bench.add_instrument("cage_cube", part=part, insert=insert)

    (optic,) = bench.parts_list().not_to_order

    assert (optic.description, optic.size, optic.elements) == (name, size, (1,))
    assert part in optic.reason


def test_a_cage_cube_and_a_splitter_cube_met_twice_are_counted_once():
    bench = Bench(empty=True)
    bench.add_instrument("cage_cube", insert="dichroic_passes")
    bench.add_beam_splitter_cube(size_mm=25.0)
    bench.add_mirror(incidence_deg=0.0)
    elements = len(bench.elements)
    bench.send_light_back(elements - 1)
    assert len(bench.elements) > elements

    parts = bench.parts_list()

    assert [row.quantity for row in parts.to_order] == [1]
    assert [row.quantity for row in parts.not_to_order] == [1, 1, 1]  # dichroic, cube, mirror


def test_the_catalogue_number_of_a_black_box_finds_it_again():
    model = empty_model()
    model.set_field_value(0, "wavelength_nm", 900.0)
    model.add_lens("Thorlabs SL50-2P2")

    (row,) = listed(model).to_order

    assert (row.supplier, row.part_number) == ("Thorlabs", "SL50-2P2")
    assert model.catalog.get(row.catalogue_number) is not None


def test_every_black_box_names_a_maker_the_list_knows():
    entries = [entry for entry in empty_model().catalog.values() if entry.vendor == "Whitebox"]

    for entry in entries:
        assert entry.part_number.startswith(tuple(f"{maker} " for maker in BLACK_BOX_MAKERS))


def test_a_lens_whose_catalogue_entry_is_gone_says_what_it_was():
    model = empty_model()
    model.add_lens(SINGLET).part_number = "LA0000-A"

    parts = listed(model)

    assert parts.to_order == ()
    assert "Thorlabs LA0000-A, which is not in the catalogue" in parts.not_to_order[0].reason


def test_a_family_with_no_name_for_one_part_keeps_the_catalogues(monkeypatch):
    monkeypatch.delitem(FAMILY_NAMES, "Plano-convex lenses")
    model = empty_model()
    model.add_lens(SINGLET)

    assert listed(model).to_order[0].description.startswith("Plano-convex lenses, f = ")


def test_two_equal_objectives_are_one_row_and_the_eye_is_not_listed():
    model = empty_model()
    for z in (100.0, 300.0):
        model.insert_element(model.make_objective(AplanaticObjective(9.0, 0.5), z))
    assert [row.quantity for row in listed(model).not_to_order] == [2]

    bench = Bench(empty=True)
    bench.add_instrument("refractor", eyepiece="plossl", eyepiece_view="eye")
    names = [row.description for row in bench.parts_list().not_to_order]
    assert len(names) == 3 and "Ideal lens" not in names  # two lenses and the eyepiece


def test_the_window_in_an_aspheres_file_is_looked_for_once(monkeypatch):
    model = empty_model()
    for _ in range(4):
        model.add_lens("C230TMD-B")
    calls = []
    real = diode_windows.diode_window
    monkeypatch.setattr(
        diode_windows, "diode_window", lambda entry: calls.append(entry) or real(entry)
    )

    parts = listed(model)

    assert [row.quantity for row in parts.not_to_order] == [4]
    assert len(calls) == 1


def test_a_pasted_cell_runs_no_formula_and_takes_in_no_other_cell():
    row = OtherRow(1, "", (0,), None, "", "", "\n =1+1")
    quoted = OrderRow(1, '"Best" lenses', "1", "1", "a", (0,))

    cells = [
        line.split("\t") for line in tab_separated_text(PartsList((quoted,), (row,))).splitlines()
    ]

    assert cells[1][1] == '"""Best"" lenses"'
    assert cells[4][5] == "'=1+1"


def test_the_cousa_from_its_published_lenses_is_the_product_its_black_box_is():
    model = empty_model()
    model.set_field_value(0, "wavelength_nm", 920.0)
    model.add_lens("Cousa (published lenses)")
    model.add_lens("Pacific Optica Cousa")

    (row,) = listed(model).to_order

    assert (row.supplier, row.part_number, row.quantity) == ("Pacific Optica", "Cousa", 2)
    assert not listed(model).not_to_order
