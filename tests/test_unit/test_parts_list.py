"""The parts list (#594): what to buy for a design, and the text copied and saved."""

import csv
import io

import anyio

from raycrafter import Bench
from raycrafter.control.tools import DesignTools
from raycrafter.core.model import OpticalModel
from raycrafter.core.parts_list import (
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
