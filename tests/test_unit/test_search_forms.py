"""The forms of the lens searches (#593), and the plain data of their reports."""

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import raycrafter
from raycrafter.core import search_forms as forms
from raycrafter.core.better_lens_form import better_lens_form
from raycrafter.core.collection_adapter import scene_of, sketch_of
from raycrafter.core.collection_scene import ANY_CUBE, CageCube
from raycrafter.core.dispersion import broadened_pulse_fs
from raycrafter.core.folded_drawing import FoldedDrawing
from raycrafter.core.scan_relay_form import scan_and_tube_form
from raycrafter.core.search_form import AT_LEAST, AT_MOST, HELD, NUMBER, WITHIN, wavelengths_of
from raycrafter.core.search_report import (
    FOUND,
    Adjustment,
    Fact,
    Length,
    LensCount,
    Measure,
    Part,
    ReportedDesign,
    SearchReport,
    report_from_plain,
    report_to_plain,
)
from raycrafter.core.source_forms import collimator_form, imaging_form

LINE = (np.array([0.0, 1.0, math.nan]), np.array([2.0, 3.0, math.nan]))
DRAWING = FoldedDrawing(
    elements=[],
    rays=[[LINE]],
    axis=LINE,
    source=[LINE],
    image=None,
    detector=None,
    housing=[],
    in_side_plane=True,
)
ALL_FORMS = [
    forms.tube_lens_form(),
    forms.scan_lens_form(),
    forms.expander_form(),
    scan_and_tube_form(),
    scan_and_tube_form(to_mirror=True),
    forms.onto_detector_form(sketch_of),
    collimator_form(),
    imaging_form(),
    better_lens_form(
        ((0, "LA1131-A"), (1, "AC508-150-A")),
        1,
        {"relay": "make an image", "focus": "bring the light to a focus"},
        "relay",
        {"relay": -2.0},
        300.0,
        "555 nm",
        DRAWING,
        "",
    ),
]


@pytest.mark.parametrize("form", ALL_FORMS, ids=lambda form: form.key)
def test_every_form_can_be_searched_with_as_it_starts(form):
    values = form.starting_values()
    assert form.problem(values) == ("", "")
    assert form.asked(values) and form.folded(values) and form.outlook(values)
    assert form.sketch(values) is not None
    keys = [row.key for row in form.every_row]
    assert len(keys) == len(set(keys))
    assert set(form.hints(values)) <= set(keys)


@pytest.mark.parametrize("form", ALL_FORMS, ids=lambda form: form.key)
def test_every_form_has_the_limits_that_all_share(form):
    keys = {row.key for row in form.every_row}
    # A relay's free space is that in front of the objective or the next mirror: always kept, so a
    # row of its own
    free = "room" if form.key in (forms.SCAN_AND_TUBE, forms.MIRROR_RELAY) else forms.FREE_SPACE
    assert {"makers", free, forms.PULSE} <= keys
    assert ("coating" in keys) == (form.key != forms.BETTER_LENS)  # its engine has no such choice


def test_a_pulse_limit_is_the_dispersion_that_stretches_a_pulse_to_it():
    limit = forms.greatest_gdd_fs2(100.0, 120.0)
    assert broadened_pulse_fs(100.0, limit) == pytest.approx(120.0)
    assert forms.greatest_gdd_fs2(100.0, 100.0) == 0.0


@pytest.mark.parametrize(
    ("changes", "row"),
    [
        ({"from_nm": 700.0, "to_nm": 600.0}, "colours"),
        ({"thorlabs": False, "edmund": False}, "makers"),
        ({"pulse": True, "pulse_fs": 100.0, "stretched_fs": 90.0}, forms.PULSE),
        ({"longest": 50.0}, "longest"),
    ],
)
def test_what_cannot_be_searched_for_is_said_at_its_row(changes, row):
    form = ALL_FORMS[0]
    where, why = form.problem({**form.starting_values(), **changes})
    assert where == row and why


def test_a_range_of_wavelengths_is_searched_at_its_ends_and_between():
    assert wavelengths_of({"from_nm": 450.0, "to_nm": 650.0}) == (450.0, 500.0, 550.0, 600.0, 650.0)
    assert wavelengths_of({"from_nm": 920.0, "to_nm": 920.0}) == (920.0,)


@pytest.mark.parametrize("form", ALL_FORMS[:-1], ids=lambda form: form.key)
def test_every_form_asks_for_a_range_of_wavelengths(form):
    """Not the last: a lens is swapped for the light that is on the bench."""
    values = form.starting_values()
    for_a_laser = (forms.SCAN_LENS, forms.EXPANDER, forms.SCAN_AND_TUBE, forms.MIRROR_RELAY)
    start = forms.LASER_NM if form.key in for_a_laser else forms.VISIBLE_NM
    assert (values["from_nm"], values["to_nm"]) == start
    one = {**values, "to_nm": values["from_nm"]}
    assert form.problem(one) == ("", "")
    assert "Only one wavelength" in dict(form.outlook(one))
    assert not any("Only one" in heading for heading, _words in form.outlook(values))


def test_a_report_comes_back_from_plain_data_as_it_was():
    design = ReportedDesign(
        "a",
        FOUND,
        (Part("LA1131-A", "Thorlabs", True, "singlet", "A", None),),
        0.9,
        0.8,
        None,
        DRAWING,
        1,
        (Fact("Length", "20 mm"),),
        (Adjustment("The camera", 1.0, 0.1),),
        lengths=(Length(0.0, 1.0, "1.0 mm"),),
        places=(("middle", 0.97), ("edge", 0.85)),
    )
    measure = Measure("Sharpness", "", 0.0, 1.0, words=((0.8, "sharp"),))
    report = SearchReport("asked", measure, (design,), lens_counts=(LensCount(1, "a"),))
    back = report_from_plain(report_to_plain(report))
    assert back.measure == measure and back.lens_counts == report.lens_counts
    again = back.designs[0]
    assert again.parts == design.parts and again.facts == design.facts
    assert again.adjustments == design.adjustments and again.lengths == design.lengths
    assert again.places == design.places
    np.testing.assert_array_equal(again.drawing.rays[0][0][1], LINE[1])


def test_a_measure_has_a_word_for_each_stretch_whichever_way_is_better():
    more = Measure("", "", 0, 1, words=((0.9, "very sharp"), (0.8, "sharp")))
    less = Measure("", "", 0, 9, words=((2, "fine"), (5, "poor")), higher_is_better=False)
    assert [more.word(each) for each in (0.95, 0.85, 0.5, None)] == ["very sharp", "sharp", "", ""]
    assert [less.word(each) for each in (1, 4, 8)] == ["fine", "poor", ""]


@pytest.mark.parametrize("cubes", [0, 1, 2])
@pytest.mark.parametrize("lenses", [2, 3, 4])
def test_the_drawing_onto_a_detector_has_what_is_searched_in_its_order(cubes, lenses):
    values = {**ALL_FORMS[5].starting_values(), "cubes": cubes, "most_lenses": lenses}
    drawn = sketch_of(values)
    order = sorted(
        [(lens.z, "lens") for lens in drawn.lenses] + [(c.z, "cube") for c in drawn.cubes]
    )
    searched = ["cube" if isinstance(p, CageCube) else "lens" for p in scene_of(values).parts]
    assert [what for _z, what in order] == searched
    edges = [(c.z - c.half_width, c.z + c.half_width) for c in drawn.cubes]
    assert all(
        before[1] <= after[0] + 1e-9 for before, after in zip(edges, edges[1:], strict=False)
    )
    assert not any(low < lens.z < high for lens in drawn.lenses for low, high in edges)
    assert len(drawn.housing) == 2  # above and below the axis


def test_the_drawings_name_the_objective_rear_focal_plane():
    for form in (ALL_FORMS[0], ALL_FORMS[3]):
        names = [plane.name for plane in form.sketch(form.starting_values()).planes]
        assert "objective rear focal plane" in names


def test_the_tube_lens_form_says_that_it_serves_a_scanning_microscope_and_what_is_not_checked():
    words = dict(ALL_FORMS[0].outlook(ALL_FORMS[0].starting_values()))
    assert "Not checked" in words["It serves a scanning microscope too"]


def test_the_objective_is_given_by_its_back_aperture():
    for form in (ALL_FORMS[0], ALL_FORMS[3]):
        assert "Back aperture diameter" in [row.name for row in form.rows]
    assert "back aperture 20 mm" in ALL_FORMS[0].asked(ALL_FORMS[0].starting_values())


@pytest.mark.parametrize("form", ALL_FORMS, ids=lambda form: form.key)
def test_every_number_says_how_strictly_it_is_held_to(form):
    for row in form.every_row:
        numbers = [box for box in row.boxes if box.kind == NUMBER]
        if not numbers or row.key == forms.COLOURS:  # a range says it itself: from, to
            assert not row.held, row.key
            continue
        by_a_box = {box.text for box in numbers} & {WITHIN, AT_MOST, AT_LEAST}
        if row.key == "scanner":  # the width of its mirror is what the scanner is, no wish
            assert not row.held
            continue
        if row.key.startswith("build_"):  # how far off in the builds: nothing is held to it
            assert not row.held, row.key
            continue
        by_a_box |= {name for box in row.boxes for _value, name in box.choices} & set(HELD)
        assert row.held in HELD or by_a_box, row.key
        assert not (row.held and by_a_box), row.key  # one word, not two
        assert not any(word in row.name for word in HELD), row.key


@pytest.mark.parametrize(
    ("lenses", "cubes", "cube", "time"),
    [
        (2, 1, "DFM1/M", "about 2 minutes"),
        (2, 0, "DFM1/M", "about 5 minutes"),  # hardly a pair is ruled out
        (4, 1, "DFM1/M", "about 9 minutes"),
        (4, 2, "DFM1/M", "about 15 minutes"),
        (5, 1, "DFM1/M", "about 20 minutes"),
        (5, 2, "DFM1/M", "about 25 minutes"),
        (3, 1, "DFM1/M", "about 5 minutes"),
        (2, 1, ANY_CUBE, "about 5 minutes"),
        (3, 1, ANY_CUBE, "about 20 minutes"),
        (4, 1, ANY_CUBE, "much longer, as every cube is tried"),  # never timed: no promise
        (3, 2, ANY_CUBE, "much longer, as every cube is tried"),
    ],
)
def test_the_time_onto_a_detector_grows_with_the_lenses_and_the_choice_of_cubes(
    lenses, cubes, cube, time
):
    form = ALL_FORMS[5]
    values = {**form.starting_values(), "most_lenses": lenses, "cubes": cubes, "cube": cube}
    assert f"It takes {time}" in dict(form.outlook(values))
    assert form.problem(values) == ("", "")


@pytest.mark.parametrize("form", ALL_FORMS[:6], ids=lambda form: form.key)
def test_every_number_of_lenses_that_a_form_offers_has_its_time(form):
    (box,) = next(row for row in form.rows if row.key == "lenses").boxes
    for count, _name in box.choices:
        values = {**form.starting_values(), "most_lenses": count}
        says = " ".join(line[0] for line in form.outlook(values))
        assert "It takes" in says and "minute" in says, count


def test_two_lenses_behind_a_small_guide_take_longer():
    form = ALL_FORMS[5]
    values = {**form.starting_values(), "most_lenses": 2, "source_mm": 2.0, "aperture": 0.3}
    assert "It takes 2 to 3 minutes" in dict(form.outlook(values))


def test_four_lenses_are_not_offered_with_every_pair_of_cubes():
    form = ALL_FORMS[5]
    values = {**form.starting_values(), "most_lenses": 4, "cubes": 2, "cube": ANY_CUBE}
    row, why = form.problem(values)
    assert row == "lenses" and "takes hours" in why


@pytest.mark.parametrize("lenses", [2, 3, 5])
@pytest.mark.parametrize("space", [None, "before", "between", "behind"])
@pytest.mark.parametrize(("focal_mm", "to_lens_mm"), [(50, 35), (50, 1), (50, 100), (10, 500)])
def test_the_scan_lens_is_drawn_telecentric_with_the_scanner_in_its_front_focal_plane(
    lenses, space, focal_mm, to_lens_mm
):
    values = {
        **ALL_FORMS[1].starting_values(),
        "focal_mm": float(focal_mm),
        "to_lens_mm": float(to_lens_mm),
        "most_lenses": lenses,
        forms.FREE_SPACE: space is not None,
        "free_where": space or "before",
    }
    drawn = ALL_FORMS[1].sketch(values)
    slope = np.tan(np.radians(values["angle_deg"]))
    edge, middle, other = (
        [ray.points for ray in drawn.rays if ray.colour == 1][n] for n in range(3)
    )
    # The middle ray is level behind the lenses, at the height that the focal length gives
    assert middle[0] == (0.0, 0.0)
    assert middle[-1][1] == pytest.approx(middle[-2][1]) == pytest.approx(focal_mm * slope)
    assert edge[-1][1] == pytest.approx(other[-1][1])  # a focus
    assert len(drawn.lenses) == lenses and middle[-1][0] > drawn.lenses[-1].z
    # The only length marked is to the first glass; the focal length is a name
    (length,) = [span for span in drawn.spans if not span.is_space]
    assert length.end == drawn.lenses[0].z >= to_lens_mm and "f =" not in length.text
    assert drawn.names[0].text == f"f = {focal_mm} mm"


@pytest.mark.parametrize("lenses", [1, 2, 3])
def test_the_tube_lens_is_drawn_with_the_focal_length_asked_for(lenses):
    drawn = ALL_FORMS[0].sketch({**ALL_FORMS[0].starting_values(), "most_lenses": lenses})
    rays = [ray.points for ray in drawn.rays if ray.colour == 0]
    height, (last_z, last), (image_z, _focus) = rays[2][0][1], rays[2][-2], rays[2][-1]
    assert height / (last / (image_z - last_z)) == pytest.approx(200.0)
    assert not any("f =" in span.text for span in drawn.spans)


@pytest.mark.parametrize("form", ALL_FORMS[:6], ids=lambda form: form.key)
def test_a_line_under_the_number_of_lenses_helps_to_choose(form):
    """What to start with, and for any other number what it costs in time."""
    row = next(row for row in form.rows if row.key == "lenses")
    (box,) = row.boxes
    assert row.words_below
    for count, _name in box.choices:
        values = {**form.starting_values(), "most_lenses": count}
        words = form.hints(values)["lenses"]
        assert len(words) < 130  # two lines beside the drawing
        if count == box.start:
            assert words.startswith(f"{count} is a good start")
        else:
            assert "minutes" in words or "hours" in words or "minute" in words


def test_a_quantity_that_two_searches_ask_for_has_one_name_sign_and_unit():
    """The beam on the scanning mirror, the angle either side of the axis and the back aperture."""
    named: dict[str, set[tuple[str, str]]] = {}
    for form in ALL_FORMS[:5]:  # the other two ask for none of these
        for row in form.every_row:
            for box in row.boxes:
                if box.kind == NUMBER and box.key in ("angle_deg", "beam_mm", "back_mm"):
                    quantity = box.key
                    if box.key == "beam_mm" and form.key == forms.TUBE_LENS:
                        quantity = "back_mm"  # the tube lens's beam fills the back aperture
                    named.setdefault(quantity, set()).add((box.sign, box.unit))
                    if quantity != "angle_deg":
                        named[quantity].add(("name", row.name))
    assert named == {
        "angle_deg": {("\u00b1 ", "\u00b0")},
        "beam_mm": {("", " mm"), ("name", forms.BEAM_DIAMETER)},
        "back_mm": {("", " mm"), ("name", forms.BACK_APERTURE)},
    }


@pytest.mark.parametrize("form", ALL_FORMS[:5], ids=lambda form: form.key)
def test_a_form_says_how_long_any_coating_takes(form):
    (box,) = next(row for row in form.every_row if row.key == "lenses").boxes
    for count, _name in box.choices:
        said = []
        for any_coating in (False, True):
            values = {**form.starting_values(), "most_lenses": count, "any_coating": any_coating}
            said.append(
                next(head for head, _ in form.outlook(values) if head.startswith("It takes"))
            )
        assert "minutes" in said[1] and said[0] != said[1]
    coating = next(row for row in form.every_row if row.key == "coating")
    assert "longer" in coating.hint


def test_no_text_beside_a_value_says_either_way():
    """Read out of the source: every string that is not a docstring."""
    found = []
    for path in Path(raycrafter.__file__).parent.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        }
        found += [
            f"{path.name}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and "either way" in node.value
        ]
    assert not found
