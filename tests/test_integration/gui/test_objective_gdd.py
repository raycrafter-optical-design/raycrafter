"""A datasheet objective's own losses and pulse stretching are not known: every place that shows
the transmission or the GDD says that it is not counted, and only there."""

from __future__ import annotations

import pytest

from raycrafter.api import Bench
from raycrafter.core import OpticalModel
from raycrafter.core.transmission import compute_transmission
from raycrafter.gui.collection_readout import CollectionReadout
from raycrafter.gui.glass_dialog import GlassDialog
from raycrafter.gui.glass_readout import GlassReadout
from raycrafter.report.comparison_metrics import OBJECTIVE_LEFT_OUT, design_metrics
from raycrafter.report.glass_report import glass_cards, glass_chips
from raycrafter.report.html_report import build_report_html

SENTENCE = "The objective's own pulse stretching is not known and not counted"
LOSSES = "The objective's own losses are not known and not counted"
TUBE_LENS = "AC508-200-A"
COUSA = "Cousa (published lenses)"


def bench_with_objective(kind: str, marked: bool = False) -> Bench:
    """A first lens (a datasheet objective, an ideal lens or one built from a catalogue lens) and a
    catalogue lens behind it. ``marked`` puts the catalogue lens in front instead and marks the
    other as the back aperture, so that (with beams) it is the objective."""
    bench = Bench(empty=True)
    if marked:
        bench.add_lens(TUBE_LENS)
    if kind == "datasheet":
        bench.add_objective(9.0, 0.8)
    elif kind == "ideal":
        bench.add_paraxial_lens(9.0)
    else:
        bench.add_lens("AC254-050-A")
    if marked:
        bench.set_back_aperture(1)
    else:
        bench.add_lens(TUBE_LENS)
    return bench


def readout_of(bench: Bench) -> GlassReadout:
    readout = GlassReadout(lambda: bench._tools.model)
    readout.refresh()
    return readout


@pytest.mark.parametrize("kind", ["datasheet", "ideal", "lenses"])
def test_the_dispersion_names_only_a_datasheet_objective(kind):
    bench = bench_with_objective(kind)
    result = bench.dispersion()
    agent = bench._tools.get_dispersion()
    said = [note for note in result.notes if SENTENCE in note]
    assert agent["objectives_not_counted"] == result.objectives_not_counted
    if kind == "datasheet":
        assert result.objectives_not_counted == ["Objective f=9 mm NA 0.8"]
        assert said == [f"{SENTENCE} (Objective f=9 mm NA 0.8)"] and said[0] in agent["notes"]
        assert SENTENCE in " ".join(bench.dispersion_spectrum().notes)
        assert not any("contain no glass" in note for note in result.notes)
    else:
        assert result.objectives_not_counted == [] and said == []
        assert any("contain no glass" in note for note in result.notes) == (kind == "ideal")


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("kind", ["datasheet", "ideal", "lenses"])
def test_the_footer_says_it_once_for_transmission_and_gdd(application, kind, marked):
    readout = readout_of(bench_with_objective(kind, marked))
    text = readout.text()
    # A marked lens that is no datasheet objective is left out of the transmission only, as before
    expected = kind == "datasheet" or marked
    assert text.lower().count("objective not counted") == int(expected)
    assert text.startswith("Objective not counted:   Glass/coatings") == (kind == "datasheet")
    if kind == "lenses" and marked:
        assert "% (objective not counted)   GDD" in text
    assert (SENTENCE in readout.toolTip()) == (kind == "datasheet")
    assert (LOSSES in readout.toolTip()) == (kind == "datasheet")


def test_the_footer_has_nothing_to_say_of_ideal_lenses_alone(application):
    bench = Bench(empty=True)
    bench.add_paraxial_lens(9.0)
    bench.add_paraxial_lens(180.0)
    assert readout_of(bench).isHidden()


def test_a_cousa_is_left_out_of_the_transmission_alone(application):
    bench = Bench(empty=True)
    bench.add_lens(TUBE_LENS)
    bench.add_lens(COUSA)
    bench.set_back_aperture(1)
    text = readout_of(bench).text()
    assert "(objective not counted)   GDD" in text and text.endswith("fs²")
    assert bench.dispersion().objectives_not_counted == []
    assert bench.transmission().objectives_not_counted == []


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("kind", ["datasheet", "ideal"])
def test_scripts_and_agents_are_told_and_the_number_is_unchanged(kind, marked):
    bench = bench_with_objective(kind, marked)
    result = bench.transmission()
    agent = bench._tools.get_transmission()
    names = ["Objective f=9 mm NA 0.8"] if kind == "datasheet" else []
    assert result.objectives_not_counted == names == agent["objectives_not_counted"]
    assert any(LOSSES in note for note in agent["notes"]) == (kind == "datasheet")
    assert any("lose nothing" in note for note in result.notes) == (kind == "ideal")
    # Nothing was counted for it before: the design with the catalogue lens alone passes as much
    alone = Bench(empty=True)
    alone.add_lens(TUBE_LENS)
    assert result.total == pytest.approx(alone.transmission().total, abs=1e-12)


def test_the_number_with_and_without_the_objective_is_the_same():
    state = bench_with_objective("datasheet", True)._tools.model.state
    assert compute_transmission(state, leave_out={0, 1}).objectives_not_counted
    assert compute_transmission(state).total == pytest.approx(
        compute_transmission(state, leave_out={1}).total, abs=1e-12
    )


@pytest.mark.parametrize("kind", ["datasheet", "ideal"])
def test_the_report_and_the_comparison_say_it_for_the_transmission(kind):
    model: OpticalModel = bench_with_objective(kind)._tools.model
    expected = kind == "datasheet"
    result = model.compute_transmission()
    chips = dict(glass_chips(result, model.compute_dispersion()))
    assert ("Glass and coating transmission (objective not counted)" in chips) == expected
    card = next(card for card in glass_cards(model) if card["key"] == "transmission")
    assert ("the objective not counted" in card["subtitle_html"]) == expected
    assert ("<td>not counted</td>" in card["body"]) == expected
    assert (OBJECTIVE_LEFT_OUT in design_metrics(model.state)) == expected
    page = build_report_html(model)
    assert (", objective not counted" in page) == expected  # the tile at the top
    assert (", nor the objective" in page) == expected  # the indicator


@pytest.mark.parametrize("marked", [False, True])
@pytest.mark.parametrize("kind", ["datasheet", "ideal"])
def test_the_light_on_the_detector_says_it(application, kind, marked):
    model = bench_with_objective(kind, marked)._tools.model
    model.set_detector(diameter_mm=20.0)
    light = model.compute_light_on_target()
    assert any("own losses are not counted" in note for note in light.notes) == (
        kind == "datasheet" or marked
    )
    readout = CollectionReadout(lambda: model)
    readout.refresh()
    assert ("own losses are not counted" in readout.toolTip()) == (kind == "datasheet" or marked)


@pytest.mark.parametrize("kind", ["datasheet", "ideal"])
def test_the_light_delivered_says_it(application, kind):
    bench = bench_with_objective(kind)
    model = bench._tools.model
    model.set_finite_object(True)
    assert any(LOSSES in note for note in model.compute_collection().notes) == (kind == "datasheet")
    readout = CollectionReadout(lambda: model)
    readout.refresh()
    assert (LOSSES in readout.toolTip()) == (kind == "datasheet")


@pytest.mark.parametrize("kind", ["datasheet", "ideal", "lenses"])
def test_the_dialog_gives_the_objective_a_row_and_says_it_comes_on_top(application, kind):
    dialog = GlassDialog()
    model = bench_with_objective(kind)._tools.model
    dialog.show_results(model.compute_transmission(), model.compute_dispersion())
    rows = [
        [dialog.table.item(row, column).text() for column in range(3)]
        for row in range(dialog.table.rowCount())
    ]
    objective_row = ["Objective f=9 mm NA 0.8", "not counted", "not counted"]
    assert (objective_row in rows) == (kind == "datasheet")
    assert ("the objective comes on top" in dialog.output_label.text()) == (kind == "datasheet")


@pytest.mark.parametrize("kind", ["datasheet", "ideal", "lenses"])
def test_the_report_says_it(kind):
    model = bench_with_objective(kind)._tools.model
    chips = dict(glass_chips(model.compute_transmission(), model.compute_dispersion()))
    card = next(card for card in glass_cards(model) if card["key"] == "dispersion")
    expected = kind == "datasheet"
    assert ("Glass GDD (objective not counted)" in chips) == expected
    assert ("the objective not counted" in card["subtitle_html"]) == expected
    assert ("<td>not counted</td>" in card["body"]) == expected
    assert ("(the objective comes on top)" in card["body"]) == expected
