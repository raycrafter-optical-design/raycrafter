"""A datasheet objective's own pulse stretching is not known: every place that shows the GDD says
that it is not counted, and only there."""

from __future__ import annotations

import pytest

from raycrafter.api import Bench
from raycrafter.gui.glass_dialog import GlassDialog
from raycrafter.gui.glass_readout import GlassReadout
from raycrafter.report.glass_report import glass_cards, glass_chips

SENTENCE = "The objective's own pulse stretching is not known and not counted"
TUBE_LENS = "AC508-200-A"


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


@pytest.mark.parametrize("kind", ["datasheet", "ideal", "lenses"])
def test_the_footer_says_it_beside_the_gdd(application, kind):
    readout = readout_of(bench_with_objective(kind))
    assert ("fs² (objective not counted)" in readout.text()) == (kind == "datasheet")
    assert ("not counted" in readout.text()) == (kind == "datasheet")
    assert (SENTENCE in readout.toolTip()) == (kind == "datasheet")


@pytest.mark.parametrize("kind", ["datasheet", "lenses"])
def test_the_footer_says_it_once_for_transmission_and_gdd(application, kind):
    text = readout_of(bench_with_objective(kind, marked=True)).text()
    assert text.lower().count("objective not counted") == 1
    assert text.startswith("Objective not counted:   Glass/coatings") == (kind == "datasheet")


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
