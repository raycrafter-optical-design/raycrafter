"""GUI tests: the list of remote focusing microscopes (``instrument_chooser``) and the panel to play
with one (``instrument_panel``), #605."""

import time

import pytest
from PyQt6.QtWidgets import QDialog, QLabel

from raycrafter.core import remote_focusing
from raycrafter.core.model import OpticalModel
from raycrafter.gui import instrument_chooser, instrument_panel
from raycrafter.gui.instrument_chooser import InstrumentChooser
from raycrafter.gui.main_window import MainWindow

from .helpers import NARROW_SCREEN_PX, WIDEST_MINIMUM_PX

TITLES = [preset.title for preset in remote_focusing.PRESETS]
MATCHED, PLAY = 3, 4


@pytest.fixture
def window(application):
    made = MainWindow(OpticalModel(empty=True))
    made.resize(NARROW_SCREEN_PX, 760)
    made.show()
    application.processEvents()
    yield made
    made.files.is_saved = True
    made.close()


def choose(window: MainWindow, monkeypatch, number: int, answer=QDialog.DialogCode.Accepted):
    """Open the list from the menu, choose one and answer; returns the row chosen as it opened."""
    opened_at = []

    def answered(dialog):
        opened_at.append(dialog.list.currentRow())
        dialog.list.setCurrentRow(number)
        return answer

    monkeypatch.setattr(InstrumentChooser, "exec", answered)
    window.instruments.choose(remote_focusing.KIND)
    return opened_at


def wait_for_curve(application, panel) -> None:
    """Until the curve of the present inputs is drawn."""
    end = time.monotonic() + 30.0
    while time.monotonic() < end:
        application.processEvents()
        if panel.job.shown_key == panel._curve_key() and panel.curve is not None:
            return
        time.sleep(0.01)
    raise AssertionError("no curve")


def change(application, panel, name: str, value) -> None:
    """Type a value in one of the panel's boxes."""
    box = panel.rows[name].box
    if isinstance(value, str):
        box.setCurrentIndex(box.findData(value))
    else:
        box.setValue(value)
    end = time.monotonic() + 5.0
    while panel.timer.isActive() and time.monotonic() < end:
        application.processEvents()
    application.processEvents()


def test_the_menu_has_one_entry_that_opens_the_list(application, window, monkeypatch):
    asked = []
    monkeypatch.setattr(
        InstrumentChooser,
        "exec",
        lambda dialog: asked.append(dialog.kind.title) or QDialog.DialogCode.Rejected,
    )
    menu = next(
        action.menu() for action in window.menuBar().actions() if action.text() == "Instruments"
    )
    entries = [action for action in menu.actions() if action.text().startswith("Remote focusing")]
    assert [entry.text() for entry in entries] == ["Remote focusing\u2026"]
    entries[0].trigger()
    assert asked == ["Remote focusing"] and not window.model.state.instruments


@pytest.mark.parametrize("stretch_percent", [100, 125])
def test_the_list_shows_each_whole_with_its_paper_and_its_check(application, stretch_percent):
    """Linux draws text wider than macOS."""
    usual, wide = application.font(), application.font()
    wide.setStretch(stretch_percent)
    application.setFont(wide)
    try:
        dialog = InstrumentChooser(None, remote_focusing.KIND)
        dialog.show()
        size = dialog.size()
        assert [dialog.list.item(row).text() for row in range(dialog.list.count())] == TITLES
        for row, preset in enumerate(remote_focusing.PRESETS):
            dialog.list.setCurrentRow(row)
            application.processEvents()
            assert dialog.size() == size and dialog.height() < 700
            assert preset.publication.url in dialog.paper_label.text()
            checked = bool(preset.publication.validation)
            assert bool(dialog.check_label.text()) == checked
            assert bool(dialog.check_heading.text()) == checked
            for label in dialog.findChildren(QLabel):
                if label.wordWrap():
                    assert label.height() >= label.heightForWidth(label.width()), label.text()
        dialog.close()
    finally:
        application.setFont(usual)


def test_its_links_open_in_the_browser(application, monkeypatch):
    opened = []
    monkeypatch.setattr(
        instrument_chooser.QDesktopServices, "openUrl", lambda url: opened.append(url.toString())
    )
    dialog = InstrumentChooser(None, remote_focusing.KIND)
    dialog.paper_label.linkActivated.emit(remote_focusing.RUPPRECHT.url)
    assert opened == [remote_focusing.RUPPRECHT.url]
    dialog.close()


@pytest.mark.parametrize("number", range(len(TITLES)))
def test_ok_puts_it_on_the_bench_with_its_panel(application, window, monkeypatch, number):
    choose(window, monkeypatch, number)
    application.processEvents()
    (instrument,) = window.model.state.instruments.values()
    assert instrument.kind == remote_focusing.PRESETS[number].kind
    panel = window.instruments.panel
    assert window.instrument_drawer.isVisible()
    assert "mirror_mm" in panel.rows
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX
    assert panel.readings.width() >= panel.readings.minimumSizeHint().width()
    wait_for_curve(application, panel)
    assert panel.range_label.sizeHint().width() <= panel.range_label.width()
    label = panel.verdict_label
    assert label.heightForWidth(label.width()) <= label.height()


def test_moving_the_mirror_moves_the_focus_and_keeps_the_curve(application, window, monkeypatch):
    choose(window, monkeypatch, MATCHED)
    panel = window.instruments.panel
    wait_for_curve(application, panel)
    curve, image_mm = panel.curve, window.model.state.image_z
    change(application, panel, "mirror_mm", 0.05)
    assert window.model.state.image_z != image_mm
    x, _y = panel.point.getData()
    assert x[0] == pytest.approx(97.0, abs=3.0)
    assert panel.curve is curve and panel.before is None
    assert window.model.undo()
    assert window.model.state.image_z == pytest.approx(image_mm)


def test_another_setting_keeps_the_curve_before_to_compare_with(application, window, monkeypatch):
    monkeypatch.setattr(instrument_panel, "PAUSE_S", 60.0)  # the waits here are not the user's
    choose(window, monkeypatch, PLAY)
    panel = window.instruments.panel
    wait_for_curve(application, panel)
    first = panel.curve
    change(application, panel, "magnification", 1.1)
    assert "10% more" in panel.verdict_label.text()
    wait_for_curve(application, panel)
    assert panel.before is first and "Magnification 1" in panel.before_text
    change(application, panel, "magnification", 1.2)  # the same gesture: still against the first
    wait_for_curve(application, panel)
    assert panel.before is first
    panel.reset_button.click()
    application.processEvents()
    assert panel.inputs == remote_focusing.PLAY_KIND.default_inputs()


def test_a_setting_that_does_nothing_is_greyed_and_moves_nothing(application, window, monkeypatch):
    choose(window, monkeypatch, PLAY)
    panel = window.instruments.panel
    application.processEvents()
    row = panel.rows["remote_focal_length_mm"]
    places = [each.box.geometry() for each in panel.rows.values()]
    assert not row.box.isEnabled()
    change(application, panel, "remote_lens", "perfect")
    assert row.box.isEnabled()
    assert [each.box.geometry() for each in panel.rows.values()] == places


def test_a_setting_that_cannot_be_built_is_refused_in_words(application, window, monkeypatch):
    choose(window, monkeypatch, 1)
    panel = window.instruments.panel
    before = window.model.state.image_z
    change(application, panel, "mirror_mm", 50.0)
    assert window.model.state.image_z == before
    assert panel.verdict_label.text() and "The rule" not in panel.verdict_label.text()
    assert instrument_panel.box_value(panel.rows["mirror_mm"].box) == 0.0
    change(application, panel, "mirror_mm", 0.5)
    assert "The rule" in panel.verdict_label.text()


def test_systems_goes_back_to_the_list_with_this_one_chosen(application, window, monkeypatch):
    choose(window, monkeypatch, MATCHED)
    opened_at = []

    def answered(dialog):
        opened_at.append(dialog.list.currentRow())
        dialog.list.setCurrentRow(0)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(InstrumentChooser, "exec", answered)
    window.instruments.panel.systems_button.click()
    application.processEvents()
    assert opened_at == [MATCHED]
    (instrument,) = window.model.state.instruments.values()
    assert instrument.inputs["system"] == "rupprecht_1"


def test_close_goes_back_to_the_plots_and_selecting_it_brings_the_panel_again(
    application, window, monkeypatch
):
    choose(window, monkeypatch, MATCHED)
    application.processEvents()
    window.instruments.panel.close_button.click()
    application.processEvents()
    assert not window.instrument_drawer.isVisible()
    window.side_view.set_selected_element(None)
    window.side_view.set_selected_element(3)
    window.instruments.show_in_drawer(3)
    application.processEvents()
    assert window.instrument_drawer.isVisible()


def test_the_panel_stays_with_an_undo_and_goes_with_its_instrument(
    application, window, monkeypatch
):
    choose(window, monkeypatch, PLAY)
    window.recompute_and_redraw()
    panel = window.instruments.panel
    change(application, panel, "magnification", 1.3)
    window.undo()
    application.processEvents()
    assert window.instrument_drawer.isVisible()
    assert panel.inputs["magnification"] == 1.0
    assert instrument_panel.box_value(panel.rows["magnification"].box) == 1.0
    change(application, panel, "magnification", 1.4)  # it still holds the one on the bench
    (instrument,) = window.model.state.instruments.values()
    assert instrument.inputs["magnification"] == 1.4
    window.model.new_design()
    window.show_replaced_design()
    application.processEvents()
    assert not window.instrument_drawer.isVisible()


def test_a_change_not_yet_told_of_is_not_taken_for_one_of_the_next_instrument(
    application, window, monkeypatch
):
    choose(window, monkeypatch, PLAY)
    panel = window.instruments.panel
    panel.rows["mirror_mm"].box.setValue(0.1)
    choose(window, monkeypatch, 0)
    application.processEvents()
    assert panel.rows["mirror_mm"].limits[1] > 20.0  # those of the one now shown


def test_a_system_of_fewer_parts_keeps_one_of_its_own_selected(application, window, monkeypatch):
    """With the last part selected the number of a part that was no longer there stayed selected,
    and the panel closed."""
    choose(window, monkeypatch, MATCHED)
    part_count = len(window.model.state.elements)
    for change_system in (
        lambda: choose(window, monkeypatch, 0),
        lambda: change(application, window.instrument_panel, "system", remote_focusing.RUPPRECHT_1),
    ):
        window.side_view.set_selected_element(part_count - 1)
        change_system()
        application.processEvents()
        assert len(window.model.state.elements) < part_count
        assert window.side_view.selected_index == len(window.model.state.elements) - 1
        assert not window.instrument_drawer.isHidden()
        choose(window, monkeypatch, MATCHED)


def test_the_shares_of_a_cube_stay_clear_of_the_gap_labels(application, window, monkeypatch):
    """The 3.00 mm behind the first cube shows only while the cube is selected: "5%" lay on it."""
    window.resize(1400, 900)
    choose(window, monkeypatch, MATCHED)
    window.finish_pending_redraw()
    view = window.side_view
    labels = view.gap_dimensions.labels
    view.set_selected_element(None)
    before = sum(label.isVisible() for label in labels)
    view.set_selected_element(0)
    assert sum(label.isVisible() for label in labels) > before
    assert [label.text for label in view.cube_ways.labels] == ["5%", "95%", "<1%", ">99%"]
    for share in view.cube_ways.labels:
        assert not any(share.rect.intersects(box) for box in view.cube_ways._captions_px())
