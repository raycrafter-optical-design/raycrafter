"""The "Two-photon" tab (#595): worked out only when seen and when changes have settled, on a
thread, and a sentence where there is no spot."""

import sys
from dataclasses import replace

import numpy as np
import pytest
from PyQt6.QtCore import QPoint

from raycrafter.core.model import OpticalModel
from raycrafter.core.project_file import load_project
from raycrafter.core.two_photon import (
    AS_OBJECTIVE_NOTE,
    SLOW_LIGHT_NOTE,
    compute_two_photon_spot,
)
from raycrafter.gui import two_photon_panel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.style import style_sheet
from raycrafter.gui.two_photon_panel import VIEWS, SpotView, TwoPhotonPanel, round_length_um
from tests.test_integration.gui.helpers import WIDEST_MINIMUM_PX
from tests.test_unit.test_two_photon import COUSA_BENCH


def ideal_model(wavelength_nm: float = 920.0) -> OpticalModel:
    model = OpticalModel(empty=True)
    model.insert_element(model.make_paraxial_lens(10.0))
    model.set_field_value(0, "diameter_mm", 8.0)
    model.set_field_wavelengths([wavelength_nm])
    model.autofocus()
    return model


@pytest.fixture
def window(application):
    window = MainWindow(ideal_model())
    window.resize(1440, 900)
    window.show()
    yield window
    window.close()


def show_the_tab(window: MainWindow) -> TwoPhotonPanel:
    window.panes.set_mode(Mode.WAVEFRONT, front=window.two_photon_panel)
    window.update_slow_plots()
    window.two_photon_panel.wait()
    return window.two_photon_panel


@pytest.fixture
def bare_cousa():
    """A spot with every line of text there can be: a stated NA, and an objective in air."""
    return compute_two_photon_spot(load_project(COUSA_BENCH))


def shown_view(application, result, size: tuple[int, int]) -> SpotView:
    panel = TwoPhotonPanel()
    panel.setStyleSheet(style_sheet())
    panel.resize(*size)
    panel.show_result(result)
    panel.show()
    application.processEvents()
    application.processEvents()
    panel.spot_view.panel = panel  # keeps it alive
    return panel.spot_view


def table_of(view: SpotView) -> list[list[str]]:
    rows = zip(view.text.names, view.text.numbers)
    return [
        [label.text().replace("\N{NO-BREAK SPACE}", " ") for label in (name, *numbers)]
        for name, numbers in rows
        if not name.isHidden()
    ]


def test_the_panel_gives_the_sizes_and_the_best_beside_them(window):
    panel = show_the_tab(window)
    expected = window.model.compute_two_photon_spot()

    assert panel.pages.currentWidget() is panel.spot_view
    text = panel.spot_view.text
    assert text.headings[0].text() == "FWHM (µm)"
    spot, best = table_of(panel.spot_view)  # no third row: an ideal lens states no NA
    assert (spot[0], best[0]) == ("Spot", "Perfect lens") and spot[1:] == best[1:]
    assert [float(each) for each in spot[1:]] == pytest.approx(expected.width_um, rel=0.005)
    assert "920 nm" in text.light.text()
    assert "no aberrations of its own, nor does the tissue" in text.included.text()
    assert text.notes.isHidden()


def test_an_objective_with_a_stated_na_is_also_given_evenly_filled(application, bare_cousa):
    view = shown_view(application, bare_cousa, (450, 420))
    name, *widths = table_of(view)[2]
    assert name == "Filled evenly to NA 0.5"
    assert [float(each) for each in widths] == pytest.approx(bare_cousa.filled_width_um, rel=0.005)


def test_the_text_lies_on_the_panels_own_paper(window):
    view = show_the_tab(window).spot_view
    picture = view.grab().toImage()
    ratio = picture.devicePixelRatio()
    beside_x_y = view.pictures.places[0].topRight().toPoint() + QPoint(8, 8)
    under_text = view.scroll.geometry().bottomLeft() + QPoint(8, -4)
    colours = [picture.pixelColor(point * ratio) for point in (beside_x_y, under_text)]
    assert colours[0] == colours[1]


def test_the_side_view_stands_upright_beside_the_other_at_one_scale(application, bare_cousa):
    view = shown_view(application, replace(bare_cousa, notes=[]), (450, 420))
    face_on, side_on = view.pictures.places
    assert face_on.top() == side_on.top() and face_on.right() < side_on.left()
    assert side_on.width() == face_on.width() == face_on.height()
    assert side_on.height() / side_on.width() == pytest.approx(
        np.ptp(bare_cousa.along_um) / np.ptp(bare_cousa.across_um), rel=0.02
    )
    assert side_on.height() > view.height() - 10
    assert view.scroll.geometry().top() > face_on.bottom()
    assert view.scroll.geometry().right() < side_on.left()


def test_the_light_comes_from_above(application, bare_cousa):
    """The bare Cousa's spot has its tail towards the objective or away from it, not both."""
    view = shown_view(application, bare_cousa, (450, 420))
    image = view.pictures.images[1]
    middle = image.width() // 2
    down = [image.pixelColor(middle, row).lightness() for row in range(image.height())]
    along = bare_cousa.side_on[bare_cousa.side_on.shape[0] // 2]
    assert np.corrcoef(down, along)[0, 1] > 0.8 > np.corrcoef(down[::-1], along)[0, 1]


@pytest.mark.parametrize("wider", [1.0, 1.25])  # Linux's text is up to a fifth wider
@pytest.mark.parametrize("size", [(450, 420), (378, 330), (330, 260), (300, 160)])
def test_no_text_is_cut_off(application, bare_cousa, monkeypatch, size, wider):
    make_label = two_photon_panel._label
    monkeypatch.setattr(
        two_photon_panel,
        "_label",
        lambda text, colour, size_pt, **style: make_label(
            text, colour, round(wider * size_pt), **style
        ),
    )
    longest = replace(
        bare_cousa,
        included=AS_OBJECTIVE_NOTE.format(own=0.68, real=0.79),
        notes=[*bare_cousa.notes, SLOW_LIGHT_NOTE],
    )
    view = shown_view(application, longest, size)
    text = view.text
    assert text.width() <= view.scroll.viewport().width()
    assert text.height() == max(text.height_at_px(text.width()), view.scroll.height())
    for label in (*text.headings, *(each for row in text.numbers for each in row)):
        assert label.width() >= label.sizeHint().width()
    for label in (*text.names, text.light, text.included, text.notes):
        assert label.height() >= label.heightForWidth(label.width())
    if view.pictures.places is not None:
        assert view.scroll.verticalScrollBar().maximum() == 0  # it all shows without scrolling
    already_wider = wider > 1.0 and sys.platform.startswith("linux")  # than any real text
    if size == (450, 420) and not already_wider:
        assert view.pictures.places is not None


def test_hiding_the_panel_stops_the_work_and_seeing_it_starts_it_again(window):
    panel = show_the_tab(window)
    panel.choose("Across the scan")
    assert panel._worker is not None
    window.panes.set_mode(Mode.RAYS)
    assert panel._worker is None and panel.results["Across the scan"] is None

    window.panes.set_mode(Mode.WAVEFRONT, front=panel)
    panel.wait()
    assert panel.results["Across the scan"] is not None


def test_going_back_to_a_view_does_not_work_it_out_again(window, monkeypatch):
    panel = show_the_tab(window)
    panel.choose("Across the scan")
    panel.wait()
    with monkeypatch.context() as patches:
        patches.setattr(window.model, "prepare_two_photon_spot", lambda: pytest.fail("again"))
        panel.choose("Spot")
    assert panel._worker is None and panel.pages.currentWidget() is panel.spot_view

    window.model.set_field_value(0, "diameter_mm", 6.0)
    window.update_slow_plots()
    assert panel.stale["Across the scan"]


def test_a_failure_on_the_thread_is_said_and_not_fatal(application, monkeypatch):
    def fail(_plan, _should_stop):
        raise MemoryError("no room")

    monkeypatch.setattr("raycrafter.gui.two_photon_panel.finish_two_photon_spot", fail)
    panel = TwoPhotonPanel()
    panel.refresh(ideal_model())
    panel.wait()
    assert "no room" in panel.message.text()
    assert panel.pages.currentWidget() is panel.message


def test_a_scan_that_ends_early_says_why(application):
    model = OpticalModel()
    model.set_field_wavelengths([920.0])
    model.autofocus()
    panel = TwoPhotonPanel()
    panel.choose("Across the scan")
    panel.scan_view.show_result(model.compute_two_photon_scan(max_angle_deg=10.0, points=3))
    assert not panel.scan_view.missing.isHidden()
    assert "Past 0°: the light is too far" in panel.scan_view.missing.text()


def test_a_notice_does_not_take_the_bench_its_room(application):
    model = OpticalModel()
    model.set_field_wavelengths([920.0])
    model.autofocus()
    window = MainWindow(model)
    window.resize(1440, 900)
    window.show()
    panel = show_the_tab(window)
    application.processEvents()
    height = panel.height()
    panel.choose("Across the scan")
    panel.wait()
    application.processEvents()
    application.processEvents()
    assert panel.scan_view.missing.isVisible()
    assert panel.scan_view.missing.height() < 60
    assert panel.height() == height
    window.close()


def test_the_scan_is_worked_out_only_when_chosen(window):
    panel = show_the_tab(window)
    assert panel.results["Across the scan"] is None
    panel.choose("Across the scan")
    panel.wait()
    assert panel.pages.currentWidget() is panel.scan_view
    assert panel.results["Across the scan"].signal[0] == 1.0


def test_nothing_is_worked_out_while_hidden_or_dragging(window, monkeypatch):
    traced = []
    window.panes.set_mode(Mode.RAYS)
    with monkeypatch.context() as patches:
        patches.setattr(window.model, "prepare_two_photon_spot", lambda: traced.append(1))
        window.model.set_field_value(0, "diameter_mm", 6.0)
        window.update_slow_plots()
        assert traced == []

    panel = show_the_tab(window)
    monkeypatch.setattr(window.model, "prepare_two_photon_spot", lambda: traced.append(1))
    monkeypatch.setattr(window, "is_dragging", lambda: True)
    window.recompute_and_redraw()
    window.update_slow_plots()
    assert traced == [] and panel._worker is None


@pytest.mark.parametrize("view", VIEWS)
def test_for_shorter_light_a_sentence_says_why(application, view):
    panel = TwoPhotonPanel()
    panel.choose(view)
    panel.refresh(ideal_model(550.0))
    assert panel.pages.currentWidget() is panel.message
    assert "700 nm" in panel.message.text() and panel.message.text().endswith("550 nm.")


def test_a_slow_result_does_not_leave_the_last_one_standing(application):
    panel = TwoPhotonPanel()
    panel.refresh(ideal_model())
    panel._say_working(panel._worker)
    assert "Working out" in panel.message.text()
    panel.wait()
    assert panel.pages.currentWidget() is panel.spot_view


def test_stopping_drops_what_was_being_worked_out(application):
    panel = TwoPhotonPanel()
    panel.choose("Across the scan")
    panel.refresh(ideal_model())
    panel.stop()
    assert panel.results["Across the scan"] is None and panel.stale["Across the scan"]


def test_the_window_stays_narrow_enough(window):
    show_the_tab(window)
    assert window.minimumSizeHint().width() <= WIDEST_MINIMUM_PX


@pytest.mark.parametrize("longest, length", [(7.3, 5.0), (0.23, 0.2), (1.0, 1.0), (19.0, 10.0)])
def test_the_scale_bar_has_a_round_length(longest, length):
    assert round_length_um(longest) == pytest.approx(length)
