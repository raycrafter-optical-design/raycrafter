"""The "Two-photon" tab (#595): worked out only when seen and when changes have settled, on a
thread, and a sentence where there is no spot."""

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.gui.analysis_modes import Mode
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.two_photon_panel import VIEWS, TwoPhotonPanel, round_length_um
from tests.test_integration.gui.helpers import WIDEST_MINIMUM_PX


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


def test_the_panel_gives_the_sizes_and_the_best_beside_them(window):
    panel = show_the_tab(window)
    expected = window.model.compute_two_photon_spot()

    assert panel.pages.currentWidget() is panel.spot_view
    for column, width in enumerate(expected.width_um):
        shown = panel.spot_view.numbers["Spot", column].text()
        assert shown.endswith(" µm") and float(shown[:-3]) == pytest.approx(width, rel=0.005)
        assert panel.spot_view.numbers["Perfect lens", column].text() == shown
    assert "920 nm" in panel.spot_view.light.text()
    assert "no aberrations of its own, nor does the tissue" in panel.spot_view.included.text()


def test_the_two_pictures_have_one_scale(window):
    panel = show_the_tab(window)
    face_on, side_on = panel.spot_view.pictures.picture_places()
    result = panel.results["Spot"]
    assert face_on.height() == pytest.approx(side_on.height())
    assert side_on.width() / face_on.width() == pytest.approx(
        np.ptp(result.along_um) / np.ptp(result.across_um)
    )
    assert side_on.right() <= panel.spot_view.pictures.width() + 1e-6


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
