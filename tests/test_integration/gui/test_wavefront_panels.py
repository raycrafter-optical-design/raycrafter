"""The OPD fan and wavefront map tabs (#346): drawn from ``core.wavefront_map``, with their
headline numbers in the title, faded while stale and saying why when there is nothing."""

from types import SimpleNamespace

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.wavefront_map import OpdFanResult, WavefrontMapResult
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.wavefront_panels import OpdFanPanel, WavefrontMapPanel, opd_fan_title


def off_axis_model() -> OpticalModel:
    model = OpticalModel()
    model.add_field().angle_deg = 3.0  # the new field is the selected one
    return model


def test_the_opd_fan_draws_every_wavelength_and_gives_the_largest_spread(application):
    model = off_axis_model()
    result = model.compute_opd_fan()
    panel = OpdFanPanel()
    panel.show_result(result)

    wavelengths = len(result.wavelengths_nm)
    assert len(panel.curves) == 2 * wavelengths  # tangential and sagittal for each
    spreads = [
        np.nanmax(row) - np.nanmin(row)
        for row in (*result.tangential_waves, *result.sagittal_waves)
    ]
    assert panel.title.text().endswith(f"P-V {max(spreads):.3g} λ")
    # Drawn again, the old curves go.
    panel.show_result(result)
    assert len(panel.curves) == 2 * wavelengths


def test_the_wavefront_map_title_gives_its_rms_and_peak_to_valley(application):
    result = off_axis_model().compute_wavefront_map()
    panel = WavefrontMapPanel()
    panel.show_result(result)

    title = panel.getPlotItem().titleLabel.text
    assert f"RMS {result.rms_waves:.2g} λ" in title
    assert f"P-V {result.peak_to_valley_waves:.2g} λ" in title
    assert panel.image.image.shape == result.opd_waves.shape
    assert "without tilt" in panel.toolTip()


def test_both_say_why_there_is_no_wavefront(application):
    reason = "No light reaches the image plane"
    fan = OpdFanPanel()
    fan.show_result(OpdFanResult(field_index=0, unavailable_reason=reason))
    assert fan.title.text().startswith("No wavefront") and fan.toolTip() == reason
    assert fan.curves == []
    wavefront_map = WavefrontMapPanel()
    wavefront_map.show_result(WavefrontMapResult(0, 550.0, unavailable_reason=reason))
    assert "No wavefront" in wavefront_map.getPlotItem().titleLabel.text
    assert wavefront_map.toolTip() == reason


def test_the_window_computes_them_when_shown_and_fades_them_while_stale(application):
    from raycrafter.gui.main_window import MainWindow

    window = MainWindow(off_axis_model())
    window.show()
    titles = {
        window.opd_fan_panel: lambda: window.opd_fan_panel.title.text(),
        window.wavefront_map_panel: lambda: (
            window.wavefront_map_panel.getPlotItem().titleLabel.text
        ),
    }
    for panel, title in titles.items():
        window.show_tab(panel)
        window.update_shown_plots()
        assert "P-V" in title()  # computed while in front
        window.set_slow_plots_faded(True)
        assert panel.graphicsEffect().isEnabled()
        window.update_slow_plots()
        assert not panel.graphicsEffect().isEnabled()
    window.close()


def test_the_psf_axes_sit_against_the_black_square(application):
    """The plot's inside is the picture: square, so no gap between it and either axis."""
    window = MainWindow()
    panel = window.psf_panel
    panel.setParent(None)
    for width, height in ((600, 320), (320, 600)):
        panel.resize(width, height)
        panel.show()
        panel.refresh(window.model)
        for _ in range(3):
            application.processEvents()
        view = panel.plot_widget.getPlotItem().getViewBox()
        assert view.width() == pytest.approx(view.height(), abs=2)
        shown_x, shown_y = view.viewRange()
        assert shown_x == pytest.approx([panel.result.x_um[0], panel.result.x_um[-1]], rel=0.03)
        assert shown_y == pytest.approx([panel.result.y_um[0], panel.result.y_um[-1]], rel=0.03)
    panel.close()
    window.close()


def test_the_zernike_tab_draws_a_bar_for_each_term_and_says_why_when_refused(application):
    from raycrafter.core.zernike import CUT_PUPIL_REASON, TERM_COUNT, ZernikeResult
    from raycrafter.gui.wavefront_panels import ZernikePanel

    result = off_axis_model().compute_zernike()
    panel = ZernikePanel()
    panel.show_result(result)
    drawn = sum(len(bars.opts["x"]) for bars in panel.bars)
    assert drawn == TERM_COUNT
    assert panel.property("headingValue") == f"RMS {result.rms_waves:.2g} λ"
    assert panel.note.text() == (
        f"residual {result.residual_rms_waves:.1g} λ, {result.wavelength_nm:g} nm"
    )
    # Drawn again, the old bars go.
    panel.show_result(result)
    assert sum(len(bars.opts["x"]) for bars in panel.bars) == TERM_COUNT

    panel.show_result(ZernikeResult(0, 550.0, unavailable_reason=CUT_PUPIL_REASON))
    assert panel.bars == []
    assert panel.title.text().startswith("No Zernike terms")
    assert panel.toolTip() == CUT_PUPIL_REASON


def test_the_zernike_tab_keeps_its_plot_in_place_when_its_note_empties(application):
    from raycrafter.core.zernike import CUT_PUPIL_REASON, ZernikeResult
    from raycrafter.gui.wavefront_panels import ZernikePanel

    panel = ZernikePanel()
    panel.resize(400, 300)
    panel.show()
    panel.show_result(off_axis_model().compute_zernike())
    application.processEvents()
    before = panel.plot_widget.geometry()
    panel.show_result(ZernikeResult(0, 550.0, unavailable_reason=CUT_PUPIL_REASON))
    application.processEvents()
    # The title shows where the heading had the numbers; the note's row stays.
    assert panel.plot_widget.geometry().bottom() == before.bottom()
    panel.close()


def test_a_refused_zernike_result_shows_its_reason_not_a_bar_s_name(application):
    """A bar's name, set on hovering, must not stay on the plot over the reason a later result
    was refused (review before main)."""
    from PyQt6.QtCore import QPointF

    from raycrafter.core.zernike import CUT_PUPIL_REASON, ZernikeResult
    from raycrafter.gui.wavefront_panels import ZernikePanel

    panel = ZernikePanel()
    panel.resize(400, 300)
    panel.show()
    panel.show_result(off_axis_model().compute_zernike())
    application.processEvents()
    view = panel.plot_widget.getPlotItem().getViewBox()
    panel._show_bar_under_pointer(view.mapViewToScene(QPointF(11, 0.0)))
    assert panel.plot_widget.toolTip().startswith("Z11")
    panel.show_result(ZernikeResult(0, 550.0, unavailable_reason=CUT_PUPIL_REASON))
    assert panel.plot_widget.toolTip() == ""
    assert panel.toolTip() == CUT_PUPIL_REASON
    panel.close()


def test_the_window_computes_the_zernike_tab_when_shown(application):
    window = MainWindow(off_axis_model())
    window.show()
    window.show_tab(window.zernike_panel)
    window.update_shown_plots()
    assert window.zernike_panel.property("headingValue").startswith("RMS")
    window.set_slow_plots_faded(True)
    assert window.zernike_panel.plot_widget.graphicsEffect().isEnabled()
    window.update_slow_plots()
    assert not window.zernike_panel.plot_widget.graphicsEffect().isEnabled()
    window.close()


def test_a_large_opd_is_written_out_so_that_its_title_stays_narrow():
    """5460 waves, not 5.46e+03: it widened the window past a small laptop's screen."""
    fan = SimpleNamespace(
        tangential_waves=[np.array([0.0, 5460.4])], sagittal_waves=[], field_index=0
    )
    assert opd_fan_title(fan).endswith("P-V 5460 λ")
    fan.tangential_waves = [np.array([0.0, 0.12345])]
    assert opd_fan_title(fan).endswith("P-V 0.123 λ")


def test_rounding_noise_is_drawn_and_written_as_a_perfect_wavefront(application):
    """A fan of 3e-9 waves filled its plot, under "P-V 2.87e-09 λ"."""
    pupil = np.linspace(-1.0, 1.0, 5)
    noise = np.array([[1e-9, -1e-9, 0.0, 2e-9, -9e-10]])
    result = OpdFanResult(
        field_index=0,
        wavelengths_nm=[550.0],
        pupil=pupil,
        sagittal_pupil=pupil,
        tangential_waves=noise,
        sagittal_waves=noise,
    )
    assert opd_fan_title(result).endswith("P-V 0 λ")
    fan = OpdFanPanel()
    fan.show_result(result)
    low, high = fan.tangential_plot.getPlotItem().viewRange()[1]
    assert high - low > 1e5 * np.ptp(noise)


def test_the_opd_fans_heading_is_its_value_alone_after_a_scan_positions_name(application):
    """That name has a colon of its own: "Field 1: x=-5.00°, y=0.00°" (#645)."""
    panel = OpdFanPanel()
    panel.field_title = lambda _index: "Field 1: x=-5.00°, y=0.00°"
    result = OpticalModel().compute_opd_fan()
    panel.show_result(result)
    assert panel.title.text() == opd_fan_title(result, "Field 1: x=-5.00°, y=0.00°")
    assert panel.property("headingValue") == opd_fan_title(result).split(": ")[1]
    assert panel.property("headingValue").startswith("P-V ")
