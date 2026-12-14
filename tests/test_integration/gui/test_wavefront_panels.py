"""The OPD fan and wavefront map tabs (#346): drawn from ``core.wavefront_map``, with their
headline numbers in the title, faded while stale and saying why when there is nothing."""

import numpy as np
import pytest

from raycrafter.core.model import OpticalModel
from raycrafter.core.wavefront_map import OpdFanResult, WavefrontMapResult
from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.wavefront_panels import OpdFanPanel, WavefrontMapPanel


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
