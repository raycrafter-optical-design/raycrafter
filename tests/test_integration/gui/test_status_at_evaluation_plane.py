"""The status bar's RMS, image height and Airy radius are those of the evaluation plane while it
is separate, as the spot panel's and ``Bench.summary()``'s are (#283)."""

import re

import pytest

from raycrafter.api import Bench
from raycrafter.core import examples
from raycrafter.gui.main_window import MainWindow


@pytest.fixture
def window(application):
    window = MainWindow()
    window.lock_focus_button.setChecked(False)
    window.show()
    application.processEvents()
    yield window
    window.close()


def readouts(window) -> list[str]:
    return window.status_label.text().split("   ")


def rms_um(window) -> float:
    (text,) = [item for item in readouts(window) if item.startswith("RMS=")]
    return float(re.match(r"RMS=([\d.]+) µm", text).group(1))


def test_the_rms_is_that_of_the_evaluation_plane_and_says_so(window, application):
    bench = Bench(empty=True)
    bench.set_field(0, wavelength_nm=920.0, diameter_mm=10.0, angle_deg=3.0)
    lens = bench.add_lens("LA1509-A", front_z_mm=30.0)
    bench.set_image_z(lens.back_z_mm + 20.0)
    window.model.state = bench._state()
    window.show_new_design()
    window.recompute_and_redraw()
    assert "at EP" not in window.status_label.text()
    at_image = rms_um(window)

    window.model.set_evaluation_plane(lens.back_z_mm + 5.0)
    window.recompute_and_redraw()
    application.processEvents()
    bench.evaluation_plane = lens.back_z_mm + 5.0
    text = window.status_label.text()
    assert "RMS=" in text and "at EP" in text
    assert text.count("at EP") == 2  # RMS and Airy radius; no finite object
    shown = rms_um(window)
    assert shown != pytest.approx(at_image, abs=0.01)
    assert shown == pytest.approx(bench.summary().rms_spot_radius_um[0], abs=0.006)
    # The first-order readouts stay the whole design's.
    assert any(item.startswith("EFL=") and "at EP" not in item for item in readouts(window))

    # Coupled again: back to the image plane's.
    window.model.couple_evaluation_plane()
    window.recompute_and_redraw()
    assert "at EP" not in window.status_label.text()
    assert rms_um(window) == pytest.approx(at_image, abs=0.006)


def test_the_image_height_follows_the_plane_for_a_finite_object(window, application):
    window.model.state = examples.basic_microscope()
    window.show_new_design()
    window.recompute_and_redraw()
    before = window.status_label.text()
    window.model.separate_evaluation_plane()
    window.model.set_evaluation_plane(window.model.state.image_z - 0.5)
    window.recompute_and_redraw()
    after = window.status_label.text()
    assert "at EP" not in before
    assert [
        item
        for item in after.split("   ")
        if item.startswith("image y") or item.startswith("image:")
    ][0].endswith("at EP")


def test_a_coupled_plane_leaves_the_readouts_as_they_were(window, application):
    window.model.state = examples.scan_relay()
    window.show_new_design()
    window.recompute_and_redraw()
    window.status_label.show_settled(window.model)
    coupled = window.status_label.text()
    window.model.separate_evaluation_plane()
    window.model.couple_evaluation_plane()
    window.recompute_and_redraw()
    window.status_label.show_settled(window.model)
    assert window.status_label.text() == coupled
    assert "at EP" not in coupled


def test_a_narrow_status_line_drops_whole_readouts_not_half_a_word(application):
    from PyQt6.QtGui import QFont, QFontMetrics

    from raycrafter.gui.status_readouts import MORE_MARK, fitted_readouts, readout_width

    font = QFont()
    metrics = QFontMetrics(font)
    font.setBold(True)
    values = QFontMetrics(font)
    line = "   ".join(["BFL=182.9 mm", "RMS=0.00 µm", "EFL=-1.0 mm", "Airy radius=15.8 µm"])
    assert fitted_readouts(line, 10_000, metrics, values) == line
    narrow = (
        sum(readout_width(item, metrics, values) for item in line.split("   ")[:2])
        + 24
        + max(metrics.horizontalAdvance(MORE_MARK), values.horizontalAdvance(MORE_MARK))
    )
    assert (
        fitted_readouts(line, narrow, metrics, values) == "BFL=182.9 mm   RMS=0.00 µm" + MORE_MARK
    )
    assert fitted_readouts(line, 5, metrics, values) == "BFL=182.9 mm" + MORE_MARK
    assert fitted_readouts("only one", 5, metrics, values) == "only one"


def test_the_status_line_names_the_equivalent_airy_radius_for_gaussian_light(window, application):
    """Uniform light says "Airy radius"; Gaussian light its own "Equivalent Airy radius" (#139)."""

    def airy_text() -> str:
        window.recompute_and_redraw()
        application.processEvents()
        (text,) = [item for item in readouts(window) if "Airy radius=" in item]
        return text

    window.model.set_beam_profile("uniform")
    uniform = airy_text()
    assert uniform.startswith("Airy radius=")
    uniform_um = float(re.search(r"=([\d.]+) µm", uniform).group(1))

    window.model.set_beam_profile("gaussian")
    gaussian = airy_text()
    assert gaussian.startswith("Equivalent Airy radius=")
    gaussian_um = float(re.search(r"=([\d.]+) µm", gaussian).group(1))
    assert gaussian_um / uniform_um == pytest.approx(1.10, abs=0.02)  # fill factor 1
