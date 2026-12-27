"""The status bar's readouts stay in their places while their numbers change."""

from __future__ import annotations

import pytest
from PyQt6.QtGui import QFont, QFontMetrics, QImage
from PyQt6.QtWidgets import QLabel

from raycrafter.gui.main_window import MainWindow
from raycrafter.gui.status_readouts import footer_width, paint_readouts, readouts_that_fit
from raycrafter.gui.steady_text import SteadyWidths, digit_width, steady_width
from tests.test_unit.test_light_on_target import example


class Readouts(QLabel):
    """A bare line of readouts."""

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        paint_readouts(self)


def places(line: Readouts, text: str) -> list[int]:
    line.setText(text)
    return [width for _, width in readouts_that_fit(line, 10_000)]


@pytest.mark.parametrize("share", ["0.4%", "1.1%", "9.9%", "10.0%", "88.8%", "100%"])
def test_a_percentage_takes_the_same_room_whatever_it_is(application, share: str) -> None:
    fresh = places(Readouts(), "Polarisation 47.8% left   GDD 2,057 fs²")
    assert places(Readouts(), f"Polarisation {share} left   GDD 2,057 fs²") == fresh


def test_a_number_keeps_its_room_but_not_that_of_one_far_longer(application) -> None:
    metrics = QFontMetrics(QFont())
    steady = SteadyWidths()

    def room(text: str) -> int:
        return steady.width("EFL", text, metrics, "font")

    assert room("111.1 mm") == room("888.8 mm")
    assert room("99.9 mm") == room("100.0 mm") == steady_width("100.0 mm", metrics)
    room("1000000.0 mm")
    assert room("5.0 mm") == steady_width("5.0 mm", metrics)
    room("100.0 mm")
    assert steady.width("EFL", "5.0 mm", metrics, "larger") == steady_width("5.0 mm", metrics)


def test_the_digits_have_equal_room_and_are_drawn_in_it(application) -> None:
    """What is painted behind a number does not move with it."""
    line = Readouts()
    line.resize(400, 24)

    def painted_behind(text: str) -> QImage:
        line.setText(text)
        start = readouts_that_fit(line, 10_000)[0][1]
        image = line.grab().toImage()
        return image.copy(int(start * image.devicePixelRatio()), 0, 200, 24)

    one, eight = "Polarisation 11.1% left   GDD 5 fs²", "Polarisation 88.8% left   GDD 5 fs²"
    assert painted_behind(one) == painted_behind(eight)
    assert digit_width(line.fontMetrics()) >= line.fontMetrics().horizontalAdvance("1")


def test_turning_a_half_wave_plate_moves_nothing_in_the_status_bar(application) -> None:
    """The operator's case: plate, polarising cube, detector."""
    window = MainWindow(example()._tools.model)
    window.resize(1440, 900)
    window.show()
    window.recompute_and_redraw()
    window.update_slow_plots()
    texts, layouts = set(), set()
    for angle_deg in range(90, 136, 3):
        window.model.set_polarisation_plate(0, {"axis_deg": float(angle_deg)})
        window.recompute_and_redraw()
        application.processEvents()
        right = (window.collection_readout, window.glass_readout)
        texts.add(right[0].text())
        layouts.add(
            tuple((each.x(), each.width(), footer_width(each)) for each in right)
            + tuple(width for _, width in readouts_that_fit(window.status_label, 10_000))
        )
    assert len(texts) > 10  # the number did change
    assert len(layouts) == 1
    window.model.mark_saved()  # so that closing asks nothing
    window.close()
