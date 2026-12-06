"""The nearest-focus icon: a pale red reticle with a dark grey italic f centred in it."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QSize
from PyQt6.QtGui import QColor, QIcon, QImage

from raycrafter import palette
from raycrafter.gui.tool_icons import (
    FOCUS_LOCKED_COLOUR,
    RETICLE_PALENESS,
    _paler,
    nearest_focus_icon,
)

SIZE = 36  # a large icon, so the pixels are easy to probe


def _image(mode: QIcon.Mode):  # needs the `application` fixture
    pixmap = nearest_focus_icon(SIZE).pixmap(QSize(SIZE, SIZE), mode)
    image = pixmap.toImage().scaled(SIZE, SIZE).convertToFormat(QImage.Format.Format_ARGB32)
    return image


def _ink_box(image, predicate):
    """(left, top, right, bottom) of the pixels satisfying the predicate, inside the ring."""
    inside = [
        (x, y)
        for x in range(SIZE)
        for y in range(SIZE)
        if (x - SIZE / 2) ** 2 + (y - SIZE / 2) ** 2 < (0.3 * SIZE) ** 2
        and predicate(QColor.fromRgba(image.pixel(x, y)))
    ]
    xs, ys = [p[0] for p in inside], [p[1] for p in inside]
    return min(xs), min(ys), max(xs), max(ys)


def test_reticle_is_paler_than_the_focus_red(application):
    """The ring is the focus red blended towards white, and the cross-hairs match it."""
    image = _image(QIcon.Mode.Normal)
    red = QColor(FOCUS_LOCKED_COLOUR)
    ring = QColor.fromRgba(image.pixel(SIZE // 2, round(SIZE / 2 - 0.36 * SIZE)))
    assert ring.alpha() > 200
    assert ring.red() > red.red() and ring.green() > red.green() and ring.blue() > red.blue()
    assert ring.green() > 0.4 * 255  # about halfway to white, not nearly the full red


def test_f_is_dark_grey_and_centred_both_ways(application):
    image = _image(QIcon.Mode.Normal)
    dark = lambda c: c.alpha() > 200 and c.red() < 140 and abs(c.red() - c.blue()) < 40  # noqa: E731
    left, top, right, bottom = _ink_box(image, dark)
    assert abs((left + right) / 2 - (SIZE - 1) / 2) <= 1
    assert abs((top + bottom) / 2 - (SIZE - 1) / 2) <= 1
    assert bottom - top > 0.4 * SIZE  # big: most of the ring's inner height
    assert QColor(palette.LENGTH).red() < 140  # the colour used is that dark grey


def test_disabled_icon_is_grey_with_the_f_darker_than_the_reticle(application):
    """Greyed out, the f stays darker than the reticle, so it does not melt into the cross."""
    image = _image(QIcon.Mode.Disabled)
    grey = QColor(palette.TEXT_DISABLED)
    pale_grey = _paler(palette.TEXT_DISABLED, RETICLE_PALENESS)
    for x in range(SIZE):
        for y in range(SIZE):
            c = QColor.fromRgba(image.pixel(x, y))
            if c.alpha() > 250:  # the grey, the pale grey, or a blend where the f meets the cross
                fraction = (c.red() - grey.red()) / (pale_grey.red() - grey.red())
                assert -0.05 < fraction < 1.05
                blend = [g + fraction * (p - g) for g, p in zip(grey.getRgb(), pale_grey.getRgb())]
                assert (c.green(), c.blue()) == pytest.approx(blend[1:3], abs=3)
    ring = QColor.fromRgba(image.pixel(SIZE // 2, round(SIZE / 2 - 0.36 * SIZE)))
    assert ring.red() == pytest.approx(pale_grey.red(), abs=2)
    letter = lambda c: c.alpha() > 200 and abs(c.red() - grey.red()) <= 2  # noqa: E731
    left, top, right, bottom = _ink_box(image, letter)
    assert bottom - top > 0.4 * SIZE


def test_cross_hairs_are_pale_red_and_run_past_the_ring(application):
    image = _image(QIcon.Mode.Normal)
    for x, y in ((round(0.04 * SIZE), SIZE // 2), (SIZE // 2, round(0.04 * SIZE))):
        c = QColor.fromRgba(image.pixel(x, y))
        assert c.alpha() > 150 and c.red() > c.green() + 20 and c.green() > 100
