"""The "Card" tab (#448): the light as it would look on an alignment card held in the beam.

A matte black card with a crosshair and rings printed on it, and on it the light of every
field, glowing in its wavelength's colour: brighter where more light falls, whitening where
it is brightest, as a laser spot on a card does. The card is held at the plane chosen in the
drop-down above it (``core.alignment_card.card_planes``: the image plane, the evaluation plane
while it is separate, or any surface), and follows it as it is dragged. The card has a fixed
size, as a real one does: its rings are 5 to 25 mm across, every 5 mm
(``core.alignment_card.RING_DIAMETERS_MM``), labelled with their diameters in mm, and the
card's print is drawn once. The heading gives the selected field's beam diameter
(D4-sigma, ``diameter_text``).

``AlignmentCardPanel.refresh`` computes ``core.alignment_card`` on the model and draws it. The
main window calls it on every change while the tab is in front, with fewer rays while
something is dragged (``core.alignment_card.DRAG_TOTAL_RAYS``). The picture includes a Gaussian
beam's diffraction, not the finer detail such as the rings round a sharply cut beam: the user
docs say so, the card does not (Rob, 261221).
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainterPath
from PyQt6.QtWidgets import QGraphicsPathItem, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.alignment_card import (
    CARD_HALF_WIDTH_MM,
    DRAG_TOTAL_RAYS,
    RING_DIAMETERS_MM,
    SETTLED_TOTAL_RAYS,
    AlignmentCardResult,
    card_planes,
    default_card_plane,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import colour_with_alpha, style_plot

VIEW_MARGIN = 1.05  # the view reaches a little past the card, so its corners show
CORNER_MM = 1.5  # the radius of the card's corners
# How the light glows: a pixel of irradiance n (1 the brightest) is lit 1 - exp(-GLOW_GAIN n),
# scaled to 1 at n = 1, and whitens above WHITEN_FROM, at most by WHITEN_MOST, as a bright
# spot on a card burns white in the middle.
GLOW_GAIN = 3.0
WHITEN_FROM = 0.6
WHITEN_MOST = 0.45
PRINT_ALPHA = 200  # of the printed lines, so that the light shows through them
RING_LABEL_PT = 8


def ring_labels() -> list[str]:
    """The rings' diameters as printed on the card, from the inside out: bare numbers of mm,
    so that they fit between the rings."""
    return [f"{diameter_mm:g}" for diameter_mm in RING_DIAMETERS_MM]


def length_text(length_mm: float) -> str:
    """A beam width for the heading, to 0.1 of its unit: in mm from 1 mm, in µm below, and
    "<1 µm" below 1 µm (a focus is rarely that small, as the card includes diffraction)."""
    length_um = 1000.0 * length_mm
    if round(length_um, 1) < 1.0:
        return "<1 µm"
    if round(length_um, 1) < 1000.0:
        return f"{length_um:.1f} µm"
    return f"{length_mm:.1f} mm"


def diameter_text(result: AlignmentCardResult) -> str:
    """The heading's readout: the selected field's beam diameter (D4-sigma, the user docs
    explain it), "beam Ø 12.0 mm"; across x and y, "beam 12.0 × 9.8 mm", only where they
    differ by more than 1 % and read differently. "" with no light.

    Both rules are needed: at a focus the two widths are a tiny fraction of a micron, far
    apart as shares of each other but both "<1 µm"; and 1 % apart they may round differently.
    """
    x_mm, y_mm = result.diameter_x_mm, result.diameter_y_mm
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return ""
    x_text, y_text = length_text(x_mm), length_text(y_mm)
    if x_text == y_text or abs(x_mm - y_mm) <= 0.01 * max(x_mm, y_mm):
        return f"beam Ø {length_text(max(x_mm, y_mm))}"
    x_number, x_unit = x_text.rsplit(" ", 1)
    if x_unit == y_text.rsplit(" ", 1)[1] and not x_text.startswith("<"):
        x_text = x_number  # the unit once: "12.0 × 9.8 mm"
    return f"beam {x_text} × {y_text}"


def heading_text(result: AlignmentCardResult) -> str:
    """The heading's readout: the beam's diameter and, where polarisers or beam splitter cubes
    take some of the light, how much is left, without "beam" to fit: "Ø 3.0 mm, 51 % of light"."""
    text = diameter_text(result)
    if not text or result.light_share > 0.995:
        return text
    percent = 100.0 * result.light_share
    return f"{text.removeprefix('beam ')}, {'<1' if percent < 0.5 else f'{percent:.0f}'} % of light"


def glowing_picture(result: AlignmentCardResult) -> np.ndarray:
    """The card's picture under the light, as rows (along y) of RGB from 0 to 1: the card's
    black, lit by each wavelength's light in its colour (``palette.spectral_rgb`` at full
    brightness: the near infrared is drawn red), whitening where it is brightest. What
    polarisers and beam splitter cubes take from it dims it in proportion."""
    card = np.array(QColor(palette.CARD).getRgbF()[:3])
    shape = result.lights[0].irradiance.shape if result.lights else (1, 1)
    light = np.zeros((*shape, 3))
    total = np.zeros(shape)
    for each in result.lights:
        colour = np.array(palette.spectral_rgb(each.wavelength_nm))
        colour = colour / max(colour.max(), 1e-9)
        glow = (1.0 - np.exp(-GLOW_GAIN * each.irradiance)) / (1.0 - math.exp(-GLOW_GAIN))
        light += each.share * glow[..., None] * colour
        total += each.share * each.irradiance
    lit = np.clip(card + light, 0.0, 1.0)
    whiten = WHITEN_MOST * np.clip((total - WHITEN_FROM) / (1.0 - WHITEN_FROM), 0.0, 1.0) ** 2
    return lit * (1.0 - whiten[..., None]) + whiten[..., None]


def on_card(pixels: int) -> np.ndarray:
    """True for each pixel of the card's square picture (``pixels`` across) that is on the
    card, False for those beyond its rounded corners (``CORNER_MM``)."""
    pixel_mm = 2.0 * CARD_HALF_WIDTH_MM / pixels
    centres_mm = (np.arange(pixels) + 0.5) * pixel_mm - CARD_HALF_WIDTH_MM
    # How far each pixel is inside the square the corners' circles are centred on.
    past = np.clip(np.abs(centres_mm) - (CARD_HALF_WIDTH_MM - CORNER_MM), 0.0, None)
    return past[:, None] ** 2 + past[None, :] ** 2 <= CORNER_MM**2


class AlignmentCardPanel(QWidget):
    """A drop-down of planes over the card held at the chosen one.

    Until the user picks a plane the panel follows ``default_card_plane`` (the evaluation
    plane while it is separate, else the image plane); once they have, it keeps their choice
    for as long as it is there. ``choice_changed`` is emitted when they pick one: the window
    then redraws it.
    """

    choice_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.plane_box = CurrentFirstComboBox()
        self.plane_box.setToolTip("Plane the card is held at")
        self.plane_box.setAccessibleName("Plane")
        self.plane_box.setMinimumWidth(183)
        self.plane_box.setMaximumWidth(225)
        self.plane_box.activated.connect(self._on_plane_chosen)
        self.chosen_key: str | None = None  # None until the user picks one
        self.result: AlignmentCardResult | None = None  # the last drawn, for tests

        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget)
        plot = self.plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        for side in ("left", "bottom"):
            plot.hideAxis(side)
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setMenuEnabled(False)
        self.card = QGraphicsPathItem()
        self.card.setBrush(pg.mkBrush(palette.CARD))
        self.card.setPen(pg.mkPen(None))
        self.card.setZValue(-10)
        half = CARD_HALF_WIDTH_MM
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(-half, -half, 2 * half, 2 * half), CORNER_MM, CORNER_MM)
        self.card.setPath(outline)
        plot.addItem(self.card)
        self.picture = pg.ImageItem(axisOrder="row-major")
        plot.addItem(self.picture)
        self.printed = self._print()  # the crosshair, rings and their labels
        view = VIEW_MARGIN * half
        plot.setRange(xRange=(-view, view), yRange=(-view, view), padding=0)
        self.plots = (self.plot_widget,)
        # A plot widget asks for ~480 px of height, which squeezed the side view away (#288).
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(self.plane_box, stretch=1)
        self.heading_controls = QWidget()
        self.heading_controls.setLayout(controls)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.plot_widget, stretch=1)

    def refresh(self, model: OpticalModel, dragging: bool = False) -> None:
        """List the planes, and trace and draw the light on the card at the chosen one: with
        fewer rays while something is ``dragging``."""
        state = model.state
        planes = card_planes(state)
        keys = [plane.key for plane in planes]
        if self.chosen_key not in keys:
            self.chosen_key = None  # its element was removed: follow the default again
        shown = self.chosen_key or default_card_plane(state).key
        self.plane_box.blockSignals(True)
        self.plane_box.clear()
        for plane in planes:
            self.plane_box.addItem(plane.label, plane.key)
        self.plane_box.setCurrentIndex(self.plane_box.findData(shown))
        self.plane_box.blockSignals(False)
        self.heading_controls.setToolTip(self.plane_box.currentText())
        total_rays = DRAG_TOTAL_RAYS if dragging else SETTLED_TOTAL_RAYS
        self.show_result(model.compute_alignment_card(shown, total_rays))

    def show_result(self, result: AlignmentCardResult) -> None:
        """Draw the light on the card and give the readout. Nothing but the light changes on
        the card (Rob, 261221): with none, the heading says so and the plot's tooltip why."""
        self.result = result
        if result.unavailable_reason:
            self.picture.clear()
            self.setProperty("headingValue", "no light")
            self.plot_widget.setToolTip(result.unavailable_reason)
            return
        rgb = glowing_picture(result)
        alpha = on_card(rgb.shape[0])[..., None].astype(float)
        rgba = (255 * np.concatenate([rgb, alpha], axis=2)).astype(np.uint8)
        self.picture.setImage(rgba, levels=(0, 255))
        # After the image: before it has one, pyqtgraph does not keep the rect.
        half = CARD_HALF_WIDTH_MM
        self.picture.setRect(QRectF(-half, -half, 2 * half, 2 * half))
        self.plot_widget.setToolTip("")
        self.setProperty("headingValue", heading_text(result))

    def _print(self) -> list[pg.GraphicsObject]:
        """Print the crosshair across the card, and the rings with their diameters just inside
        them, above the horizontal line; the items printed."""
        plot = self.plot_widget.getPlotItem()
        pen = pg.mkPen(colour_with_alpha(palette.CARD_PRINT, PRINT_ALPHA), width=1)
        half = CARD_HALF_WIDTH_MM
        printed = [
            plot.plot(x, y, pen=pen) for x, y in (([-half, half], [0, 0]), ([0, 0], [-half, half]))
        ]
        for diameter_mm, text in zip(RING_DIAMETERS_MM, ring_labels()):
            printed.append(plot.plot(*circle_outline(diameter_mm / 2), pen=pen))
            label = pg.TextItem(color=palette.CARD_PRINT, anchor=(1, 1))
            label.setHtml(f'<span style="font-size: {RING_LABEL_PT}pt">{text}</span>')
            label.setPos(diameter_mm / 2, 0.0)
            plot.addItem(label)
            printed.append(label)
        for item in printed:
            item.setZValue(5)
        return printed

    def _on_plane_chosen(self, position: int) -> None:
        key = self.plane_box.itemData(position, Qt.ItemDataRole.UserRole)
        if key is not None:
            self.chosen_key = key
            self.choice_changed.emit()
