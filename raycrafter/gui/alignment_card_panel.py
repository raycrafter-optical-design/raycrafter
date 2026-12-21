"""The "Card" tab (#448): the light as it would look on an alignment card held in the beam.

A matte black card with a crosshair and rings printed on it, and on it the light of every
field, glowing in its wavelength's colour: brighter where more light falls, whitening where
it is brightest, as a laser spot on a card does. The card is held at the plane chosen in the
drop-down above it (``core.alignment_card.card_planes``: the image plane, the evaluation plane
while it is separate, or any surface), and follows it as it is dragged. The rings are labelled
with their radius; the heading gives the selected field's D4-sigma diameter.

``AlignmentCardPanel.refresh`` computes ``core.alignment_card`` on the model and draws it. The
main window calls it on every change while the tab is in front, with fewer rays while
something is dragged (``core.alignment_card.DRAG_TOTAL_RAYS``). The picture is geometric (no diffraction), which a line
on the card says.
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
    DRAG_TOTAL_RAYS,
    RING_COUNT,
    SETTLED_TOTAL_RAYS,
    AlignmentCardResult,
    card_planes,
    default_card_plane,
    rays_per_field,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import colour_with_alpha, style_plot

CARD_MARGIN = 1.12  # the card reaches this far past the outer ring, in rings' radii
VIEW_MARGIN = 1.18  # and the view a little further, so the card's corners show
CORNER_SHARE = 0.08  # the card's corners are rounded by this share of its half width
# How the light glows: a pixel of irradiance n (1 the brightest) is lit 1 - exp(-GLOW_GAIN n),
# scaled to 1 at n = 1, and whitens above WHITEN_FROM, at most by WHITEN_MOST, as a bright
# spot on a card burns white in the middle.
GLOW_GAIN = 3.0
WHITEN_FROM = 0.6
WHITEN_MOST = 0.45
PRINT_ALPHA = 200  # of the printed lines, so that the light shows through them
RING_LABEL_PT = 8


def ring_unit(ring_spacing_mm: float) -> tuple[str, float]:
    """The unit the rings' radii are printed in, and how many of it make a mm: µm on a card
    under 1 mm across the rings, else mm."""
    return ("µm", 1000.0) if RING_COUNT * ring_spacing_mm < 1.0 else ("mm", 1.0)


def ring_labels(ring_spacing_mm: float) -> list[str]:
    """The rings' radii as printed on the card, from the inside out, as bare numbers in
    ``ring_unit``, so that they fit between the rings."""
    _unit, scale = ring_unit(ring_spacing_mm)
    return [f"{number * ring_spacing_mm * scale:g}" for number in range(1, RING_COUNT + 1)]


def note_text(ring_spacing_mm: float) -> str:
    """The line at the foot of the card: the rings' spacing and its unit, and that the
    picture has no diffraction."""
    unit, scale = ring_unit(ring_spacing_mm)
    return f"rings every {ring_spacing_mm * scale:g} {unit} · geometric: no diffraction"


def diameter_text(result: AlignmentCardResult) -> str:
    """The heading's readout: the selected field's D4-sigma diameter, "" with no light."""
    x_mm, y_mm = result.diameter_x_mm, result.diameter_y_mm
    if not (math.isfinite(x_mm) and math.isfinite(y_mm)):
        return ""
    unit, scale = ("µm", 1000.0) if max(x_mm, y_mm) < 1.0 else ("mm", 1.0)
    if abs(x_mm - y_mm) <= 0.01 * max(x_mm, y_mm):
        return f"D4σ ⌀ {x_mm * scale:.3g} {unit}"
    return f"D4σ {x_mm * scale:.3g} × {y_mm * scale:.3g} {unit}"


def glowing_picture(result: AlignmentCardResult) -> np.ndarray:
    """The card's picture under the light, as rows (along y) of RGB from 0 to 1: the card's
    black, lit by each wavelength's light in its colour (``palette.spectral_rgb`` at full
    brightness: the near infrared is drawn red), whitening where it is brightest."""
    card = np.array(QColor(palette.CARD).getRgbF()[:3])
    shape = result.lights[0].irradiance.shape if result.lights else (1, 1)
    light = np.zeros((*shape, 3))
    total = np.zeros(shape)
    for each in result.lights:
        colour = np.array(palette.spectral_rgb(each.wavelength_nm))
        colour = colour / max(colour.max(), 1e-9)
        glow = (1.0 - np.exp(-GLOW_GAIN * each.irradiance)) / (1.0 - math.exp(-GLOW_GAIN))
        light += glow[..., None] * colour
        total += each.irradiance
    lit = np.clip(card + light, 0.0, 1.0)
    whiten = WHITEN_MOST * np.clip((total - WHITEN_FROM) / (1.0 - WHITEN_FROM), 0.0, 1.0) ** 2
    return lit * (1.0 - whiten[..., None]) + whiten[..., None]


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
        plot.addItem(self.card)
        self.picture = pg.ImageItem(axisOrder="row-major")
        plot.addItem(self.picture)
        print_colour = colour_with_alpha(palette.CARD_PRINT, PRINT_ALPHA)
        self.print_pen = pg.mkPen(print_colour, width=1)
        self.printed: list[pg.GraphicsObject] = []  # the crosshair, rings and their labels
        self.plane_text = pg.TextItem(color=palette.CARD_PRINT, anchor=(0, 0), fill=palette.CARD)
        self.note_text = pg.TextItem(color=palette.CARD_PRINT, anchor=(0, 1), fill=palette.CARD)
        for text in (self.plane_text, self.note_text):
            text.setZValue(10)
            plot.addItem(text)
        self.empty_text = pg.TextItem(color=palette.CARD_PRINT, anchor=(0.5, 0.5))
        self.empty_text.setZValue(10)
        plot.addItem(self.empty_text)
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
        rays = rays_per_field(len(state.fields), total_rays)
        self.show_result(model.compute_alignment_card(shown, rays))

    def show_result(self, result: AlignmentCardResult) -> None:
        """Draw the card, the light on it, its print and the readout."""
        self.result = result
        plot = self.plot_widget.getPlotItem()
        half_width = result.half_width_mm
        card_half = CARD_MARGIN * half_width
        outline = QPainterPath()
        corner = CORNER_SHARE * card_half
        outline.addRoundedRect(
            QRectF(-card_half, -card_half, 2 * card_half, 2 * card_half), corner, corner
        )
        self.card.setPath(outline)

        if result.unavailable_reason:
            self.picture.clear()
            self.empty_text.setText(result.unavailable_reason)
            self.empty_text.setPos(0.0, 0.0)
        else:
            self.empty_text.setText("")
            rgb = (255 * glowing_picture(result)).astype(np.uint8)
            self.picture.setImage(rgb, levels=(0, 255))
            self.picture.setRect(QRectF(-half_width, -half_width, 2 * half_width, 2 * half_width))
        self._print(result)
        self.plane_text.setText(f"{result.plane.label} · z = {result.z_mm:.1f} mm")
        self.plane_text.setPos(-card_half * 0.95, card_half * 0.97)
        self.note_text.setText(note_text(result.ring_spacing_mm))
        self.note_text.setPos(-card_half * 0.95, -card_half * 0.97)
        view = VIEW_MARGIN * half_width
        plot.setRange(xRange=(-view, view), yRange=(-view, view), padding=0)
        self.setProperty("headingValue", diameter_text(result))

    def _print(self, result: AlignmentCardResult) -> None:
        """The crosshair across the card, and the rings with their radii beside them."""
        plot = self.plot_widget.getPlotItem()
        for item in self.printed:
            plot.removeItem(item)
        self.printed = []
        card_half = CARD_MARGIN * result.half_width_mm
        for x, y in (([-card_half, card_half], [0, 0]), ([0, 0], [-card_half, card_half])):
            self.printed.append(plot.plot(x, y, pen=self.print_pen))
        for number, text in enumerate(ring_labels(result.ring_spacing_mm), start=1):
            radius_mm = number * result.ring_spacing_mm
            self.printed.append(plot.plot(*circle_outline(radius_mm), pen=self.print_pen))
            # Just inside the ring, above the horizontal line, so the outer one stays on the card.
            label = pg.TextItem(color=palette.CARD_PRINT, anchor=(1, 1))
            label.setHtml(f'<span style="font-size: {RING_LABEL_PT}pt">{text}</span>')
            label.setPos(radius_mm, 0.0)
            plot.addItem(label)
            self.printed.append(label)
        for item in self.printed:
            item.setZValue(5)

    def _on_plane_chosen(self, position: int) -> None:
        key = self.plane_box.itemData(position, Qt.ItemDataRole.UserRole)
        if key is not None:
            self.chosen_key = key
            self.choice_changed.emit()
