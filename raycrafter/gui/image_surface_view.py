"""A curved image surface in the window: its curve on the side view and its radius box.

With the Move tool a click on the image plane selects it, and the context bar then holds the
boxes for its tangential and sagittal radii, "Bowl", which keeps the two equal, and the conic
constant of a bowl. Aspheric terms (from a file or a script) are kept, and only named. The side
view's straight image line stays as the thing that is dragged, at the vertex of the
surface; for a curved image it is drawn thin and the surface itself solid. It is kept apart
from ``raycrafter.gui.side_view`` and ``raycrafter.gui.context_bar`` to keep those files a
manageable size.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.image_surface import (
    FLAT_IMAGE,
    SMALLEST_IMAGE_RADIUS_MM,
    ImageShape,
    image_aperture_marks,
    image_half_height_mm,
    image_profile,
    image_sag_mm,
    image_shape,
)
from raycrafter.gui.bar_controls import group, number_box, page_row
from raycrafter.gui.style import check_box

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.side_view import SideView

GRAB_HALF_WIDTH_PX = 6  # a click this near the image line or its curve is on it
CURVE_Z_VALUE = 15  # above the rays, below the detector
CURVE_WIDTH_PX = 3
STATUS_MESSAGE_MS = 8000
LARGEST_RADIUS_MM = 1e7  # of the box
BOX_WIDTH_PX = 106
CONIC_BOX_WIDTH_PX = 76
# One press of an arrow changes the curvature (1 / radius) by this much, so that the steps
# are even in the shape of the surface: from flat the radius goes 2000, 1000, 667, 500 mm.
CURVATURE_STEP_PER_MM = 0.0005
FLAT_TEXT = "flat"
LARGEST_CONIC = 1e4  # of the box, either way
CONIC_STEP = 0.1
RADIUS_TIP = (
    "Positive: the centre of curvature is beyond the image; negative: towards the lenses. "
    "The arrows bend the surface a step at a time. Type a radius in mm, or 0 for flat."
)
TANGENTIAL_TIP = (
    "Tangential radius of the image surface: in the y-z plane, which the side view shows. "
    + RADIUS_TIP
)
SAGITTAL_TIP = "Sagittal radius of the image surface: in the x-z plane. " + RADIUS_TIP
BOWL_TIP = (
    "Keep the two radii equal, so that the image is a bowl (part of a sphere). Untick to "
    "set them apart (a toroid, or a cylinder with one flat). Ticking gives the sagittal "
    "radius the tangential one."
)
CONIC_TIP = "Conic constant of a bowl: 0 is a sphere, -1 a paraboloid"
ASPHERIC_TIP = "The image has aspheric terms (a flat or toroidal image drops them)"


class ImageRadiusSpinBox(QDoubleSpinBox):
    """A radius in mm, with 0 standing for a flat surface and shown as "flat"."""

    def __init__(self) -> None:
        super().__init__()
        number_box(BOX_WIDTH_PX, (-LARGEST_RADIUS_MM, LARGEST_RADIUS_MM), 3, box=self)

    def textFromValue(self, value: float) -> str:
        """The radius with its unit, or "flat"."""
        if value == 0.0:
            return FLAT_TEXT
        return f"{value:.3f}".rstrip("0").rstrip(".") + " mm"

    @staticmethod
    def _number_text(text: str) -> str:
        return text.strip().lower().removesuffix("mm").strip().replace(",", ".")

    def valueFromText(self, text: str) -> float:
        """The radius typed; 0 for "flat" or nothing."""
        try:
            return float(self._number_text(text))
        except ValueError:
            return 0.0

    def validate(self, text: str, position: int) -> tuple[QValidator.State, str, int]:
        """Allow numbers, with or without the unit, and the word "flat"."""
        number = self._number_text(text)
        state = QValidator.State.Invalid
        if number == FLAT_TEXT:
            state = QValidator.State.Acceptable
        elif number in ("", "-", "+", ".", "-.") or FLAT_TEXT.startswith(number):
            state = QValidator.State.Intermediate
        else:
            try:
                if abs(float(number)) <= LARGEST_RADIUS_MM:
                    state = QValidator.State.Acceptable
            except ValueError:
                pass
        return state, text, position

    def stepBy(self, steps: int) -> None:
        """Bend the surface ``steps`` steps of curvature, stopping at flat on the way
        from one side to the other."""
        self.interpretText()
        before = 0.0 if self.value() == 0.0 else 1.0 / self.value()
        after = before + steps * CURVATURE_STEP_PER_MM
        if abs(after) < 1e-9 or before * after < 0.0:
            self.setValue(0.0)
            return
        limit = 1.0 / SMALLEST_IMAGE_RADIUS_MM
        self.setValue(1.0 / min(max(after, -limit), limit))

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        """Both arrows always work: they bend the surface one way or the other."""
        flags = QAbstractSpinBox.StepEnabledFlag
        return flags.StepUpEnabled | flags.StepDownEnabled


NO_APERTURE_TEXT = "none"
APERTURE_TIP = (
    "Clear radius of the image surface: a round opening centred on the axis, as a sensor's "
    "edge, a field stop at the image, a pinhole or a fibre core. Rays that reach the image "
    "outside it count as lost in the share of the light that gets through. Type a radius in "
    "mm, or 0 for none."
)
LARGEST_APERTURE_MM = 1e4


class ImageApertureSpinBox(QDoubleSpinBox):
    """The clear radius of the image surface in mm, with 0 standing for none."""

    def __init__(self) -> None:
        super().__init__()
        number_box(BOX_WIDTH_PX, (0.0, LARGEST_APERTURE_MM), 3, box=self)
        self.setSpecialValueText(NO_APERTURE_TEXT)
        self.setSuffix(" mm")


class ImageRadiusControl(QWidget):
    """The context bar's boxes for the two radii of the image surface, "Bowl", its conic
    constant and the clear radius of the image.

    ``radii_chosen`` gives the tangential and sagittal radius (mm, 0: flat) whenever the user
    changes them, ``conic_chosen`` the conic constant, and ``aperture_chosen`` the clear radius
    (mm, 0: none).
    """

    radii_chosen = pyqtSignal(float, float)
    conic_chosen = pyqtSignal(float)
    aperture_chosen = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.tangential_box = self._add_box(layout, "Tangential R", TANGENTIAL_TIP)
        self.sagittal_box = self._add_box(layout, "Sagittal R", SAGITTAL_TIP)
        self.bowl = check_box("Bowl")
        self.bowl.setToolTip(BOWL_TIP)
        self.bowl.setChecked(True)
        layout.addWidget(self.bowl)
        label = QLabel("Conic")
        label.setToolTip(CONIC_TIP)
        self.conic_box = number_box(CONIC_BOX_WIDTH_PX, (-LARGEST_CONIC, LARGEST_CONIC), 4)
        self.conic_box.setSingleStep(CONIC_STEP)
        self.conic_box.setToolTip(CONIC_TIP)
        layout.addWidget(group(label, self.conic_box))
        label = QLabel("Clear radius")
        label.setToolTip(APERTURE_TIP)
        self.aperture_box = ImageApertureSpinBox()
        self.aperture_box.setToolTip(APERTURE_TIP)
        layout.addWidget(group(label, self.aperture_box))
        # Last on the page and with its room kept, so that it moves nothing.
        self.aspheric_label = QLabel("+ aspheric")
        self.aspheric_label.setToolTip(ASPHERIC_TIP)
        keep_room = self.aspheric_label.sizePolicy()
        keep_room.setRetainSizeWhenHidden(True)
        self.aspheric_label.setSizePolicy(keep_room)
        layout.addWidget(self.aspheric_label)

        self.conic_box.valueChanged.connect(lambda value: self.conic_chosen.emit(value))
        self.aperture_box.valueChanged.connect(lambda value: self.aperture_chosen.emit(value))
        self.tangential_box.valueChanged.connect(lambda _value: self._chosen(self.tangential_box))
        self.sagittal_box.valueChanged.connect(lambda _value: self._chosen(self.sagittal_box))
        self.bowl.toggled.connect(self._on_bowl_toggled)

    def _add_box(self, layout: QHBoxLayout, text: str, tip: str) -> ImageRadiusSpinBox:
        label = QLabel(text)
        label.setToolTip(tip)
        box = ImageRadiusSpinBox()
        box.setToolTip(tip)
        layout.addWidget(group(label, box))
        return box

    def _chosen(self, changed: ImageRadiusSpinBox) -> None:
        """Report the radii after the user changed one box; with "Bowl", both take its value."""
        if self.bowl.isChecked():
            for box in (self.tangential_box, self.sagittal_box):
                _show(box, changed.value())
        self.radii_chosen.emit(self.tangential_box.value(), self.sagittal_box.value())

    def _on_bowl_toggled(self, checked: bool) -> None:
        if checked and self.sagittal_box.value() != self.tangential_box.value():
            self._chosen(self.tangential_box)

    def select(self, shape: ImageShape) -> None:
        """Show the shape of an image just selected, ticking "Bowl" if its radii are equal."""
        self._set_bowl(shape.is_round)
        self.show_shape(shape)

    def show_shape(self, shape: ImageShape) -> None:
        """Show the design's shape without reporting it as a change. Unequal radii untick
        "Bowl"; equal ones leave it as the user has it. The conic constant is greyed for an
        image that can have none."""
        if not shape.is_round:
            self._set_bowl(False)
        _show(self.tangential_box, _zero_if_flat(shape.tangential_radius_mm))
        _show(self.sagittal_box, _zero_if_flat(shape.sagittal_radius_mm))
        _show(self.conic_box, shape.conic)
        self.conic_box.setEnabled(shape.is_round and math.isfinite(shape.tangential_radius_mm))
        self.aspheric_label.setVisible(bool(shape.aspheric_coefficients))

    def show_aperture(self, semi_aperture_mm: float | None) -> None:
        """Show the design's clear radius (None: none) without reporting it as a change."""
        value = 0.0 if semi_aperture_mm is None else semi_aperture_mm
        if round(value, 3) == round(self.aperture_box.value(), 3):
            return
        self.aperture_box.blockSignals(True)
        self.aperture_box.setValue(value)
        self.aperture_box.blockSignals(False)

    def _set_bowl(self, checked: bool) -> None:
        self.bowl.blockSignals(True)
        self.bowl.setChecked(checked)
        self.bowl.blockSignals(False)


def _zero_if_flat(radius_mm: float) -> float:
    """A radius as its box has it: 0 for flat."""
    return 0.0 if math.isinf(radius_mm) else radius_mm


def _show(box: QDoubleSpinBox, value: float) -> None:
    """Put ``value`` in the box without reporting it, unless the box shows it already."""
    if round(value, box.decimals()) == round(box.value(), box.decimals()):
        return
    box.blockSignals(True)
    box.setValue(value)
    box.blockSignals(False)


def set_radius(window: MainWindow, tangential_mm: float, sagittal_mm: float) -> None:
    """Curve the image to the radii chosen (0: flat), or say why that cannot be. A bowl keeps
    its conic constant and aspheric terms; a flat image or a toroid drops them."""
    shape = image_shape(window.model.state)
    if tangential_mm != sagittal_mm or tangential_mm == 0.0:
        shape = FLAT_IMAGE  # nothing to keep
    _set_shape(window, tangential_mm, sagittal_mm, shape.conic, shape.aspheric_coefficients)


def set_conic(window: MainWindow, conic: float) -> None:
    """Give the image, a bowl, this conic constant."""
    shape = image_shape(window.model.state)
    radius_mm = shape.tangential_radius_mm
    _set_shape(window, radius_mm, radius_mm, conic, shape.aspheric_coefficients)


def _set_shape(
    window: MainWindow,
    tangential_mm: float,
    sagittal_mm: float,
    conic: float,
    aspheric_coefficients: tuple[float, ...],
) -> None:
    """Give the image this shape, or say why that cannot be."""
    try:
        window.model.set_image_radius(tangential_mm, sagittal_mm, conic, aspheric_coefficients)
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        window.context_bar.image_radius.show_shape(image_shape(window.model.state))
        return
    window.request_update(undo_merge_key="image radius")  # a run of steps undoes at once


def set_aperture(window: MainWindow, semi_aperture_mm: float) -> None:
    """Give the image a clear radius (0: none), or say why that cannot be."""
    try:
        window.model.set_image_semi_aperture(semi_aperture_mm)
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        window.context_bar.image_radius.show_aperture(window.model.state.image_semi_aperture_mm)
        return
    window.request_update(undo_merge_key="image aperture")  # a run of steps undoes at once


class SideImageSurface:
    """The image surface on the side view: the curve of a curved one, and its selection.

    Parameters
    ----------
    view : SideView
        The side view: its model and plot are used, and its ``image_selected`` signal
        emitted.

    Attributes
    ----------
    selected : bool
        Whether the image plane is selected, which shows its radii in the context bar.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.selected = False
        self.curve = pg.PlotCurveItem(pen=self._curve_pen())
        self.curve.setZValue(CURVE_Z_VALUE)
        view.getPlotItem().addItem(self.curve, ignoreBounds=True)
        # The bars at the edge of the image's clear opening, if it has one.
        self.opening = pg.PlotCurveItem(pen=pg.mkPen(palette.IMAGE, width=CURVE_WIDTH_PX + 1))
        self.opening.setZValue(CURVE_Z_VALUE)
        view.getPlotItem().addItem(self.opening, ignoreBounds=True)

    def _curve_pen(self):
        colour = palette.ACCENT if self.selected else palette.IMAGE
        return pg.mkPen(colour, width=CURVE_WIDTH_PX, style=Qt.PenStyle.SolidLine)

    def update(self, image_z_mm: float) -> None:
        """Draw the surface with its vertex at ``image_z_mm``, or nothing for a flat image (in
        the section shown, #449)."""
        state = self.view.drawn_state
        self._update_opening(state, image_z_mm)
        if image_shape(state).is_flat_in_side_view:
            self.curve.setVisible(False)
            return
        z, y = image_profile(state, image_half_height_mm(state))
        self.curve.setData(z + (image_z_mm - state.image_z), y)
        self.curve.setVisible(True)

    def _update_opening(self, state, image_z_mm: float) -> None:
        """Draw the bars of the image's clear opening, moved with the image line."""
        z, y = image_aperture_marks(state)
        self.opening.setVisible(z.size > 0)
        if z.size:
            self.opening.setData(z + (image_z_mm - state.image_z), y, connect="pairs")

    def is_at(self, scene_position: QPointF) -> bool:
        """True if the pointer is on the image: its caption, its line, or its curve."""
        if self.view.image_label.sceneBoundingRect().contains(scene_position):
            return True
        view_box = self.view.getPlotItem().vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            return False
        state = self.view.drawn_state
        height_mm = view_box.mapSceneToView(scene_position).y()
        surface_z = [state.image_z]
        curved = not image_shape(state).is_flat_in_side_view
        if curved and abs(height_mm) <= image_half_height_mm(state):
            sag_mm = float(image_sag_mm(image_shape(state), 0.0, height_mm))
            surface_z.append(state.image_z + sag_mm)
        return any(
            abs(scene_position.x() - view_box.mapViewToScene(QPointF(z, height_mm)).x())
            <= GRAB_HALF_WIDTH_PX
            for z in surface_z
        )

    def set_selected(self, selected: bool) -> None:
        """Select the image plane, or deselect it, and emit ``image_selected``."""
        if selected == self.selected:
            return
        self.selected = selected
        self.curve.setPen(self._curve_pen())
        self.view.restyle_image_line()
        self.view.image_selected.emit(selected)
