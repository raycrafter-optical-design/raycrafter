"""The context bar's controls for a fold mirror, selected or being placed.

A shape drop-down, the boxes of that shape's sizes, the angle of incidence, and the direction
the mirror turns the light. The limits are those of ``raycrafter.core.fold_mirrors``.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from raycrafter.core.fold_mirrors import INCIDENCE_RANGE_DEG, SIZE_RANGE_MM
from raycrafter.core.plot_geometry import TURN_DIRECTIONS, mirror_turn_text
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX

SHAPE_BOX_WIDTH_PX = 130
SIZE_BOX_WIDTH_PX = 68
ANGLE_BOX_WIDTH_PX = 62
DIRECTION_BOX_WIDTH_PX = 116
OTHER_DIRECTION = "other"  # the direction drop-down's data for an angle that has no name
SHAPE_LABELS = {
    MirrorShape.ROUND: "Round",
    MirrorShape.RECTANGLE: "Rectangular",
    MirrorShape.ELLIPSE: "Elliptical (45°)",
}

# Per size: the setting, the shapes that have it, and per shape its label and tooltip.
SIZE_CONTROLS = (
    (
        "diameter_mm",
        {
            MirrorShape.ROUND: ("⌀ =", "Diameter of the face"),
            MirrorShape.ELLIPSE: (
                "minor ⌀ =",
                "The ellipse's minor diameter, across the tilt; along the tilt it is "
                "√2 times as long, so that the face is round seen along the beam at 45°",
            ),
        },
    ),
    (
        "width_mm",
        {MirrorShape.RECTANGLE: ("width =", "Size of the face across the tilt")},
    ),
    (
        "length_mm",
        {MirrorShape.RECTANGLE: ("length =", "Size of the face along the tilt")},
    ),
)


class MirrorSettings(QWidget):
    """The settings of one fold mirror.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: keyword arguments for ``OpticalModel.set_mirror``.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Mirror"))

        self.shape_box = CurrentFirstComboBox()
        for shape, text in SHAPE_LABELS.items():
            self.shape_box.addItem(text, shape)
        self.shape_box.setFixedSize(SHAPE_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        self.shape_box.setToolTip("The outline of the mirror's face")
        self.shape_box.activated.connect(
            lambda row: self.settings_changed.emit({"shape": self.shape_box.itemData(row)})
        )
        layout.addWidget(self.shape_box)

        # Per size: its label and box; the labels change with the shape (see show_mirror).
        self.size_boxes: dict[str, QDoubleSpinBox] = {}
        self.size_labels: dict[str, QLabel] = {}
        for key, _per_shape in SIZE_CONTROLS:
            self.size_labels[key] = QLabel()
            self.size_boxes[key] = self._spin_box(
                key, SIZE_RANGE_MM, " mm", SIZE_BOX_WIDTH_PX, layout, self.size_labels[key]
            )

        self.incidence_box = self._spin_box(
            "incidence_deg", INCIDENCE_RANGE_DEG, "°", ANGLE_BOX_WIDTH_PX, layout,
            QLabel("angle ="),
        )  # fmt: skip
        self.incidence_box.setToolTip(
            "Angle of incidence: between the light's direction and the mirror's normal. "
            "The light path turns by 180° minus twice this."
        )

        layout.addWidget(QLabel("turns"))
        self.direction_box = CurrentFirstComboBox()
        for angle_deg, _name in TURN_DIRECTIONS:
            text = mirror_turn_text(angle_deg, short=True).capitalize()
            self.direction_box.addItem(text, angle_deg)
        self.direction_box.addItem("Other angle", OTHER_DIRECTION)
        self.direction_box.setFixedSize(DIRECTION_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        self.direction_box.setToolTip(
            "Which way the light turns, as the side view is seen: up or down the screen, away "
            "from the viewer or towards the viewer. The drawing stays straight."
        )
        self.direction_box.activated.connect(self._direction_chosen)
        layout.addWidget(self.direction_box)

        self.direction_angle_box = self._spin_box(
            "turn_deg", (0.0, 359.9), "°", ANGLE_BOX_WIDTH_PX, layout
        )
        self.direction_angle_box.setWrapping(True)
        self.direction_angle_box.setToolTip(
            "The direction as an angle: 0° is away from the viewer, 90° up, "
            "180° towards the viewer and 270° down"
        )

    def _spin_box(
        self,
        key: str,
        limits: tuple[float, float],
        suffix: str,
        width_px: int,
        layout: QHBoxLayout,
        label: QLabel | None = None,
    ) -> QDoubleSpinBox:
        """A box for the setting ``key``, with its label before it, added to the layout."""
        box = QDoubleSpinBox()
        box.setRange(*limits)
        box.setDecimals(1)
        box.setSuffix(suffix)
        box.setKeyboardTracking(False)  # a number being typed is applied once, when done
        box.setFixedSize(width_px, CONTEXT_BAR_BOX_HEIGHT_PX)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
        if label is not None:
            layout.addWidget(label)
        layout.addWidget(box)
        return box

    def _direction_chosen(self, row: int) -> None:
        """A named direction sets its angle; "Other angle" leaves it to the box beside it."""
        angle_deg = self.direction_box.itemData(row)
        if angle_deg != OTHER_DIRECTION:
            self.settings_changed.emit({"turn_deg": angle_deg})
        else:
            self.direction_angle_box.setFocus()

    def show_mirror(self, mirror: PlacedMirror) -> None:
        """Show a mirror's settings, without emitting ``settings_changed``."""
        self.shape_box.setCurrentIndex(self.shape_box.findData(mirror.shape))
        for key, per_shape in SIZE_CONTROLS:
            shown = mirror.shape in per_shape
            self.size_labels[key].setVisible(shown)
            self.size_boxes[key].setVisible(shown)
            if shown:
                text, tooltip = per_shape[mirror.shape]
                self.size_labels[key].setText(text)
                self.size_boxes[key].setToolTip(tooltip)
                self._set_value(self.size_boxes[key], getattr(mirror, key))
        self._set_value(self.incidence_box, mirror.incidence_deg)
        self._set_value(self.direction_angle_box, mirror.turn_deg)
        row = self.direction_box.findData(OTHER_DIRECTION)
        for angle_deg, _name in TURN_DIRECTIONS:
            if abs((mirror.turn_deg - angle_deg + 180.0) % 360.0 - 180.0) < 1e-9:
                row = self.direction_box.findData(angle_deg)
        self.direction_box.setCurrentIndex(row)

    @staticmethod
    def _set_value(box: QDoubleSpinBox, value: float) -> None:
        """Show a value in a box without emitting ``valueChanged``; a box being typed in is
        left alone when it already shows the value."""
        if box.value() != round(value, box.decimals()):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
