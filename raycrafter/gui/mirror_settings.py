"""The context bar's controls for a fold mirror, selected or being placed.

A shape drop-down, the boxes of that shape's sizes, the angle of incidence, and the direction
the mirror turns the light. The limits are those of ``raycrafter.core.fold_mirrors``.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QLabel, QWidget

from raycrafter.core.fold_mirrors import INCIDENCE_RANGE_DEG, SIZE_RANGE_MM
from raycrafter.core.plot_geometry import TURN_DIRECTIONS, mirror_turn_text
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row

SHAPE_BOX_WIDTH_PX = 130
SIZE_BOX_WIDTH_PX = 106  # holds "1000.0 mm", with room for Linux's wider serif
ANGLE_BOX_WIDTH_PX = 74  # holds "359.9°", with room for Linux's wider serif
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
        layout = page_row(self)

        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        for shape, text in SHAPE_LABELS.items():
            self.shape_box.addItem(text, shape)
        self.shape_box.setToolTip("The outline of the mirror's face")
        self.shape_box.activated.connect(
            lambda row: self.settings_changed.emit({"shape": self.shape_box.itemData(row)})
        )
        layout.addWidget(group("Mirror", self.shape_box))

        # Per size: its label and box, in a group; the labels change with the shape (see
        # show_mirror), and a group is hidden while the shape has no such size.
        self.size_boxes: dict[str, QDoubleSpinBox] = {}
        self.size_labels: dict[str, QLabel] = {}
        self.size_groups: dict[str, QWidget] = {}
        for key, _per_shape in SIZE_CONTROLS:
            self.size_labels[key] = QLabel()
            self.size_boxes[key] = self._spin_box(key, SIZE_RANGE_MM, " mm", SIZE_BOX_WIDTH_PX)
            self.size_groups[key] = group(self.size_labels[key], self.size_boxes[key])
            layout.addWidget(self.size_groups[key])

        self.incidence_box = self._spin_box(
            "incidence_deg", INCIDENCE_RANGE_DEG, "°", ANGLE_BOX_WIDTH_PX
        )
        self.incidence_box.setToolTip(
            "Angle of incidence: between the light's direction and the mirror's normal. "
            "The light path turns by 180° minus twice this."
        )
        layout.addWidget(group("angle =", self.incidence_box))

        self.direction_box = drop_down(DIRECTION_BOX_WIDTH_PX)
        for angle_deg, _name in TURN_DIRECTIONS:
            text = mirror_turn_text(angle_deg, short=True).capitalize()
            self.direction_box.addItem(text, angle_deg)
        self.direction_box.addItem("Other angle", OTHER_DIRECTION)
        self.direction_box.setToolTip(
            "Which way the light turns, as the side view is seen: up or down the screen, away "
            "from the viewer or towards the viewer. The drawing stays straight."
        )
        self.direction_box.activated.connect(self._direction_chosen)

        self.direction_angle_box = self._spin_box("turn_deg", (0.0, 359.9), "°", ANGLE_BOX_WIDTH_PX)
        self.direction_angle_box.setWrapping(True)
        self.direction_angle_box.setToolTip(
            "The direction as an angle: 0° is away from the viewer, 90° up, "
            "180° towards the viewer and 270° down"
        )
        layout.addWidget(group("turns", self.direction_box, self.direction_angle_box))

    def _spin_box(
        self, key: str, limits: tuple[float, float], suffix: str, width_px: int
    ) -> QDoubleSpinBox:
        """A box for the setting ``key``, which reports its changes."""
        box = number_box(width_px, limits, 1, suffix)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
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
            self.size_groups[key].setVisible(shown)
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
