"""The context bar's controls for a mirror, selected or being placed.

A drop-down of the flat shapes and the curved faces (a sphere, paraboloid or other conic,
#373: round, for now), the boxes of the shape's sizes, and then either a flat fold mirror's
angle of incidence and the direction it turns the light, or a curved mirror's radius and conic
constant. The two sets share one slot (a stack as wide as the wider), so changing the face
moves nothing else. A flat mirror's "Scan" button opens its scan (``scan_settings``, #375). The
limits are those of ``raycrafter.core.fold_mirrors``.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QLabel, QPushButton, QStackedWidget, QWidget

from raycrafter.core.fold_mirrors import (
    CONIC_RANGE,
    DEFAULT_CURVED_RADIUS_MM,
    INCIDENCE_RANGE_DEG,
    RADIUS_RANGE_MM,
    SIZE_RANGE_MM,
    curved_settings,
    flat_settings,
)
from raycrafter.core.plot_geometry import TURN_DIRECTIONS, mirror_turn_text
from raycrafter.core.state import MirrorShape, PlacedMirror, ScanPattern
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, number_box, page_row
from raycrafter.gui.scan_settings import ScanSettings

SHAPE_BOX_WIDTH_PX = 130
SIZE_BOX_WIDTH_PX = 106  # holds "1000.0 mm", with room for Linux's wider serif
ANGLE_BOX_WIDTH_PX = 74  # holds "359.9°", with room for Linux's wider serif
DIRECTION_BOX_WIDTH_PX = 116
OTHER_DIRECTION = "other"  # the direction drop-down's data for an angle that has no name
RADIUS_BOX_WIDTH_PX = 112  # holds "-10000.0 mm", with room for Linux's wider serif
CONIC_BOX_WIDTH_PX = 74
SCAN_BUTTON_WIDTH_PX = 92  # holds "Scanning", so the text changes and nothing moves
# The curved faces in the shape drop-down: its data and text, after the flat shapes. A sphere
# and a paraboloid set the conic constant; an "other conic" leaves it to the box beside it.
SPHERE, PARABOLA, OTHER_CONIC = "sphere", "parabola", "conic"
FACE_LABELS = {
    SPHERE: "Sphere",
    PARABOLA: "Parabola",
    OTHER_CONIC: "Other conic",
}
FACE_CONICS = {SPHERE: 0.0, PARABOLA: -1.0}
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
    """The settings of one mirror, flat or curved.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: keyword arguments for ``OpticalModel.set_mirror`` (a scan
        is ``{"scan": MirrorScan or None}``).
    pattern_changed(str)
        The user chose another scan pattern for two or more scanners (a ``ScanPattern`` value).
    """

    settings_changed = pyqtSignal(dict)
    pattern_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        for shape, text in SHAPE_LABELS.items():
            self.shape_box.addItem(text, shape)
        for face, text in FACE_LABELS.items():
            self.shape_box.addItem(text, face)
        self.shape_box.setToolTip("Flat outline, or curved face")
        self.shape_box.activated.connect(self._shape_chosen)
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

        # A fold mirror's angles and a curved mirror's radius and conic take turns in one slot.
        self.face_settings = QStackedWidget()
        fold_page, curved_page = QWidget(), QWidget()
        fold_row, curved_row = page_row(fold_page), page_row(curved_page)
        self.face_settings.addWidget(fold_page)
        self.face_settings.addWidget(curved_page)
        layout.addWidget(self.face_settings)

        self.radius_box = self._spin_box(
            "radius_mm", (-RADIUS_RANGE_MM[1], RADIUS_RANGE_MM[1]), " mm", RADIUS_BOX_WIDTH_PX
        )
        self.radius_box.setToolTip("Radius of curvature: + concave, - convex; f = R / 2")
        self.conic_box = self._spin_box("conic", CONIC_RANGE, "", CONIC_BOX_WIDTH_PX)
        self.conic_box.setDecimals(3)
        self.conic_box.setToolTip("Conic constant: 0 sphere, -1 parabola")
        curved_row.addWidget(group("R =", self.radius_box))
        curved_row.addWidget(group("K =", self.conic_box))
        curved_row.addStretch(1)

        self.incidence_box = self._spin_box(
            "incidence_deg", INCIDENCE_RANGE_DEG, "°", ANGLE_BOX_WIDTH_PX
        )
        self.incidence_box.setToolTip(
            "Angle of incidence: between the light's direction and the mirror's normal. "
            "The light path turns by 180° minus twice this."
        )
        fold_row.addWidget(group("angle =", self.incidence_box))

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
        fold_row.addWidget(group("turns", self.direction_box, self.direction_angle_box))

        # A scanning mirror (#375): its settings are in a popup, as the bar has no room.
        self.scan_button = QPushButton("Scan")
        self.scan_button.setFixedSize(SCAN_BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        self.scan_button.setToolTip("Scanning mirror settings")
        self.scan_settings = ScanSettings(self)
        self.scan_settings.scan_changed.connect(
            lambda scan: self.settings_changed.emit({"scan": scan})
        )
        self.scan_settings.pattern_changed.connect(self.pattern_changed)
        self.scan_button.clicked.connect(self._open_scan_settings)
        fold_row.addWidget(self.scan_button)
        fold_row.addStretch(1)

    def _spin_box(
        self, key: str, limits: tuple[float, float], suffix: str, width_px: int
    ) -> QDoubleSpinBox:
        """A box for the setting ``key``, which reports its changes."""
        box = number_box(width_px, limits, 1, suffix)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
        return box

    def _shape_chosen(self, row: int) -> None:
        """A flat shape (a curved mirror becomes flat); or a curved face: a sphere or parabola
        (its conic constant), or another conic, whose constant the box beside it sets. A flat
        mirror made curved gets the default radius."""
        choice = self.shape_box.itemData(row)
        is_curved = self.face_settings.currentIndex() == 1
        if isinstance(choice, MirrorShape):
            flat = flat_settings() if is_curved else {}
            self.settings_changed.emit({**flat, "shape": choice})
            return
        radius_mm = self.radius_box.value() if is_curved else DEFAULT_CURVED_RADIUS_MM
        conic = FACE_CONICS.get(choice, self.conic_box.value())
        self.settings_changed.emit(curved_settings(radius_mm, conic))
        if choice == OTHER_CONIC:
            self.conic_box.setFocus()

    def _direction_chosen(self, row: int) -> None:
        """A named direction sets its angle; "Other angle" leaves it to the box beside it."""
        angle_deg = self.direction_box.itemData(row)
        if angle_deg != OTHER_DIRECTION:
            self.settings_changed.emit({"turn_deg": angle_deg})
        else:
            self.direction_angle_box.setFocus()

    def _open_scan_settings(self) -> None:
        """Open the scan's popup under the "Scan" button."""
        corner = self.scan_button.mapToGlobal(QPoint(0, self.scan_button.height()))
        self.scan_settings.move(corner)
        self.scan_settings.show()

    def show_mirror(
        self,
        mirror: PlacedMirror,
        scan_pattern: ScanPattern = ScanPattern.LINES_AND_OUTLINE,
        scanner_count: int = 0,
    ) -> None:
        """Show a mirror's settings, without emitting ``settings_changed``; ``scan_pattern``
        and ``scanner_count`` are the design's, for the scan's popup."""
        self.scan_button.setText("Scanning" if mirror.scan is not None else "Scan")
        self.scan_settings.show_scan(mirror.scan, scan_pattern, scanner_count)
        choice = face_of(mirror) if mirror.is_curved else mirror.shape
        self.shape_box.setCurrentIndex(self.shape_box.findData(choice))
        for key, per_shape in SIZE_CONTROLS:
            shown = mirror.shape in per_shape
            self.size_groups[key].setVisible(shown)
            if shown:
                text, tooltip = per_shape[mirror.shape]
                self.size_labels[key].setText(text)
                self.size_boxes[key].setToolTip(tooltip)
                self._set_value(self.size_boxes[key], getattr(mirror, key))
        self.face_settings.setCurrentIndex(1 if mirror.is_curved else 0)
        if mirror.radius_mm is not None:
            self._set_value(self.radius_box, mirror.radius_mm)
            self._set_value(self.conic_box, mirror.conic)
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


def face_of(mirror: PlacedMirror) -> str:
    """The shape drop-down's choice for a curved mirror: sphere (conic 0), parabola (-1), or
    other conic."""
    return next((face for face, conic in FACE_CONICS.items() if mirror.conic == conic), OTHER_CONIC)
