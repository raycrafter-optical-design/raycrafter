"""The context bar's controls for a mirror, selected or being placed.

A drop-down of the flat shapes and the curved faces (a sphere, paraboloid or other conic,
#373: round, for now; an off-axis parabola, #376), the boxes of the shape's sizes, and then
either a flat fold mirror's angle of incidence and the direction it turns the light, or a
curved mirror's radius and conic constant, or an off-axis parabola's reflected focal length
(RFL), off-axis angle, direction and way round. The three sets share one slot (a stack as wide
as the widest), so changing the face moves nothing else. A flat mirror's "Scan" button opens
its scan (``scan_settings``, #375). The limits are those of ``raycrafter.core.fold_mirrors``.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QWidget,
)

from raycrafter.core.fold_mirrors import (
    CONIC_RANGE,
    DEFAULT_CURVED_RADIUS_MM,
    INCIDENCE_RANGE_DEG,
    RADIUS_RANGE_MM,
    SIZE_RANGE_MM,
    curved_settings,
    flat_settings,
    off_axis_settings,
)
from raycrafter.core.off_axis_parabola import OFF_AXIS_RANGE_DEG, parent_focal_length_mm
from raycrafter.core.plot_geometry import TURN_DIRECTIONS, mirror_size_text, mirror_turn_text
from raycrafter.core.state import MirrorShape, PlacedMirror, ScanPattern
from raycrafter.gui.bar_controls import (
    BOX_HEIGHT_PX,
    RIGHT_ALIGNED,
    drop_down,
    group,
    number_box,
    page_row,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.scan_settings import FastAxisChoice, QuickScanBoxes, ScanSettings

SHAPE_BOX_WIDTH_PX = 130
SIZE_BOX_WIDTH_PX = 106  # holds "1000.0 mm", with room for Linux's wider serif
ANGLE_BOX_WIDTH_PX = 74  # holds "359.9°", with room for Linux's wider serif
DIRECTION_BOX_WIDTH_PX = 116
OTHER_DIRECTION = "other"  # the direction drop-down's data for an angle that has no name
RADIUS_BOX_WIDTH_PX = 112  # holds "-10000.0 mm", with room for Linux's wider serif
CONIC_BOX_WIDTH_PX = 74
SCAN_BUTTON_WIDTH_PX = 62  # holds "Scan" (the boxes beside it show that the mirror scans)
DEFAULT_OFF_AXIS_DEG = 90.0  # a new off-axis parabola's, the usual one
# The curved faces in the shape drop-down: its data and text, after the flat shapes. A sphere
# and a paraboloid set the conic constant; an "other conic" leaves it to the box beside it.
# An off-axis parabola focuses a collimated beam, or (collimating) collimates light from its
# focus; the choice is a face of its own, as the bar has no room for another control.
SPHERE, PARABOLA, OTHER_CONIC = "sphere", "parabola", "conic"
OFF_AXIS, OFF_AXIS_COLLIMATING = "off_axis", "off_axis_collimating"
FACE_LABELS = {
    SPHERE: "Sphere",
    PARABOLA: "Parabola",
    OTHER_CONIC: "Other conic",
    OFF_AXIS: "Off-axis parabola",
    OFF_AXIS_COLLIMATING: "Collimating OAP",
}
FOLD_PAGE, CURVED_PAGE, OFF_AXIS_PAGE = 0, 1, 2  # the pages of the face's settings
FACE_CONICS = {SPHERE: 0.0, PARABOLA: -1.0}
# Shapes the drop-down does not offer: only parts make them (#451). Shown, not chosen.
READ_ONLY_SHAPES = (MirrorShape.POLYGON, MirrorShape.ELLIPSE_FREE)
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
    fast_changed(object)
        The user chose the design's fast axis: an element index, or None for automatic.
    """

    settings_changed = pyqtSignal(dict)
    pattern_changed = pyqtSignal(str)
    fast_changed = pyqtSignal(object)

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
        # A polygon or free-ellipse mirror (a scanner's plate, #451) is not one to choose: its
        # shape is shown, read-only, in place of the drop-down, which keeps its room.
        self.outline_label = QLabel()
        self.outline_label.setFixedSize(SHAPE_BOX_WIDTH_PX, BOX_HEIGHT_PX)
        self.outline_label.setAlignment(RIGHT_ALIGNED)
        self.outline_label.setToolTip("Outline of the face (fixed)")
        self.shape_slot = QStackedWidget()
        self.shape_slot.setFixedSize(SHAPE_BOX_WIDTH_PX, BOX_HEIGHT_PX)
        self.shape_slot.addWidget(self.shape_box)
        self.shape_slot.addWidget(self.outline_label)
        layout.addWidget(group("Mirror", self.shape_slot))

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

        # A fold mirror's angles, a curved mirror's radius and conic and an off-axis
        # parabola's settings take turns in one slot.
        self.face_settings = QStackedWidget()
        fold_page, curved_page, off_axis_page = QWidget(), QWidget(), QWidget()
        fold_row, curved_row = page_row(fold_page), page_row(curved_page)
        off_axis_row = page_row(off_axis_page)
        self.face_settings.addWidget(fold_page)
        self.face_settings.addWidget(curved_page)
        self.face_settings.addWidget(off_axis_page)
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

        self._build_off_axis_page(off_axis_row)

        self.incidence_box = self._spin_box(
            "incidence_deg", (0.0, INCIDENCE_RANGE_DEG[1]), "°", ANGLE_BOX_WIDTH_PX
        )  # from 0, a flat mirror at normal incidence; the core refuses 0 to 5 (#421)
        self.incidence_box.setToolTip("Angle of incidence")
        fold_row.addWidget(group("angle =", self.incidence_box))

        self.direction_box, self.direction_angle_box = self._direction_boxes()
        fold_row.addWidget(group("turns", self.direction_box, self.direction_angle_box))

        # A scanning mirror (#375): the range and number of angles here (#487, shown while the
        # mirror scans, its room kept), the rest in a popup.
        self.quick_scan = QuickScanBoxes()
        self.quick_scan.scan_changed.connect(
            lambda scan: self.settings_changed.emit({"scan": scan})
        )
        self.quick_scan.setVisible(False)
        fold_row.addWidget(self.quick_scan)
        self.scan_button = QPushButton("Scan")
        self.scan_button.setFixedSize(SCAN_BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        self.scan_button.setToolTip("Scanning mirror settings")
        self.scan_settings = ScanSettings(self)
        self.scan_settings.scan_changed.connect(
            lambda scan: self.settings_changed.emit({"scan": scan})
        )
        self.scan_settings.pattern_changed.connect(self.pattern_changed)
        self.scan_settings.fast_changed.connect(self.fast_changed)
        self.scan_button.clicked.connect(self._open_scan_settings)
        fold_row.addWidget(self.scan_button)
        fold_row.addStretch(1)

    def _direction_boxes(self) -> tuple[CurrentFirstComboBox, QDoubleSpinBox]:
        """The drop-down of the directions the light may turn to, and the box of its angle."""
        direction_box = drop_down(DIRECTION_BOX_WIDTH_PX)
        for angle_deg, _name in TURN_DIRECTIONS:
            text = mirror_turn_text(angle_deg, short=True).capitalize()
            direction_box.addItem(text, angle_deg)
        direction_box.addItem("Other angle", OTHER_DIRECTION)
        direction_box.setToolTip("Direction the light turns")
        angle_box = self._spin_box("turn_deg", (0.0, 359.9), "°", ANGLE_BOX_WIDTH_PX)
        angle_box.setWrapping(True)
        angle_box.setToolTip("Turn direction (0° away, 90° up)")
        direction_box.activated.connect(
            lambda row, boxes=(direction_box, angle_box): self._direction_chosen(row, *boxes)
        )
        return direction_box, angle_box

    def _build_off_axis_page(self, row: QHBoxLayout) -> None:
        """An off-axis parabola's settings: RFL, off-axis angle, direction, way round."""
        self.reflected_box = number_box(RADIUS_BOX_WIDTH_PX, (0.5, RADIUS_RANGE_MM[1]), 1, " mm")
        self.reflected_box.setToolTip("Reflected focal length (RFL)")
        self.reflected_box.valueChanged.connect(lambda _value: self._emit_off_axis())
        self.off_axis_box = number_box(ANGLE_BOX_WIDTH_PX, OFF_AXIS_RANGE_DEG, 1, "°")
        self.off_axis_box.setToolTip("Off-axis angle")
        self.off_axis_box.valueChanged.connect(lambda _value: self._emit_off_axis())
        row.addWidget(group("RFL =", self.reflected_box))
        row.addWidget(group("θ =", self.off_axis_box))
        self.off_axis_direction_box, self.off_axis_angle_box = self._direction_boxes()
        row.addWidget(group("turns", self.off_axis_direction_box, self.off_axis_angle_box))
        row.addStretch(1)

    def _emit_off_axis(self) -> None:
        """The RFL or the off-axis angle: the parent's radius that keeps the RFL shown."""
        angle_deg = self.off_axis_box.value()
        parent_mm = parent_focal_length_mm(self.reflected_box.value(), angle_deg)
        self.settings_changed.emit({"off_axis_deg": angle_deg, "radius_mm": 2.0 * parent_mm})

    def _spin_box(
        self, key: str, limits: tuple[float, float], suffix: str, width_px: int
    ) -> QDoubleSpinBox:
        """A box for the setting ``key``, which reports its changes."""
        box = number_box(width_px, limits, 1, suffix)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
        return box

    def _shape_chosen(self, row: int) -> None:
        """A flat shape (a curved mirror becomes flat); or a curved face: a sphere or parabola
        (its conic constant), or another conic, whose constant the box beside it sets, or an
        off-axis parabola, focusing or collimating (90 degrees, with the focal length shown, or
        the default; one already off axis keeps both). A flat mirror made curved gets the
        default radius."""
        choice = self.shape_box.itemData(row)
        page = self.face_settings.currentIndex()
        if isinstance(choice, MirrorShape):
            flat = flat_settings() if page != FOLD_PAGE else {}
            self.settings_changed.emit({**flat, "shape": choice})
            return
        if choice in (OFF_AXIS, OFF_AXIS_COLLIMATING):
            reflected_mm = 0.5 * DEFAULT_CURVED_RADIUS_MM
            angle_deg = DEFAULT_OFF_AXIS_DEG
            if page == CURVED_PAGE:  # keeps the focal length
                reflected_mm = 0.5 * self.radius_box.value()
            elif page == OFF_AXIS_PAGE:  # keeps both: focusing or collimating changes
                reflected_mm = self.reflected_box.value()
                angle_deg = self.off_axis_box.value()
            if reflected_mm <= 0.0:  # a convex mirror: an off-axis parabola is concave
                reflected_mm = 0.5 * DEFAULT_CURVED_RADIUS_MM
            collimates = choice == OFF_AXIS_COLLIMATING
            self.settings_changed.emit(off_axis_settings(reflected_mm, angle_deg, collimates))
            return
        # An off-axis parabola keeps its parent's radius as it goes back on the axis.
        is_curved = page != FOLD_PAGE
        radius_mm = self.radius_box.value() if is_curved else DEFAULT_CURVED_RADIUS_MM
        conic = FACE_CONICS.get(choice, self.conic_box.value())
        self.settings_changed.emit(curved_settings(radius_mm, conic))
        if choice == OTHER_CONIC:
            self.conic_box.setFocus()

    def _direction_chosen(
        self, row: int, direction_box: CurrentFirstComboBox, angle_box: QDoubleSpinBox
    ) -> None:
        """A named direction sets its angle; "Other angle" leaves it to the box beside it."""
        angle_deg = direction_box.itemData(row)
        if angle_deg != OTHER_DIRECTION:
            self.settings_changed.emit({"turn_deg": angle_deg})
        else:
            angle_box.setFocus()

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
        fast: FastAxisChoice | None = None,
    ) -> None:
        """Show a mirror's settings, without emitting ``settings_changed``; ``scan_pattern``,
        ``scanner_count`` and ``fast`` are the design's, for the scan's popup."""
        self.scan_settings.show_scan(mirror.scan, scan_pattern, scanner_count, fast)
        self.quick_scan.show_scan(mirror.scan)
        self.quick_scan.setVisible(mirror.scan is not None)
        choice = face_of(mirror) if mirror.is_curved else mirror.shape
        is_fixed = mirror.shape in READ_ONLY_SHAPES
        self.shape_slot.setCurrentWidget(self.outline_label if is_fixed else self.shape_box)
        if is_fixed:
            self.outline_label.setText(mirror_size_text(mirror))
        self.shape_box.setCurrentIndex(self.shape_box.findData(choice))
        for key, per_shape in SIZE_CONTROLS:
            shown = mirror.shape in per_shape
            self.size_groups[key].setVisible(shown)
            if shown:
                text, tooltip = per_shape[mirror.shape]
                self.size_labels[key].setText(text)
                self.size_boxes[key].setToolTip(tooltip)
                self._set_value(self.size_boxes[key], getattr(mirror, key))
        if mirror.is_off_axis:
            self.face_settings.setCurrentIndex(OFF_AXIS_PAGE)
            self._set_value(self.reflected_box, mirror.focal_length_mm)
            self._set_value(self.off_axis_box, mirror.off_axis_deg)
        else:
            self.face_settings.setCurrentIndex(CURVED_PAGE if mirror.is_curved else FOLD_PAGE)
        if mirror.radius_mm is not None:
            self._set_value(self.radius_box, mirror.radius_mm)
            self._set_value(self.conic_box, mirror.conic)
        if not mirror.is_off_axis:
            self._set_value(self.incidence_box, mirror.incidence_deg)
        for direction_box, angle_box in (
            (self.direction_box, self.direction_angle_box),
            (self.off_axis_direction_box, self.off_axis_angle_box),
        ):
            self._set_value(angle_box, mirror.turn_deg)
            row = direction_box.findData(OTHER_DIRECTION)
            for angle_deg, _name in TURN_DIRECTIONS:
                if abs((mirror.turn_deg - angle_deg + 180.0) % 360.0 - 180.0) < 1e-9:
                    row = direction_box.findData(angle_deg)
            direction_box.setCurrentIndex(row)

    @staticmethod
    def _set_value(box: QDoubleSpinBox, value: float) -> None:
        """Show a value in a box without emitting ``valueChanged``; a box being typed in is
        left alone when it already shows the value."""
        if box.value() != round(value, box.decimals()):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)


def face_of(mirror: PlacedMirror) -> str:
    """The shape drop-down's choice for a curved mirror: sphere (conic 0), parabola (-1),
    other conic, or off-axis parabola (focusing or collimating)."""
    if mirror.is_off_axis:
        return OFF_AXIS_COLLIMATING if mirror.collimates else OFF_AXIS
    return next((face for face, conic in FACE_CONICS.items() if mirror.conic == conic), OTHER_CONIC)
