"""The context bar's controls for a mirror, selected or being placed.

A drop-down of the flat shapes and the curved faces (a sphere, paraboloid or other conic,
#373: round, for now; an off-axis parabola, #376), the boxes of the shape's sizes, and then
either a flat fold mirror's angle of incidence and the direction it turns the light, or a
curved mirror's radius and conic constant, or an off-axis parabola's reflected focal length
(RFL), off-axis angle, direction and way round. A catalogue mirror shows its part number in
place of the drop-down, and its size and curvature greyed out (#481, #534). The three sets
share one slot (a stack as wide as the widest), so changing the face moves nothing else. A flat
mirror that sends the light back through its lenses (#588) has its small tilt in the box of the
angle of incidence, which is then 0. A flat mirror has a "Scan ±" box (#375) that makes it
scan, with the range and the number of angles beside it (``scan_settings``), and while it scans how the
beam fills the first scanner (``scanner_fill``, #633).
The limits are those of ``raycrafter.core.fold_mirrors``.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QWidget,
)

from raycrafter.core.element_drawing import TURN_DIRECTIONS, mirror_size_text, mirror_turn_text
from raycrafter.core.fold_mirrors import (
    CONIC_RANGE,
    DEFAULT_CURVED_RADIUS_MM,
    INCIDENCE_RANGE_DEG,
    RADIUS_RANGE_MM,
    SIZE_RANGE_MM,
    TILT_RANGE_DEG,
    curved_settings,
    flat_settings,
)
from raycrafter.core.scanners import BeamFill
from raycrafter.core.state import MirrorShape, PlacedMirror
from raycrafter.gui.bar_controls import (
    BOX_HEIGHT_PX,
    RIGHT_ALIGNED,
    drop_down,
    group,
    number_box,
    page_row,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.scan_settings import QuickScanBoxes
from raycrafter.gui.scanner_fill import ScannerFillControls

SHAPE_BOX_WIDTH_PX = 130
SIZE_BOX_WIDTH_PX = 106  # holds "1000.0 mm", with room for Linux's wider serif
ANGLE_BOX_WIDTH_PX = 70  # holds "359.9°", with room for Linux's wider serif
DIRECTION_BOX_WIDTH_PX = 76  # holds "Other"
OTHER_DIRECTION = "other"  # the direction drop-down's data for an angle that has no name
RADIUS_BOX_WIDTH_PX = 112  # holds "-10000.0 mm", with room for Linux's wider serif
CONIC_BOX_WIDTH_PX = 74
# The curved faces in the shape drop-down: its data and text, after the flat shapes. A sphere
# and a paraboloid set the conic constant; an "other conic" leaves it to the box beside it.
# There is no off-axis parabola here: those are catalogue parts (#481), shown read-only.
SPHERE, PARABOLA, OTHER_CONIC = "sphere", "parabola", "conic"
FACE_LABELS = {
    SPHERE: "Sphere",
    PARABOLA: "Parabola",
    OTHER_CONIC: "Other conic",
}
INCIDENCE_TIP = "Angle of incidence"
TILT_TIP = "Tilt from square to the beam"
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
            MirrorShape.ROUND: ("Ø =", "Diameter of the face"),
            MirrorShape.ELLIPSE: (
                "minor Ø =",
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
    fill_changed(float)
        The user typed another beam fill, as ``ScannerSettings.fill_changed``.
    """

    settings_changed = pyqtSignal(dict)
    fill_changed = pyqtSignal(float)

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
        self.outline_label.setToolTip("Outline of the face (fixed)")  # or a catalogue part's name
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
        self.beam_fill = ScannerFillControls(is_compact=True)
        self.beam_fill.fill_changed.connect(self.fill_changed)
        layout.addWidget(self.beam_fill)  # last: it moves nothing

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

        # A fold's angle of incidence, or the tilt of a mirror that sends the light back
        # (``_show_angle`` sets which); its limits are set there
        self._angle_is_tilt = False
        self.incidence_box = number_box(ANGLE_BOX_WIDTH_PX, (0.0, INCIDENCE_RANGE_DEG[1]), 1, "°")
        self.incidence_box.valueChanged.connect(
            lambda value: self.settings_changed.emit(
                {"tilt_deg" if self._angle_is_tilt else "incidence_deg": value}
            )
        )
        self.incidence_box.setToolTip(INCIDENCE_TIP)
        fold_row.addWidget(group("angle =", self.incidence_box))

        self.direction_box, self.direction_angle_box = self._direction_boxes()
        fold_row.addWidget(group("to", self.direction_box, self.direction_angle_box))

        # A scanning mirror (#375): the "Scan ±" check box and the range and number of angles.
        # The page has no room for more (it must fit a 1150 px window): a plain mirror's pivot
        # depth and the scan pattern are not here (``scanner_settings`` has the pattern).
        self.quick_scan = QuickScanBoxes(with_scans_box=True)
        self.quick_scan.scan_changed.connect(
            lambda scan: self.settings_changed.emit({"scan": scan})
        )
        self.quick_scan.show_scan(None)
        fold_row.addWidget(self.quick_scan)
        fold_row.addStretch(1)

    def _direction_boxes(self) -> tuple[CurrentFirstComboBox, QDoubleSpinBox]:
        """The drop-down of the directions the light may turn to, and the box of its angle."""
        direction_box = drop_down(DIRECTION_BOX_WIDTH_PX)
        for angle_deg, _name in TURN_DIRECTIONS:
            text = mirror_turn_text(angle_deg)
            direction_box.addItem(text, angle_deg)
        direction_box.addItem("Other", OTHER_DIRECTION)
        direction_box.setToolTip("Direction the light goes after the mirror")
        angle_box = self._spin_box("turn_deg", (0.0, 359.9), "°", ANGLE_BOX_WIDTH_PX)
        angle_box.setWrapping(True)
        angle_box.setToolTip("Turn direction (0° away, 90° up)")
        direction_box.activated.connect(
            lambda row, boxes=(direction_box, angle_box): self._direction_chosen(row, *boxes)
        )
        return direction_box, angle_box

    def _build_off_axis_page(self, row: QHBoxLayout) -> None:
        """A catalogue off-axis parabola's settings: its RFL and angle (read-only: the part's),
        and what can change, the direction and which way round it is."""
        self.reflected_label = QLabel()
        self.reflected_label.setToolTip("Reflected focal length (RFL), the part's")
        self.off_axis_label = QLabel()
        self.off_axis_label.setToolTip("Off-axis angle, the part's")
        row.addWidget(group("RFL =", self.reflected_label))
        row.addWidget(group("θ =", self.off_axis_label))
        self.off_axis_direction_box, self.off_axis_angle_box = self._direction_boxes()
        row.addWidget(group("to", self.off_axis_direction_box, self.off_axis_angle_box))
        # Which leg holds the parabola's true focus (``PlacedMirror.collimates``). The bench marks
        # a focal point one RFL either side, so a button that swaps the two, with the focal rays
        # drawn on the bench, says it better than a check box (#495).
        self.flip_button = QPushButton("Flip orientation")
        self.flip_button.setToolTip("Swap the sides of the true focus")
        self.flip_button.clicked.connect(self._flip_orientation)
        self._collimates = False
        row.addWidget(self.flip_button)
        row.addStretch(1)

    def _flip_orientation(self) -> None:
        """Put the off-axis parabola's true focus on its other leg."""
        self._collimates = not self._collimates
        self.settings_changed.emit({"collimates": self._collimates})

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
        page = self.face_settings.currentIndex()
        if isinstance(choice, MirrorShape):
            flat = flat_settings() if page != FOLD_PAGE else {}
            self.settings_changed.emit({**flat, "shape": choice})
            return
        is_curved = page != FOLD_PAGE
        radius_mm = self.radius_box.value() if is_curved else DEFAULT_CURVED_RADIUS_MM
        conic = FACE_CONICS.get(choice, self.conic_box.value())
        self.settings_changed.emit(curved_settings(radius_mm, conic))
        if choice == OTHER_CONIC:
            self.conic_box.setFocus()

    def _direction_chosen(
        self, row: int, direction_box: CurrentFirstComboBox, angle_box: QDoubleSpinBox
    ) -> None:
        """A named direction sets its angle; "Other" leaves it to the box beside it."""
        angle_deg = direction_box.itemData(row)
        if angle_deg != OTHER_DIRECTION:
            self.settings_changed.emit({"turn_deg": angle_deg})
        else:
            angle_box.setFocus()

    def show_mirror(
        self,
        mirror: PlacedMirror,
        held: str = "",
        sends_back: bool = False,
        beam_fill: BeamFill | None = None,
    ) -> None:
        """Show a mirror's settings, without emitting ``settings_changed``.

        ``held`` says why the mirror must stay flat and still, for one the light of a return pass
        meets (#588); one that ``sends_back`` the light has its tilt in the angle box.
        ``beam_fill``: how the beam fills the first scanner, for a mirror that scans.
        """
        self.beam_fill.show_picture_alone(mirror.shape == MirrorShape.RECTANGLE)
        self.beam_fill.show_fill(beam_fill)
        self._hold(held)
        self.quick_scan.show_scan(mirror.scan)
        choice = face_of(mirror) if mirror.is_curved else mirror.shape
        # A catalogue part's shape and size are fixed, and so are any off-axis parabola's.
        has_fixed_size = mirror.is_off_axis or mirror.oap_part is not None
        is_fixed = mirror.shape in READ_ONLY_SHAPES or has_fixed_size
        self.shape_slot.setCurrentWidget(self.outline_label if is_fixed else self.shape_box)
        if mirror.oap_part is not None:
            self.outline_label.setText(mirror.oap_part.part_number)
            self.outline_label.setToolTip(mirror.usual_name)
        elif mirror.is_off_axis:
            self.outline_label.setText("Off-axis parabola")
            self.outline_label.setToolTip("Off-axis parabola")
        elif is_fixed:
            self.outline_label.setText(mirror_size_text(mirror))
            self.outline_label.setToolTip("Outline of the face (fixed)")
        else:
            self.shape_box.setCurrentIndex(self.shape_box.findData(choice))
        for key, per_shape in SIZE_CONTROLS:
            shown = mirror.shape in per_shape
            self.size_groups[key].setVisible(shown)
            if shown:
                text, tooltip = per_shape[mirror.shape]
                self.size_labels[key].setText(text)
                self.size_boxes[key].setToolTip(tooltip)
                self._set_value(self.size_boxes[key], getattr(mirror, key))
                # Disabled, not hidden, so that nothing moves.
                self.size_boxes[key].setEnabled(not has_fixed_size)
        if mirror.is_off_axis:
            self.face_settings.setCurrentIndex(OFF_AXIS_PAGE)
            self.reflected_label.setText(f"{mirror.focal_length_mm:.4g} mm")
            self.off_axis_label.setText(f"{mirror.off_axis_deg:g}°")
            self._collimates = mirror.collimates
        else:
            self.face_settings.setCurrentIndex(CURVED_PAGE if mirror.is_curved else FOLD_PAGE)
        for box in (self.radius_box, self.conic_box):
            box.setEnabled(not has_fixed_size)
        if mirror.radius_mm is not None:
            self._set_value(self.radius_box, mirror.radius_mm)
            self._set_value(self.conic_box, mirror.conic)
        if not mirror.is_off_axis:
            self._show_angle(mirror, sends_back or mirror.is_tilted)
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

    def _hold(self, reason: str) -> None:
        """Grey out what a return pass does not allow, with the reason; nothing with no reason."""
        items = self.shape_box.model()
        for face in FACE_LABELS:
            items.item(self.shape_box.findData(face)).setEnabled(not reason)
        self.quick_scan.setEnabled(not reason)
        self.quick_scan.setToolTip(reason)

    def _show_angle(self, mirror: PlacedMirror, is_tilt: bool) -> None:
        """Show a mirror's angle of incidence, or its tilt, with the limits and steps of either."""
        box = self.incidence_box
        if is_tilt != self._angle_is_tilt:
            self._angle_is_tilt = is_tilt
            box.blockSignals(True)  # new limits may change the value of the mirror shown before
            box.setRange(*(TILT_RANGE_DEG if is_tilt else (0.0, INCIDENCE_RANGE_DEG[1])))
            box.setDecimals(2 if is_tilt else 1)
            box.setSingleStep(0.1 if is_tilt else 1.0)
            box.setToolTip(TILT_TIP if is_tilt else INCIDENCE_TIP)
            box.blockSignals(False)
        self._set_value(box, mirror.tilt_deg if is_tilt else mirror.incidence_deg)

    @staticmethod
    def _set_value(box: QDoubleSpinBox, value: float) -> None:
        """Show a value in a box without emitting ``valueChanged``; a box being typed in is
        left alone when it already shows the value."""
        if box.value() != round(value, box.decimals()):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)


def face_of(mirror: PlacedMirror) -> str:
    """The shape drop-down's choice for a curved mirror: sphere (conic 0), parabola (-1) or
    other conic (an off-axis parabola is shown read-only, not chosen)."""
    return next((face for face, conic in FACE_CONICS.items() if mirror.conic == conic), OTHER_CONIC)
