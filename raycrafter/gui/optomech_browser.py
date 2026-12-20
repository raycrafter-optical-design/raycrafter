"""The optomechanics drawer: choose a cage cube, what it holds and how it is turned (#450).

It slides over Analysis as the lens catalogue does (``lens_browser.CatalogueDrawer``), leaving
the bench free for placing. On the left, the cubes by cage size; on the right, the chosen cube
in a three-quarter view cut by the side view's plane (``CubePicture``) beside that cut as the
side view will draw it (``CutPicture``), and under them what it holds and the two quarter
turns. Only orientations the light can pass are reached (``cage_cubes.turned``).

Each change emits ``cube_chosen`` with the cube's inputs (``cage_cubes.KIND``); the tool
makes its ghost follow the pointer. The geometry is ``raycrafter.core.cage_cube_drawing``'s;
this module only paints it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QResizeEvent,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import cage_cube_drawing as drawing
from raycrafter.core import cage_cubes
from raycrafter.core.cage_cubes import (
    DEFAULT_DICHROIC_THICKNESS_MM,
    DICHROIC_PASSES,
    INSERT_LABELS,
    INSERTS,
    MAX_DICHROIC_THICKNESS_MM,
    MIN_DICHROIC_THICKNESS_MM,
    MIRROR,
    NOTHING,
    ROLLS,
)
from raycrafter.gui.bar_controls import drop_down, group, number_box
from raycrafter.gui.lens_shapes import engraving_brush
from raycrafter.gui.style import MEDALLION_BUTTON_SIZE_PX, section_label, serif_family
from raycrafter.gui.tool_icons import turn_about_beam_icon, turn_about_vertical_icon
from raycrafter.optomech import DESCRIPTIONS, load_part, part_numbers

PART_ROLE = Qt.ItemDataRole.UserRole  # where a part row keeps its part number
DRAWER_SHARE = 0.66  # of the analysis width: the list and two pictures side by side
PICTURE_MIN_PX = 150  # each picture is square, at least this big
HOLDS_COMBO_WIDTH_PX = 168  # room for "Dichroic, transmitted", with Linux's wider serif
THICKNESS_BOX_WIDTH_PX = 78  # room for "1.00 mm"
DEFAULT_PART = "DFM1/M"
LIST_WIDTH_PX = 128  # the part numbers; what each is shows above the pictures

INK = QColor(palette.TOOL_INK)
BRASS = QColor(palette.TOOL_BRASS)
RAY = QColor(palette.TOOL_RAY)
PAPER = QColor(palette.PAPER)
# The cube's outside, as anodised metal seen in warm light: dark where it faces away from the
# light, a warm grey where it faces it.
BODY_DARK = QColor("#4a3f33")
BODY_LIT = QColor("#a89a84")
CLIP_LIT = QColor(palette.TOOL_BLADE_LIGHT)
MIRROR_FACE = QColor(palette.FOLD_MIRROR)
DICHROIC_FACE = QColor(palette.TOOL_GLASS)


def _mix(dark: QColor, light: QColor, amount: float) -> QColor:
    """The colour ``amount`` (0 to 1) of the way from ``dark`` to ``light``."""
    return QColor(
        round(dark.red() + (light.red() - dark.red()) * amount),
        round(dark.green() + (light.green() - dark.green()) * amount),
        round(dark.blue() + (light.blue() - dark.blue()) * amount),
    )


def _polygon(points: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


def face_name(face: str) -> str:
    """A cube face as the drawer names it, e.g. "\u2212x" for "-x"."""
    return face.replace("-", "\u2212")


def direction_text(direction: np.ndarray) -> str:
    """Where the light leaves a cube, in a word: "on", "up", "down", "towards you", "away"."""
    axis = int(np.argmax(np.abs(direction)))
    sign = direction[axis] > 0
    return {
        0: "away" if sign else "towards you",  # the side view is seen from -x
        1: "up" if sign else "down",
        2: "on",
    }[axis]


class _PaperPicture(QWidget):
    """A square drawing on paper, painted from a cached pixmap that is redrawn only when the
    cube or the size changes."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(PICTURE_MIN_PX, PICTURE_MIN_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.inputs: dict | None = None
        self.cached: QPixmap | None = None

    def show_cube(self, inputs: dict) -> None:
        """Draw this cube (its inputs, as ``cage_cubes.KIND`` takes them)."""
        self.inputs = dict(inputs)
        self.cached = None
        self.update()

    def resizeEvent(self, event: QResizeEvent | None) -> None:  # noqa: N802
        self.cached = None
        super().resizeEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:  # noqa: N802
        if self.cached is None:
            ratio = self.devicePixelRatioF()
            pixmap = QPixmap(QSize(round(self.width() * ratio), round(self.height() * ratio)))
            pixmap.setDevicePixelRatio(ratio)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(palette.BORDER), 1))
            painter.setBrush(PAPER)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
            if self.inputs is not None:
                self.draw(painter)
            painter.end()
            self.cached = pixmap
        QPainter(self).drawPixmap(0, 0, self.cached)

    def draw(self, painter: QPainter) -> None:
        """Paint the cube; ``painter`` is in widget pixels."""
        raise NotImplementedError

    def _caption(self, painter: QPainter, text: str) -> None:
        font = QFont(serif_family())
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        box = QRectF(6, self.height() - 22, self.width() - 12, 18)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    def _page_scale(self, half_size_mm: float) -> tuple[QPointF, float]:
        """Where the cube's centre goes and how many pixels a mm is, leaving room for the
        caption below."""
        room = min(self.width(), self.height() - 22) - 16
        return QPointF(self.width() / 2, (self.height() - 22) / 2 + 4), room / (2 * half_size_mm)


class CubePicture(_PaperPicture):
    """The cube in a three-quarter view, turned as on the bench and cut by the side view's
    plane; the light's path through it, and which way the side view looks at the cut."""

    def draw(self, painter: QPainter) -> None:
        inputs = self.inputs
        assert inputs is not None
        part_number, face = inputs["part"], inputs["entry_face"]
        roll, insert = ROLLS.index(inputs["roll"]), inputs["insert"]
        faces = drawing.picture_faces(part_number, face, roll, insert)
        low, high = drawing.picture_bounds_mm(part_number, face, roll)
        middle = 0.5 * (low + high)
        centre, scale = self._page_scale(0.5 * float(np.max(high - low)) * 1.06)

        def page(points: np.ndarray) -> np.ndarray:
            """Page millimetres (y up) to widget pixels (y down), the cube in the middle."""
            return np.column_stack(
                [
                    centre.x() + scale * (points[:, 0] - middle[0]),
                    centre.y() - scale * (points[:, 1] - middle[1]),
                ]
            )

        half_mm = 0.5 * drawing.half_size_mm(part_number) / math.sqrt(3.0) * 2.0

        # The side view's plane behind the cut, faint, so that the cut is seen to lie in it.
        reach = half_mm * 1.05
        plane = np.array(
            [[0.0, -reach, -reach], [0.0, reach, -reach], [0.0, reach, reach], [0.0, -reach, reach]]
        )
        plane_page = page(drawing.project_mm(plane))

        edge_pen = QPen(_mix(INK, BODY_LIT, 0.25), 0.7)
        for picture_face in faces:
            if picture_face.is_edge:
                start, end = page(picture_face.corners)
                painter.setPen(edge_pen)
                painter.drawLine(QPointF(*start), QPointF(*end))
                continue
            polygon = _polygon(page(picture_face.corners))
            if picture_face.is_cut:
                painter.setPen(QPen(INK, 0.9))
                painter.setBrush(BRASS)
                painter.drawPolygon(polygon, Qt.FillRule.OddEvenFill)
                continue
            lit = CLIP_LIT if picture_face.is_clip else BODY_LIT
            colour = _mix(BODY_DARK, lit, picture_face.brightness)
            # Each facet's own colour as its edge, so that no seam shows between facets.
            painter.setPen(QPen(colour, 0.6))
            painter.setBrush(colour)
            painter.drawPolygon(polygon)
        self._engrave_cut(painter, faces, page)
        self._draw_optic(painter, part_number, face, roll, insert, page)

        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 0.9, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPolygon(_polygon(plane_page))
        self._draw_light(painter, part_number, face, roll, insert, page)
        self._caption(
            painter, f"light enters the {face_name(face)} face \u00b7 turned {90 * roll}\u00b0"
        )

    @staticmethod
    def _engrave_cut(painter: QPainter, faces, page) -> None:
        """Engrave the cut faces, as the sketches' cut metal is."""
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        for picture_face in faces:
            if picture_face.is_cut:
                path.addPolygon(_polygon(page(picture_face.corners)))
                path.closeSubpath()
        painter.fillPath(path, engraving_brush(4))

    @staticmethod
    def _draw_optic(
        painter: QPainter, part_number: str, face: str, roll: int, insert: str, page
    ) -> None:
        """The cube's optic at its centre, the half behind the cut plane."""
        if insert == NOTHING:
            return
        corners = drawing.optic_corners_mm(part_number, face, roll)
        corners = drawing.behind_cut(corners)
        if corners is None:
            return
        colour = QColor(MIRROR_FACE if insert == MIRROR else DICHROIC_FACE)
        colour.setAlpha(200)
        painter.setPen(QPen(INK, 1.0))
        painter.setBrush(colour)
        painter.drawPolygon(_polygon(page(drawing.project_mm(corners))))

    @staticmethod
    def _draw_light(
        painter: QPainter, part_number: str, face: str, roll: int, insert: str, page
    ) -> None:
        """The light's path, with arrowheads where it enters and leaves."""
        path = page(drawing.project_mm(drawing.light_path_mm(part_number, face, roll, insert)))
        painter.setPen(QPen(RAY, 1.6))
        painter.drawPolyline(_polygon(path))
        painter.setBrush(RAY)
        for start, end in ((path[0], path[1]), (path[1], path[2])):
            middle = start + 0.55 * (end - start)
            along = end - start
            length = math.hypot(*along)
            if length < 1:
                continue
            unit = along / length
            side = np.array([-unit[1], unit[0]])
            tip = middle + 5 * unit
            painter.drawPolygon(
                _polygon(
                    np.array([tip, middle - 3 * unit + 3.2 * side, middle - 3 * unit - 3.2 * side])
                )
            )


class CutPicture(_PaperPicture):
    """The cube's cut as the side view draws it (``cage_cube_drawing.cut_on_bench_mm``), with
    the light along the axis, entering from the left."""

    def draw(self, painter: QPainter) -> None:
        inputs = self.inputs
        assert inputs is not None
        part_number, face = inputs["part"], inputs["entry_face"]
        roll, insert = ROLLS.index(inputs["roll"]), inputs["insert"]
        depth = drawing.centre_depth_mm(load_part(part_number), face)
        cut = drawing.cut_on_bench_mm(part_number, face, roll, insert, -depth)
        half_mm = max([depth * 1.15] + [float(np.abs(ring).max()) for ring in cut.rings])
        centre, scale = self._page_scale(half_mm * 1.05)

        def page(points: np.ndarray) -> np.ndarray:
            return np.column_stack(
                [centre.x() + scale * points[:, 0], centre.y() - scale * points[:, 1]]
            )

        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        for ring in cut.rings:
            path.addPolygon(_polygon(page(ring)))
            path.closeSubpath()
        # Not antialiased, or a faint seam shows where the unfolded halves meet; the ink
        # outline smooths the edges.
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillPath(path, BRASS)
        painter.fillPath(path, QBrush(engraving_brush(4)))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(INK, 1.0))
        for edge in cut.edges:
            painter.drawPolyline(_polygon(page(edge)))

        # The axis, then the light along it (the side view's path is unfolded at a mirror).
        left, right = page(np.array([[-half_mm, 0.0], [half_mm, 0.0]]))
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 0.9, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(*left), QPointF(*right))
        painter.setPen(QPen(RAY, 1.6))
        painter.drawLine(QPointF(*left), QPointF(*right))
        painter.setBrush(RAY)
        tip = left + np.array([0.25 * (right[0] - left[0]), 0.0])
        painter.drawPolygon(_polygon(np.array([tip + [5, 0], tip + [-3, 3.2], tip + [-3, -3.2]])))
        self._draw_optic(painter, part_number, face, roll, insert, page)
        holder, turned = cage_cubes.holder_and_turn(insert)
        if turned:
            leaving = drawing.light_path_mm(part_number, face, roll, insert)[2]
            text = f"side view \u00b7 the light turns {direction_text(leaving)}"
        else:
            text = "side view"
        self._caption(painter, text)

    @staticmethod
    def _draw_optic(
        painter: QPainter, part_number: str, face: str, roll: int, insert: str, page
    ) -> None:
        """The optic where the side view's plane cuts it: a line across the axis."""
        if insert == NOTHING:
            return
        line = drawing.optic_in_view_mm(part_number, face, roll)
        if line is None:
            return
        colour = MIRROR_FACE if insert == MIRROR else DICHROIC_FACE
        painter.setPen(QPen(QColor(colour), 3.0 if insert == DICHROIC_PASSES else 2.2))
        start, end = page(line)
        painter.drawLine(QPointF(*start), QPointF(*end))


class OptomechBrowser(QWidget):
    """Choose a cage cube to place: its part, what it holds, and how it is turned.

    Signals
    -------
    cube_chosen(object)
        The cube's inputs (a dict for ``cage_cubes.KIND``), whenever any of them changes.
    """

    cube_chosen = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self.entry_face = "-x"
        self.roll = 1  # turned so that a fold turns the light up, in the side view's plane
        self.quiet = False  # True while showing a placed cube's inputs: no cube_chosen
        # A placed cube's thickness as it is, which the box may show rounded: kept while the
        # box is left alone, so that turning the cube does not round it.
        self.exact_thickness_mm: float | None = None
        self._build_widgets()
        self._connect_signals()
        self.thickness_group.setVisible(False)  # it holds a mirror at first
        self.select_part(DEFAULT_PART)

    def _build_widgets(self) -> None:
        self.tree = QTreeWidget()
        self.tree.setObjectName("lensTree")  # the lens list's look
        self.tree.setColumnCount(1)
        self.tree.setHeaderLabels(["Cube"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setRootIsDecorated(False)
        self.tree.setFixedWidth(LIST_WIDTH_PX)
        cages: dict[str, list[str]] = {}
        for part_number in part_numbers():
            cages.setdefault(load_part(part_number).cage, []).append(part_number)
        for cage in sorted(cages, key=lambda name: float(name.split()[0])):
            heading = QTreeWidgetItem([cage])
            heading.setFlags(Qt.ItemFlag.ItemIsEnabled)
            font = heading.font(0)
            font.setBold(True)
            heading.setFont(0, font)
            self.tree.addTopLevelItem(heading)
            for part_number in cages[cage]:
                row = QTreeWidgetItem([part_number])
                row.setData(0, PART_ROLE, part_number)
                self.tree.addTopLevelItem(row)

        self.cube_picture = CubePicture()
        self.cut_picture = CutPicture()
        pictures = QHBoxLayout()
        pictures.setSpacing(8)
        pictures.addWidget(self.cube_picture)
        pictures.addWidget(self.cut_picture)

        self.holds = drop_down(HOLDS_COMBO_WIDTH_PX)
        for insert, label in zip(INSERTS, INSERT_LABELS, strict=True):
            self.holds.addItem(label, insert)
        self.holds.setToolTip("What the cube holds")
        self.thickness = number_box(
            THICKNESS_BOX_WIDTH_PX, (MIN_DICHROIC_THICKNESS_MM, MAX_DICHROIC_THICKNESS_MM), 2, " mm"
        )
        self.thickness.setValue(DEFAULT_DICHROIC_THICKNESS_MM)
        self.thickness.setToolTip("Dichroic thickness")
        self.thickness_group = group("t =", self.thickness)
        # It shows only for a dichroic the light passes; the row keeps its room meanwhile.
        policy = self.thickness_group.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.thickness_group.setSizePolicy(policy)
        self.turn_beam = self._medallion(turn_about_beam_icon(), "Turn about the beam")
        self.turn_vertical = self._medallion(turn_about_vertical_icon(), "Turn about the vertical")
        controls = QHBoxLayout()
        controls.setSpacing(12)
        controls.addWidget(group("holds", self.holds))
        controls.addWidget(self.thickness_group)
        controls.addStretch(1)
        controls.addWidget(self.turn_vertical)
        controls.addWidget(self.turn_beam)

        right = QVBoxLayout()
        right.setSpacing(8)
        right.addLayout(pictures, stretch=1)
        right.addLayout(controls)
        body = QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self.tree)
        body.addLayout(right, stretch=1)
        heading = QHBoxLayout()
        heading.setContentsMargins(8, 0, 10, 0)
        heading.addWidget(section_label("Cage cubes"))
        heading.addStretch()
        self.description_label = QLabel()
        self.description_label.setObjectName("panelValue")
        heading.addWidget(self.description_label)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        layout.addLayout(heading)
        layout.addLayout(body, stretch=1)

    @staticmethod
    def _medallion(icon, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setObjectName("signButton")  # the context bar's round buttons
        button.setIcon(icon)
        button.setIconSize(QSize(MEDALLION_BUTTON_SIZE_PX, MEDALLION_BUTTON_SIZE_PX))
        button.setToolTip(tooltip)
        button.setAutoRaise(True)
        return button

    def _connect_signals(self) -> None:
        self.tree.itemSelectionChanged.connect(self._on_part_changed)
        self.holds.currentIndexChanged.connect(self._on_insert_changed)
        self.thickness.valueChanged.connect(self._changed)
        self.turn_beam.clicked.connect(lambda: self._turn("beam"))
        self.turn_vertical.clicked.connect(lambda: self._turn("vertical"))

    # ------------------------------------------------------------------ choosing

    @property
    def part_number(self) -> str | None:
        """The chosen cube's part number, or None while none is chosen."""
        items = self.tree.selectedItems()
        return items[0].data(0, PART_ROLE) if items else None

    @property
    def insert(self) -> str:
        """What the cube holds (``cage_cubes.INSERTS``)."""
        return self.holds.currentData()

    def select_part(self, part_number: str) -> None:
        """Choose a cube in the list."""
        for index in range(self.tree.topLevelItemCount()):
            row = self.tree.topLevelItem(index)
            if row is not None and row.data(0, PART_ROLE) == part_number:
                self.tree.setCurrentItem(row)
                return

    def inputs(self) -> dict | None:
        """The chosen cube's inputs for ``cage_cubes.KIND``; None while none is chosen."""
        part_number = self.part_number
        if part_number is None:
            return None
        return {
            "part": part_number,
            "insert": self.insert,
            "entry_face": self.entry_face,
            "roll": ROLLS[self.roll],
            "dichroic_thickness_mm": self.thickness_mm(),
        }

    def show_inputs(self, inputs: Mapping[str, object]) -> None:
        """Show a placed cube's inputs (to change it here), without emitting ``cube_chosen``."""
        self.quiet = True
        try:
            self.entry_face = str(inputs["entry_face"])
            self.roll = ROLLS.index(str(inputs["roll"]))
            self.exact_thickness_mm = float(inputs["dichroic_thickness_mm"])  # type: ignore[arg-type]
            self.thickness.setValue(self.exact_thickness_mm)
            self.holds.setCurrentIndex(self.holds.findData(inputs["insert"]))
            self.select_part(str(inputs["part"]))
            # The part and insert just shown may not have changed: show the rest anyway.
            self.entry_face = str(inputs["entry_face"])
            self.roll = ROLLS.index(str(inputs["roll"]))
            self._changed()
        finally:
            self.quiet = False

    def thickness_mm(self) -> float:
        """The dichroic's thickness: the box's, or the placed cube's exact one while the box
        still shows it rounded."""
        exact = self.exact_thickness_mm
        shown = self.thickness.value()
        if exact is not None and round(exact, self.thickness.decimals()) == round(shown, 6):
            return exact
        return shown

    def _on_part_changed(self) -> None:
        part_number = self.part_number
        if part_number is None:
            self._changed()
            return
        # Only a cube with a clip may hold nothing (the C4W).
        empty_allowed = load_part(part_number).clip is not None
        index = self.holds.findData(NOTHING)
        self.holds.model().item(index).setEnabled(empty_allowed)
        if self.insert == NOTHING and not empty_allowed:
            self.holds.setCurrentIndex(self.holds.findData(MIRROR))  # which calls _changed
            return
        self._keep_usable()
        self._changed()

    def _on_insert_changed(self) -> None:
        self.thickness_group.setVisible(self.insert == DICHROIC_PASSES)
        self._keep_usable()
        self._changed()

    def _keep_usable(self) -> None:
        """Turn the cube to the first face the light can enter, if it can no longer enter the
        one it faced."""
        part_number = self.part_number
        if part_number is None:
            return
        faces = cage_cubes.usable_entry_faces(part_number, self.insert)
        if faces and self.entry_face not in faces:
            self.entry_face = faces[0]

    def _turn(self, about: str) -> None:
        part_number = self.part_number
        if part_number is None:
            return
        self.entry_face, self.roll = cage_cubes.turned(
            part_number, self.insert, self.entry_face, self.roll, about
        )
        self._changed()

    def _changed(self) -> None:
        inputs = self.inputs()
        if inputs is not None:
            self.cube_picture.show_cube(inputs)
            self.cut_picture.show_cube(inputs)
            part_number, insert = inputs["part"], inputs["insert"]
            self.turn_vertical.setEnabled(
                cage_cubes.turned(part_number, insert, self.entry_face, self.roll, "vertical")
                != (self.entry_face, self.roll)
            )
            self.description_label.setText(f"{part_number}: {DESCRIPTIONS.get(part_number, '')}")
        if not self.quiet:
            self.cube_chosen.emit(inputs)
