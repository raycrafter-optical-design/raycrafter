"""The scanner drawer's drawing: a catalogue scanner's mirror faces and edges, to scale (#487).

Each mirror is drawn face-on, its real outline in the face's own axes (``u`` along the shaft it
turns on, ``v`` across it), with the shaft as a dash-dot line, and below it edge-on, with its
thickness and the shaft's depth behind the face. Dimension lines give the width (along ``u``),
the length (along ``v``) and the thickness. The inks and the paper are those of the cage cube
drawings and the telescope sketches (``optomech_browser.PaperPicture``).

``drawing_layout`` works out where everything goes, in pixels, as a plain function of the part
and the size of the picture; ``ScannerPicture`` only paints it.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF

from raycrafter import palette
from raycrafter.gui.lens_shapes import engraving_brush
from raycrafter.gui.optomech_browser import PaperPicture
from raycrafter.gui.style import serif_family
from raycrafter.lenscatalog.scanners import ScannerEntry, ScannerMirror

INK = QColor(palette.TOOL_INK)
FACE = QColor(palette.FOLD_MIRROR).lighter(150)
BRASS = QColor(palette.TOOL_BRASS)
MUTED = QColor(palette.TEXT_MUTED)
LABEL_PX = 11  # the dimensions' and mirror names' type size
DIMENSION_SPACE_PX = 30  # room under a face for its dimension line and text
SIDE_SPACE_PX = 66  # room right of a column for its vertical dimensions and their text
TITLE_PX = 18  # room above a face for its name
EDGE_ROW_PX = 74  # the edge views' row, with the thickness dimension below
CAPTION_PX = 22  # as ``PaperPicture._caption``
PAD_PX = 12
COLUMN_GAP_PX = 14
MIN_THICKNESS_PX = 3.0  # an edge thinner than this is drawn this thick (the dimension is true)


@dataclass(frozen=True)
class PlateDrawing:
    """Where one mirror is drawn (pixels, y down).

    Attributes
    ----------
    mirror : ScannerMirror
        The catalogue mirror.
    number : int
        Its place in the part (0 or 1).
    face : QRectF
        The bounding box of the face-on outline: ``face.width() / scale`` is the outline's
        width along ``u`` in mm, ``face.height() / scale`` its length along ``v``.
    edge : QRectF
        The edge-on view: ``edge.width() / scale`` is the face's length along ``v``,
        ``edge.height() / scale`` the plate's thickness (drawn at least ``MIN_THICKNESS_PX``).
    origin : QPointF
        Where the face's origin (where the beam's axis meets it) is, face-on.
    """

    mirror: ScannerMirror
    number: int
    face: QRectF
    edge: QRectF
    origin: QPointF


@dataclass(frozen=True)
class DrawingLayout:
    """The scale (pixels per mm) and each drawn mirror's place."""

    scale: float
    plates: tuple[PlateDrawing, ...]


def outline_bounds_mm(mirror: ScannerMirror) -> tuple[float, float, float, float]:
    """The outline's ``(u_min, u_max, v_min, v_max)`` in mm (an ellipse is centred)."""
    outline = mirror.outline
    if outline.kind == "ellipse":
        half_u, half_v = 0.5 * outline.width_mm, 0.5 * outline.length_mm
        return -half_u, half_u, -half_v, half_v
    us = [vertex[0] for vertex in outline.vertices_mm]
    vs = [vertex[1] for vertex in outline.vertices_mm]
    return min(us), max(us), min(vs), max(vs)


def shown_mirrors(entry: ScannerEntry, mirror_index: int | None) -> list[tuple[int, ScannerMirror]]:
    """The mirrors the picture shows: all of the part's, or only ``mirror_index``."""
    numbered = list(enumerate(entry.mirrors))
    return numbered if mirror_index is None else [numbered[mirror_index]]


def drawing_layout(
    entry: ScannerEntry, mirror_index: int | None, width_px: float, height_px: float
) -> DrawingLayout:
    """Where each mirror goes in a picture ``width_px`` by ``height_px``: the faces in a row, each
    above its edge view, all at one scale so that the sizes can be compared."""
    shown = shown_mirrors(entry, mirror_index)
    bounds = [outline_bounds_mm(mirror) for _, mirror in shown]
    sizes = [(u1 - u0, v1 - v0) for u0, u1, v0, v1 in bounds]
    # A column is as wide as the larger of the face's width and its edge view's (the length).
    columns_mm = [max(size) for size in sizes]
    room_x = width_px - 2 * PAD_PX - (len(shown) - 1) * COLUMN_GAP_PX - len(shown) * SIDE_SPACE_PX
    room_y = height_px - CAPTION_PX - 2 * PAD_PX - TITLE_PX - DIMENSION_SPACE_PX - EDGE_ROW_PX
    scale = max(1.0, min(room_x / sum(columns_mm), room_y / max(v for _, v in sizes)))
    total_px = (
        sum(columns_mm) * scale + len(shown) * SIDE_SPACE_PX + (len(shown) - 1) * COLUMN_GAP_PX
    )
    left = 0.5 * (width_px - total_px)
    top = PAD_PX + TITLE_PX
    edge_top = top + max(v for _, v in sizes) * scale + DIMENSION_SPACE_PX + 10
    plates = []
    for (number, mirror), (u0, _u1, _v0, v1), (width_mm, length_mm), column_mm in zip(
        shown, bounds, sizes, columns_mm, strict=True
    ):
        column_px = column_mm * scale
        centre_x = left + 0.5 * column_px
        face_height = length_mm * scale
        face = QRectF(
            centre_x - 0.5 * width_mm * scale,
            top + 0.5 * (max(v for _, v in sizes) * scale - face_height),
            width_mm * scale,
            face_height,
        )
        # v runs up the page: the face's top edge is v_max.
        origin = QPointF(face.left() - u0 * scale, face.top() + v1 * scale)
        thickness_px = max(mirror.thickness_mm * scale, MIN_THICKNESS_PX)
        edge = QRectF(centre_x - 0.5 * length_mm * scale, edge_top, length_mm * scale, thickness_px)
        plates.append(PlateDrawing(mirror, number, face, edge, origin))
        left += column_px + SIDE_SPACE_PX + COLUMN_GAP_PX
    return DrawingLayout(scale, tuple(plates))


class ScannerPicture(PaperPicture):
    """The chosen scanner's mirrors on paper (see the module docstring)."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(250, 250)
        self.entry: ScannerEntry | None = None
        self.mirror_index: int | None = None
        self.layout_now: DrawingLayout | None = None  # what was last painted, for tests

    def show_scanner(self, entry: ScannerEntry, mirror_index: int | None) -> None:
        """Draw this part, or only its mirror ``mirror_index`` (None: all of them)."""
        self.entry, self.mirror_index = entry, mirror_index
        self.inputs = {"part": entry.part_number}  # PaperPicture draws while it has inputs
        self.cached = None
        self.update()

    def current_layout(self) -> DrawingLayout | None:
        """Where the mirrors are drawn at the picture's present size."""
        if self.entry is None:
            return None
        return drawing_layout(self.entry, self.mirror_index, self.width(), self.height())

    # ------------------------------------------------------------------ painting

    def draw(self, painter: QPainter) -> None:
        layout = self.layout_now = self.current_layout()
        entry = self.entry
        assert layout is not None and entry is not None
        font = QFont(serif_family())
        font.setPixelSize(LABEL_PX)
        painter.setFont(font)
        for plate in layout.plates:
            self._draw_face(painter, plate, layout.scale)
            self._draw_edge(painter, plate, layout.scale)
        caption = entry.part_number
        if self.mirror_index is not None:
            caption += f" mirror {self.mirror_index + 1} alone"
        if entry.is_pair and self.mirror_index is None and entry.pivot_spacing_mm is not None:
            caption += f" \u00b7 shafts {entry.pivot_spacing_mm:.2f} mm apart"
        self._caption(painter, caption)

    def _draw_face(self, painter: QPainter, plate: PlateDrawing, scale: float) -> None:
        """The outline face-on, its shaft and its width and length."""
        outline = plate.mirror.outline
        path = QPainterPath()
        if outline.kind == "ellipse":
            path.addEllipse(plate.face)
        else:
            origin = plate.origin
            path.addPolygon(
                QPolygonF(
                    [
                        QPointF(origin.x() + u * scale, origin.y() - v * scale)
                        for u, v in outline.vertices_mm
                    ]
                )
            )
            path.closeSubpath()
        painter.setPen(QPen(INK, 1.2))
        painter.setBrush(FACE)
        painter.drawPath(path)
        # The shaft the mirror turns on runs along u through the origin.
        painter.setPen(QPen(QColor(palette.ACCENT_DARK), 1.0, Qt.PenStyle.DashDotLine))
        shaft_y = plate.origin.y()
        painter.drawLine(
            QPointF(plate.face.left() - 8, shaft_y), QPointF(plate.face.right() + 8, shaft_y)
        )
        painter.setPen(INK)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(
            QRectF(plate.face.left(), plate.face.top() - 15, plate.face.width(), 14),
            Qt.AlignmentFlag.AlignCenter,
            f"mirror {plate.number + 1}" if len(self._shown()) > 1 else "face",
        )
        width_mm, length_mm = plate.face.width() / scale, plate.face.height() / scale
        below = plate.face.bottom() + 12
        self._dimension(
            painter,
            QPointF(plate.face.left(), below),
            QPointF(plate.face.right(), below),
            f"{width_mm:.2f}",
            above=False,
        )
        beside = plate.face.right() + 14
        self._dimension(
            painter,
            QPointF(beside, plate.face.top()),
            QPointF(beside, plate.face.bottom()),
            f"{length_mm:.2f}",
            vertical=True,
        )

    def _draw_edge(self, painter: QPainter, plate: PlateDrawing, scale: float) -> None:
        """The plate edge-on: its thickness and the shaft's depth behind the face."""
        edge = plate.edge
        painter.setPen(QPen(INK, 1.0))
        painter.setBrush(BRASS)
        painter.drawRect(edge)
        painter.setBrush(engraving_brush(4))
        painter.drawRect(edge)
        # The reflecting face is the top edge; the shaft is a circle on the face's v = 0.
        _u0, _u1, _v0, v1 = outline_bounds_mm(plate.mirror)
        shaft = QPointF(edge.right() - v1 * scale, edge.top() + plate.mirror.pivot_depth_mm * scale)
        painter.setPen(QPen(QColor(palette.ACCENT_DARK), 1.2))
        painter.setBrush(QColor(palette.PAPER))
        painter.drawEllipse(shaft, 3.0, 3.0)
        painter.setPen(QPen(FACE, 2.4))
        painter.drawLine(edge.topLeft(), edge.topRight())
        painter.setPen(INK)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawText(
            QRectF(edge.left(), edge.top() - 15, edge.width(), 14),
            Qt.AlignmentFlag.AlignCenter,
            "edge",
        )
        beside = edge.right() + 12
        self._dimension(
            painter,
            QPointF(beside, edge.top()),
            QPointF(beside, edge.top() + plate.mirror.thickness_mm * scale),
            f"{plate.mirror.thickness_mm:.2f}",
            vertical=True,
        )
        painter.setPen(MUTED)
        painter.drawText(
            QRectF(edge.left() - 30, edge.bottom() + 8, edge.width() + 60, 14),
            Qt.AlignmentFlag.AlignCenter,
            f"shaft {plate.mirror.pivot_depth_mm:.2f} behind face",
        )

    def _shown(self) -> list[tuple[int, ScannerMirror]]:
        assert self.entry is not None
        return shown_mirrors(self.entry, self.mirror_index)

    @staticmethod
    def _dimension(
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        text: str,
        vertical: bool = False,
        above: bool = True,
    ) -> None:
        """A dimension line from ``start`` to ``end`` with ticks at its ends and ``text`` (mm)
        beside it."""
        painter.setPen(QPen(INK, 0.9))
        painter.drawLine(start, end)
        tick = QPointF(0.0, 3.5) if not vertical else QPointF(3.5, 0.0)
        for point in (start, end):
            painter.drawLine(point - tick, point + tick)
        painter.setPen(QPen(INK))
        label = f"{text} mm"
        if vertical:
            middle = 0.5 * (start + end)
            painter.drawText(
                QRectF(middle.x() + 4, middle.y() - 7, 64, 14),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        else:
            middle = 0.5 * (start + end)
            offset = -16 if above else 2
            painter.drawText(
                QRectF(middle.x() - 40, middle.y() + offset, 80, 14),
                Qt.AlignmentFlag.AlignCenter,
                label,
            )
