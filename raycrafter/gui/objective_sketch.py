"""The diagram of a datasheet objective in its panel (#587): a section along the axis, light
from left to right as on the bench.

It shows the sample plane, the working distance to the objective's front, the cone the NA
accepts in the medium, the principal sphere the cone reaches (radius n f), the collimated beam
leaving, and the back aperture. With a field limit it shows the front aperture too, and beside
the section the cone accepted from points further and further off the axis.

Everything drawn comes from the ``AplanaticObjective`` itself: its geometry, and rays sent
through its own ``trace``, so the diagram cannot disagree with the rays on the bench.
``objective_drawing`` works out where everything goes, in pixels, as a plain function of the
objective and the room there is; ``ObjectiveSketch`` paints it. Both axes have one scale. The
few lengths that cannot be drawn to it (a back aperture very far away, a working distance of
less than a pixel or two) are named at the bottom of the diagram.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import (
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.element_drawing import OBJECTIVE_UNSTATED_WORKING_DISTANCE
from raycrafter.core.objective import AplanaticObjective, TracedRays
from raycrafter.core.objective_field_limit import FieldFalloff, FrontAperture, cone_directions
from raycrafter.gui.style import serif_family

MIN_WIDTH_PX, MIN_HEIGHT_PX = 440, 240
ROOMY_HEIGHT_PX = 330  # from here up the text is a size larger
MARGIN_PX = 8
# The section leaves room for the usual texts at its sides, so that it seldom moves for them.
USUAL_LEFT_TEXTS = ("water, n = 1.333", "front aperture", "WD not stated")
USUAL_RIGHT_TEXTS = ("⌀ 14.45 mm",)
LEFT_GAP_PX = 14  # from the texts on the left to the sample plane
BEAM_BEYOND_PX = 24  # the beam goes on this far past the back aperture
SIZE_LINE_PX = 34  # from the back aperture to its dimension line, and on to its text
SIZE_TEXT_PX = SIZE_LINE_PX + 7
WALL_PX = 8  # the housing's thickness
FRONT_BLADE_PX = 16  # how far the front aperture's blades are drawn
WALL_CLEARANCE_PX = 9  # between the beam or aperture and the housing's inside
MIN_GAP_PX = 3.0  # the least a distance from the sample is drawn as
# The furthest and widest the back aperture is drawn, against the principal sphere's radius
# and the beam; beyond that it is not to scale, and the diagram says so.
LONGEST_PUPIL_DISTANCE = 1.8
WIDEST_PUPIL = 1.5

FIELD_COLUMN_PX = 124  # the cones off the axis, right of the section
FIELD_ROW_PX = 46
MOST_FIELD_ROWS = 5
FAN_RAYS = 241
AXIAL_RAYS = 401
FIELD_STEPS = 100  # in which the edge of the accepted field is looked for
SHARE_NODES = (40, 90)  # polar and azimuth nodes: the share to about 0.5 %
_INSIDE = 1.0 - 1e-9  # a marginal ray, clear of the rounding of the limit it is on

# Names of what may not be drawn to scale, for the note at the bottom.
WORKING_DISTANCE, FRONT_APERTURE = "working distance", "front aperture"
PUPIL_DISTANCE, PUPIL_SIZE = "back aperture distance", "back aperture size"

INK = QColor(palette.TOOL_INK)
AXIS = QColor(palette.TOOL_AXIS)
RAY = QColor(palette.TOOL_RAY)
LIMIT = QColor(palette.STOP)
SPHERE = QColor(palette.ACCENT)
MEDIUM_COLOURS = {"Water": palette.MEDIUM_WATER, "Oil": palette.MEDIUM_OIL}
Align = Qt.AlignmentFlag


def length_text(length_mm: float) -> str:
    """A length for a label: "14.4 mm"."""
    return f"{length_mm:.4g} mm"


def trace_fan(
    objective: AplanaticObjective, sines: np.ndarray, height_mm: float | np.ndarray
) -> TracedRays:
    """Send rays through the objective in the y-z plane, at the angles to the axis with these
    sines, from the point of the sample at ``height_mm`` (y; one, or one for each ray)."""
    zeros = np.zeros_like(sines)
    directions = np.column_stack([zeros, sines, np.sqrt(1.0 - sines**2)])
    starts = np.column_stack([zeros, np.broadcast_to(height_mm, sines.shape), zeros])
    return objective.trace(starts, directions)


# ---------------------------------------------------------------------- the section


@dataclass(frozen=True)
class DrawnRay:
    """A ray from the axial point, in pixels, and whether it gets through."""

    points: tuple[QPointF, ...]
    passes: bool


@dataclass(frozen=True)
class ObjectiveDrawing:
    """Where the section's parts are, in pixels (y down; the axis is at ``axis_y``).

    Attributes
    ----------
    scale : float
        Pixels per mm, along the axis and across it.
    half_angle_deg : float
        The NA cone's half-angle in the medium.
    sample_x, front_x, sphere_x, pupil_x : float
        The sample plane, the objective's front, the principal sphere's vertex and the back
        aperture.
    rim : QPointF
        Where the upper edge of the NA cone meets the principal sphere.
    beam_half_px, pupil_half_px : float
        Half the width of the beam the whole NA cone makes, and of the back aperture.
    accepted_sine : float
        sin of the largest angle at which light from the axial point gets through.
    rays : tuple of DrawnRay
        The central ray, and those at the edge of what passes and of the NA cone.
    front_aperture : tuple of float or None
        The front aperture's place along the axis and half its width.
    not_to_scale : tuple of str
        What is not drawn to ``scale``.
    """

    scale: float
    half_angle_deg: float
    axis_y: float
    sample_x: float
    front_x: float
    sphere_x: float
    pupil_x: float
    rim: QPointF
    beam_half_px: float
    pupil_half_px: float
    accepted_sine: float
    rays: tuple[DrawnRay, ...]
    front_aperture: tuple[float, float] | None
    not_to_scale: tuple[str, ...]

    @property
    def barrel_half_px(self) -> float:
        """From the axis to the middle of the housing's wall at the barrel."""
        return max(self.beam_half_px, self.pupil_half_px) + WALL_CLEARANCE_PX + WALL_PX / 2


def objective_drawing(objective: AplanaticObjective, area: QRectF) -> ObjectiveDrawing:
    """Lay out the section of an objective, housing included, in the middle of ``area``."""
    sphere_mm = objective.object_sphere_radius_mm
    beam_half_mm = objective.focal_length_mm * objective.numerical_aperture
    pupil_half_mm = objective.back_aperture_diameter_mm / 2.0
    drawn_pupil_half_mm = min(pupil_half_mm, WIDEST_PUPIL * beam_half_mm)
    pupil_mm = objective.pupil_plane_distance_mm
    drawn_pupil_mm = min(pupil_mm, LONGEST_PUPIL_DISTANCE * sphere_mm)

    length_mm = sphere_mm + drawn_pupil_mm
    half_height_mm = max(beam_half_mm, drawn_pupil_half_mm)
    room_across = area.height() - 2.0 * (WALL_CLEARANCE_PX + WALL_PX)
    scale = min(area.width() / length_mm, max(room_across, 1.0) / (2.0 * half_height_mm))
    sample_x = area.center().x() - 0.5 * length_mm * scale
    axis_y = area.center().y()
    sphere_x = sample_x + sphere_mm * scale
    pupil_x = sphere_x + drawn_pupil_mm * scale

    not_to_scale = []

    def place(distance_mm: float, name: str) -> float:
        """Where a plane in front of the principal sphere is drawn, clear of the sample."""
        if distance_mm * scale < MIN_GAP_PX:
            not_to_scale.append(name)
        return sample_x + max(distance_mm * scale, MIN_GAP_PX)

    working_distance_mm = objective.working_distance_mm
    if working_distance_mm is None:  # as the side view draws it
        front_mm = OBJECTIVE_UNSTATED_WORKING_DISTANCE * objective.front_limit_distance_mm
        front_x = sample_x + max(front_mm * scale, MIN_GAP_PX)
    else:
        front_x = place(working_distance_mm, WORKING_DISTANCE)

    front_aperture = None
    limit = objective.field_limit
    if isinstance(limit, FrontAperture):
        widest_px = area.height() / 2.0 - FRONT_BLADE_PX
        opening_px = 0.5 * limit.diameter_mm * scale
        front_aperture = (place(limit.distance_mm, FRONT_APERTURE), min(opening_px, widest_px))
        if opening_px > widest_px and FRONT_APERTURE not in not_to_scale:
            not_to_scale.append(FRONT_APERTURE)
    if drawn_pupil_mm < pupil_mm:
        not_to_scale.append(PUPIL_DISTANCE)
    if drawn_pupil_half_mm < pupil_half_mm:
        not_to_scale.append(PUPIL_SIZE)

    # What passes, by the objective's own trace, from the point on the axis.
    sines = np.linspace(0.0, objective.sin_theta_max * _INSIDE, AXIAL_RAYS)
    accepted = trace_fan(objective, sines, 0.0).accepted
    stopped = np.flatnonzero(~accepted)
    accepted_sine = float(sines[-1] if stopped.size == 0 else sines[max(stopped[0] - 1, 0)])

    def drawn_ray(sine: float) -> DrawnRay:
        """One ray, up to whatever stops it."""
        traced = trace_fan(objective, np.array([sine]), 0.0)
        cosine = math.sqrt(1.0 - sine**2)
        start = QPointF(sample_x, axis_y)
        if front_aperture is not None and not traced.inside_field_limit[0]:
            assert isinstance(limit, FrontAperture)
            height_px = limit.distance_mm * sine / cosine * scale
            return DrawnRay((start, QPointF(front_aperture[0], axis_y - height_px)), False)
        exit_y = axis_y - float(traced.positions_mm[0, 1]) * scale
        on_sphere = QPointF(sample_x + sphere_mm * cosine * scale, exit_y)
        passes = bool(traced.accepted[0])
        end_x = pupil_x + (BEAM_BEYOND_PX if passes else 0.0)
        return DrawnRay((start, on_sphere, QPointF(end_x, exit_y)), passes)

    edges = [accepted_sine, accepted_sine / 2.0]
    if accepted_sine < sines[-1]:
        edges.append(float(sines[-1]))
    rays = [drawn_ray(0.0)] + [drawn_ray(sign * sine) for sine in edges for sign in (1, -1)]

    beam_half_px = beam_half_mm * scale
    return ObjectiveDrawing(
        scale=scale,
        half_angle_deg=math.degrees(math.asin(objective.sin_theta_max)),
        axis_y=axis_y,
        sample_x=sample_x,
        front_x=front_x,
        sphere_x=sphere_x,
        pupil_x=pupil_x,
        rim=QPointF(sample_x + objective.front_limit_distance_mm * scale, axis_y - beam_half_px),
        beam_half_px=beam_half_px,
        pupil_half_px=drawn_pupil_half_mm * scale,
        accepted_sine=accepted_sine,
        rays=tuple(rays),
        front_aperture=front_aperture,
        not_to_scale=tuple(not_to_scale),
    )


def housing_wall(drawing: ObjectiveDrawing) -> list[QPointF]:
    """The corners of the housing's upper wall, cut: from the front along the cone, clear of
    it, then straight to the back aperture; first its inside, then back along its outside.
    (The lower wall is its mirror image.)"""
    clearance = WALL_CLEARANCE_PX + WALL_PX / 2
    angle = math.radians(drawing.half_angle_deg)
    barrel = drawing.barrel_half_px
    # The middle of the snout's wall runs beside the cone's edge, up to the barrel (for a wide
    # barrel, more steeply, to reach it where the cone meets the principal sphere).
    rise_at_sample = clearance / math.cos(angle)
    shoulder_x = drawing.sample_x + (barrel - rise_at_sample) / math.tan(angle)
    shoulder_x = min(shoulder_x, drawing.rim.x())
    slope = (barrel - rise_at_sample) / (shoulder_x - drawing.sample_x)
    bend = WALL_PX / 2 * math.tan(math.atan(slope) / 2)

    def face(side: int) -> list[tuple[float, float]]:
        """The inside (-1) or outside (1) of the wall from the front to the back: (x, height)."""
        level = barrel + side * WALL_PX / 2
        at_front = barrel + (drawing.front_x - shoulder_x) * slope
        at_front += side * WALL_PX / 2 * math.sqrt(1.0 + slope**2)
        bend_x = max(shoulder_x - side * bend, drawing.front_x)
        return [(drawing.front_x, min(at_front, level)), (bend_x, level), (drawing.pupil_x, level)]

    return [QPointF(x, drawing.axis_y - height) for x, height in face(-1) + face(1)[::-1]]


# ---------------------------------------------------------------------- the field limit


@dataclass(frozen=True)
class FieldCone:
    """The cone accepted from one point of the sample.

    Attributes
    ----------
    height_mm : float
        The point's distance from the axis.
    share : float
        The share of the NA cone (its solid angle) that gets through the objective.
    accepted_sines : tuple of float
        The first and last sine of the accepted angles in the plane of the axis and the point,
        positive away from the axis; empty if nothing passes.
    """

    height_mm: float
    share: float
    accepted_sines: tuple[float, ...]


def field_edge_mm(objective: AplanaticObjective) -> float:
    """The height in the sample beyond which nothing gets through an objective with a field
    limit: the limit's own edge, or nearer the axis if the back aperture stops the light first
    (found by tracing, to one in ``FIELD_STEPS``)."""
    limit = objective.field_limit
    sine = objective.sin_theta_max
    if isinstance(limit, FieldFalloff):
        edge_mm = limit.field_radius_mm
    else:
        assert isinstance(limit, FrontAperture)
        edge_mm = 0.5 * limit.diameter_mm + limit.distance_mm * sine / math.sqrt(1.0 - sine**2)
    heights_mm = np.linspace(0.0, edge_mm, FIELD_STEPS + 1)
    sines = np.linspace(-1.0, 1.0, FAN_RAYS) * sine * _INSIDE
    accepted = trace_fan(
        objective, np.tile(sines, len(heights_mm)), np.repeat(heights_mm, FAN_RAYS)
    ).accepted
    lit = np.flatnonzero(accepted.reshape(len(heights_mm), FAN_RAYS).any(axis=1))
    if lit.size == 0 or lit[-1] >= 0.95 * FIELD_STEPS:  # the limit's own edge, exactly
        return edge_mm
    return float(heights_mm[lit[-1] + 1])


def field_cones(objective: AplanaticObjective, count: int) -> tuple[FieldCone, ...]:
    """The cones accepted from ``count`` points, evenly from the axis to the edge of the field;
    none without a field limit."""
    if objective.field_limit is None:
        return ()
    directions, weights = cone_directions(objective.sin_theta_max, *SHARE_NODES)
    sines = np.linspace(-1.0, 1.0, FAN_RAYS) * objective.sin_theta_max * _INSIDE
    cones = []
    for height_mm in np.linspace(0.0, field_edge_mm(objective), count):
        starts = np.tile([0.0, height_mm, 0.0], (len(directions), 1))
        share = float(np.sum(weights * objective.trace(starts, directions).accepted))
        passing = sines[trace_fan(objective, sines, height_mm).accepted]
        ends = (float(passing[0]), float(passing[-1])) if passing.size > 1 else ()
        cones.append(FieldCone(float(height_mm), share, ends))
    return tuple(cones)


# ---------------------------------------------------------------------- the widget


class ObjectiveSketch(QWidget):
    """The diagram; ``show_objective`` gives it what to draw and repaints it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(MIN_WIDTH_PX, MIN_HEIGHT_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.objective: AplanaticObjective | None = None
        self.medium = ""
        self.cones: tuple[FieldCone, ...] = ()  # with a field limit; the last at its edge
        self.drawing: ObjectiveDrawing | None = None  # as last painted
        self.labels: list[tuple[str, QRectF]] = []  # each text last painted, and where

    def show_objective(self, objective: AplanaticObjective, medium: str) -> None:
        """Draw this objective; ``medium`` is the name of what its sample is in."""
        if (objective, medium) == (self.objective, self.medium):
            return
        self.objective, self.medium = objective, medium
        self.cones = field_cones(objective, self._field_row_count())
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """A taller diagram has room for more cones off the axis."""
        super().resizeEvent(event)
        if self.objective is not None and len(self.cones) not in (0, self._field_row_count()):
            self.cones = field_cones(self.objective, self._field_row_count())

    def _field_row_count(self) -> int:
        """How many cones off the axis fit below the column's heading."""
        room = self.height() - 2 * MARGIN_PX - 34
        return max(2, min(MOST_FIELD_ROWS, int(room // FIELD_ROW_PX)))

    # ------------------------------------------------------------------ painting

    def paintEvent(self, _event: QPaintEvent | None) -> None:  # noqa: N802 (Qt's name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.setBrush(QColor(palette.PAPER))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
        objective = self.objective
        if objective is None:
            return
        self.labels = []
        font = QFont(serif_family())
        font.setPixelSize(13 if self.height() >= ROOMY_HEIGHT_PX else 12)
        painter.setFont(font)
        row = painter.fontMetrics().height()

        page = QRectF(self.rect()).adjusted(MARGIN_PX, MARGIN_PX, -MARGIN_PX, -MARGIN_PX)
        if self.cones:
            column = QRectF(page)
            column.setLeft(page.right() - FIELD_COLUMN_PX)
            page.setRight(column.left() - MARGIN_PX)
            painter.setPen(QPen(QColor(palette.BORDER_SOFT), 1))
            painter.drawLine(page.topRight(), page.bottomRight())
            self._field_column(painter, column, row)

        # Above the section its planes' names; below it the lengths, then the note on scale.
        left_texts = self._left_texts(objective)
        wanted = [text for text, _colour in left_texts] + list(USUAL_LEFT_TEXTS)
        left = max(map(painter.fontMetrics().horizontalAdvance, wanted)) + LEFT_GAP_PX + 2
        wanted = [f"⌀ {length_text(objective.back_aperture_diameter_mm)}", *USUAL_RIGHT_TEXTS]
        right = max(map(painter.fontMetrics().horizontalAdvance, wanted)) + SIZE_TEXT_PX + 2
        section = page.adjusted(left, row + 6, -right, -(2 * row + 18))
        drawing = self.drawing = objective_drawing(objective, section)
        self._medium(painter, drawing)
        self._beam(painter, drawing, objective)
        self._housing(painter, drawing)
        self._sample(painter, drawing, section)
        self._sphere(painter, drawing)
        self._rays(painter, drawing)
        self._apertures(painter, drawing)
        if PUPIL_DISTANCE in drawing.not_to_scale:
            self._break_mark(painter, drawing)

        self._plane_names(painter, drawing, page, section, row)
        self._working_distance(painter, drawing, objective, page, section, row)
        self._lengths_below(painter, drawing, objective, page, section, row)
        self._medium_column(painter, drawing, left_texts, page, row)
        self._pupil_size(painter, drawing, objective, page, row)
        self._scale_note(painter, drawing, page, row)
        painter.end()

    def _text(
        self,
        painter: QPainter,
        box: QRectF,
        text: str,
        align: Qt.AlignmentFlag = Align.AlignHCenter,
        colour: QColor = INK,
        italic: bool = False,
    ) -> None:
        """One line of text in ``box``, noted in ``labels``."""
        painter.save()
        font = painter.font()
        font.setItalic(italic)
        painter.setFont(font)
        painter.setPen(colour)
        flags = align | Align.AlignVCenter
        shown = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, int(box.width()) + 1
        )
        painter.drawText(box, flags, shown)
        self.labels.append((shown, painter.boundingRect(box, flags, shown)))
        painter.restore()

    # ---- the section's parts

    def _medium(self, painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """The immersion between the sample and the front (nothing for air)."""
        if self.medium == "Air":
            return
        colour = QColor(MEDIUM_COLOURS.get(self.medium, palette.MEDIUM_CUSTOM))
        colour.setAlpha(90)
        half = drawing.axis_y - housing_wall(drawing)[-1].y()
        width = drawing.front_x - drawing.sample_x
        painter.fillRect(QRectF(drawing.sample_x, drawing.axis_y - half, width, 2 * half), colour)

    @staticmethod
    def _beam(painter: QPainter, drawing: ObjectiveDrawing, objective: AplanaticObjective) -> None:
        """The light that gets through: the cone up to the principal sphere, then the beam."""
        radius_px = objective.object_sphere_radius_mm * drawing.scale
        angle_deg = math.degrees(math.asin(drawing.accepted_sine))
        half_px = radius_px * drawing.accepted_sine
        tip = QPointF(drawing.sample_x, drawing.axis_y)
        sphere_box = QRectF(tip.x() - radius_px, tip.y() - radius_px, 2 * radius_px, 2 * radius_px)
        behind = QPainterPath(QPointF(drawing.pupil_x + BEAM_BEYOND_PX, drawing.axis_y + half_px))
        behind.arcTo(sphere_box, -angle_deg, 2 * angle_deg)
        behind.lineTo(drawing.pupil_x + BEAM_BEYOND_PX, drawing.axis_y - half_px)
        behind.closeSubpath()
        cone = _sector(tip, radius_px, -angle_deg, angle_deg)
        for part, alpha in ((cone, 40), (behind, 20)):
            fill = QColor(RAY)
            fill.setAlpha(alpha)
            painter.fillPath(part, fill)

    @staticmethod
    def _housing(painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """The housing's two cut walls, engraved brass, and the front face between them."""
        corners = housing_wall(drawing)
        upper = QPainterPath()
        upper.addPolygon(QPolygonF(corners))
        upper.closeSubpath()
        for sign in (1, -1):
            painter.save()
            painter.translate(0, drawing.axis_y)
            painter.scale(1, sign)
            painter.translate(0, -drawing.axis_y)
            painter.fillPath(upper, QColor(palette.TOOL_BRASS))
            painter.save()
            painter.setClipPath(upper)
            painter.setPen(QPen(QColor(palette.TOOL_HATCH), 0.65))
            box = upper.boundingRect()
            for x in range(int(box.left() - box.height()), int(box.right()), 5):
                painter.drawLine(QPointF(x, box.bottom()), QPointF(x + box.height(), box.top()))
            painter.restore()
            painter.strokePath(upper, QPen(INK, 1.1))
            painter.restore()
        painter.setPen(QPen(INK, 1.0))
        inside = corners[0]
        painter.drawLine(inside, QPointF(inside.x(), 2 * drawing.axis_y - inside.y()))

    def _sample(self, painter: QPainter, drawing: ObjectiveDrawing, section: QRectF) -> None:
        """The sample plane, with a sliver of sample behind it and the field that the limit
        accepts marked on it; and the axis."""
        x = drawing.sample_x
        painter.fillRect(
            QRectF(x - 6, section.top(), 6, section.height()), QColor(palette.PHANTOM_TISSUE)
        )
        painter.setPen(QPen(INK, 1.5))
        painter.drawLine(QPointF(x, section.top()), QPointF(x, section.bottom()))
        if self.cones:
            half = min(self.cones[-1].height_mm * drawing.scale, section.height() / 2)
            painter.setPen(QPen(LIMIT, 4, cap=Qt.PenCapStyle.FlatCap))
            painter.drawLine(
                QPointF(x - 2, drawing.axis_y - half), QPointF(x - 2, drawing.axis_y + half)
            )
        painter.setPen(QPen(AXIS, 0.9, Qt.PenStyle.DashDotLine))
        painter.drawLine(
            QPointF(x, drawing.axis_y), QPointF(drawing.pupil_x + BEAM_BEYOND_PX, drawing.axis_y)
        )

    @staticmethod
    def _sphere(painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """The principal sphere, as far as the NA cone reaches it, and the cone's half-angle
        (named beside its arc in a cone wide enough)."""
        painter.setBrush(Qt.BrushStyle.NoBrush)
        sphere_px = drawing.sphere_x - drawing.sample_x
        full = drawing.half_angle_deg
        for radius, start_deg, pen in (
            (sphere_px, -full, QPen(SPHERE, 1.8)),
            (min(34.0, 0.6 * sphere_px), 0.0, QPen(INK, 1.0)),
        ):
            painter.setPen(pen)
            box = QRectF(drawing.sample_x - radius, drawing.axis_y - radius, 2 * radius, 2 * radius)
            painter.drawArc(box, round(start_deg * 16), round((full - start_deg) * 16))
        if full < 40.0:
            return
        # Between the marginal ray and the one half way out, and clear of the front face.
        along, up = math.cos(math.radians(0.79 * full)), math.sin(math.radians(0.79 * full))
        out = radius + 9
        if abs(drawing.sample_x + out * along - drawing.front_x) < 8:
            out += 14
        centre = QPointF(drawing.sample_x + out * along, drawing.axis_y - out * up)
        painter.drawText(QRectF(centre.x() - 8, centre.y() - 8, 16, 16), Align.AlignCenter, "θ")

    @staticmethod
    def _rays(painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """The rays from the axial point: solid with an arrow if they get through, dashed up
        to what stops them if not."""
        for ray in drawing.rays:
            style = Qt.PenStyle.SolidLine if ray.passes else Qt.PenStyle.DashLine
            painter.setPen(QPen(RAY, 1.2, style))
            painter.drawPolyline(QPolygonF(ray.points))
            end = ray.points[-1]
            if ray.passes:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(RAY)
                painter.drawPolygon(
                    QPolygonF([end, end + QPointF(-7, -2.5), end + QPointF(-7, 2.5)])
                )
        painter.setPen(QPen(INK, 0.8))
        painter.setBrush(RAY)
        painter.drawEllipse(QPointF(drawing.sample_x, drawing.axis_y), 2.6, 2.6)

    @staticmethod
    def _apertures(painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """The back aperture's blades, up to the housing, and the front aperture's."""
        blades = [(drawing.pupil_x, drawing.pupil_half_px, drawing.barrel_half_px, INK)]
        if drawing.front_aperture is not None:
            x, half = drawing.front_aperture
            blades.append((x, half, half + FRONT_BLADE_PX, LIMIT))
        for x, inner, outer, colour in blades:
            painter.setPen(QPen(colour, 3, cap=Qt.PenCapStyle.FlatCap))
            for sign in (-1, 1):
                painter.drawLine(
                    QPointF(x, drawing.axis_y + sign * inner),
                    QPointF(x, drawing.axis_y + sign * outer),
                )

    @staticmethod
    def _break_mark(painter: QPainter, drawing: ObjectiveDrawing) -> None:
        """Two slashes with a gap between them across the barrel: a length left out."""
        middle = 0.5 * (drawing.sphere_x + drawing.pupil_x)
        half = drawing.barrel_half_px + WALL_PX
        lean, gap = 5, QPointF(7, 0)
        foot = QPointF(middle - lean, drawing.axis_y + half) - gap / 2
        head = QPointF(middle + lean, drawing.axis_y - half) - gap / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.PAPER))
        painter.drawPolygon(QPolygonF([foot, head, head + gap, foot + gap]))
        painter.setPen(QPen(INK, 1.0))
        painter.drawLine(foot, head)
        painter.drawLine(foot + gap, head + gap)

    # ---- its labels and lengths

    @staticmethod
    def _dimension(painter: QPainter, start: QPointF, end: QPointF) -> None:
        """A dimension line along or across the axis, with arrowheads: inside the length, or
        pointing at it from outside if it is too short for them."""
        painter.setPen(QPen(AXIS, 0.9))
        length = math.hypot(end.x() - start.x(), end.y() - start.y())
        along = (end - start) / length if length > 0 else QPointF(1, 0)
        across = QPointF(-along.y(), along.x())
        outside = length < 16
        if outside:
            painter.drawLine(start - along * 11, start)
            painter.drawLine(end, end + along * 11)
        else:
            painter.drawLine(start, end)
        painter.setBrush(AXIS)
        painter.setPen(Qt.PenStyle.NoPen)
        for tip, inward in ((start, along), (end, along * -1.0)):
            back = tip + inward * (-6.0 if outside else 6.0)
            painter.drawPolygon(QPolygonF([tip, back + across * 2.2, back - across * 2.2]))

    @staticmethod
    def _witness(painter: QPainter, start: QPointF, end: QPointF) -> None:
        """A faint line from a part to its dimension line or name."""
        painter.setPen(QPen(AXIS, 0.7, Qt.PenStyle.DotLine))
        painter.drawLine(start, end)

    def _plane_names(
        self,
        painter: QPainter,
        drawing: ObjectiveDrawing,
        page: QRectF,
        section: QRectF,
        row: int,
    ) -> None:
        """Above the section: the sample, the principal sphere and the back aperture. A name
        gives way to the one on its right."""
        name_y = page.top()
        right = page.right()
        housing_top = drawing.axis_y - drawing.barrel_half_px - WALL_PX / 2
        for name, x, colour, reach in (
            ("back aperture", drawing.pupil_x, INK, housing_top),
            ("principal sphere", drawing.sphere_x, SPHERE, drawing.axis_y),
            ("sample", drawing.sample_x, INK, section.top()),
        ):
            size = painter.fontMetrics().horizontalAdvance(name) + 2
            left = min(x - size / 2, right - size)
            self._text(painter, QRectF(left, name_y, size, row), name, colour=colour)
            self._witness(painter, QPointF(x, name_y + row), QPointF(x, reach))
            right = left - 8

    def _working_distance(
        self,
        painter: QPainter,
        drawing: ObjectiveDrawing,
        objective: AplanaticObjective,
        page: QRectF,
        section: QRectF,
        row: int,
    ) -> None:
        """The working distance, at the top, where the housing leans furthest away from the
        sample; its text left of the sample."""
        line_y = section.top() + row / 2
        stated = objective.working_distance_mm
        if stated is not None:
            wall_top = housing_wall(drawing)[-1]
            self._witness(painter, wall_top, QPointF(wall_top.x(), min(line_y - 4, wall_top.y())))
            self._dimension(
                painter, QPointF(drawing.sample_x, line_y), QPointF(drawing.front_x, line_y)
            )
        text = "WD not stated" if stated is None else f"WD {length_text(stated)}"
        width = drawing.sample_x - LEFT_GAP_PX - page.left()
        box = QRectF(page.left(), line_y - row / 2, width, row)
        self._text(painter, box, text, Align.AlignRight)

    def _lengths_below(
        self,
        painter: QPainter,
        drawing: ObjectiveDrawing,
        objective: AplanaticObjective,
        page: QRectF,
        section: QRectF,
        row: int,
    ) -> None:
        """Below the section: the principal sphere's radius n f, and from there the back
        aperture's distance."""
        line_y = section.bottom() + 8
        for x, start_y in (
            (drawing.sample_x, section.bottom()),
            (drawing.sphere_x, drawing.axis_y),
            (drawing.pupil_x, drawing.axis_y + drawing.barrel_half_px + WALL_PX / 2),
        ):
            self._witness(painter, QPointF(x, start_y), QPointF(x, line_y + 4))
        name = "f" if objective.object_index == 1.0 else "n f"
        sphere_text = f"{name} = {length_text(objective.object_sphere_radius_mm)}"
        pupil_text = length_text(objective.pupil_plane_distance_mm)
        if objective.pupil_distance_mm is None:
            pupil_text = f"f = {pupil_text}"
        # A short distance's text goes to its right, and the other gives way to it.
        size = painter.fontMetrics().horizontalAdvance(pupil_text) + 2
        middle = 0.5 * (drawing.sphere_x + drawing.pupil_x)
        left = min(max(middle - size / 2, drawing.sphere_x + 4), page.right() - size)
        self._text(painter, QRectF(left, line_y + 4, size, row), pupil_text)
        size = painter.fontMetrics().horizontalAdvance(sphere_text) + 2
        middle = 0.5 * (drawing.sample_x + drawing.sphere_x)
        left = min(middle - size / 2, left - 6 - size)
        self._text(painter, QRectF(left, line_y + 4, size, row), sphere_text)
        for start, end in (
            (drawing.sample_x, drawing.sphere_x),
            (drawing.sphere_x, drawing.pupil_x),
        ):
            self._dimension(painter, QPointF(start, line_y), QPointF(end, line_y))

    def _left_texts(self, objective: AplanaticObjective) -> list[tuple[str, QColor]]:
        """What goes left of the sample, with its colour: the cone's half-angle, the NA and the
        medium, and the front aperture's size and place."""
        half_angle_deg = math.degrees(math.asin(objective.sin_theta_max))
        medium = "" if self.medium == "Other" else f"{self.medium.lower()}, "
        texts = [
            (f"θ = {half_angle_deg:.1f}°", INK),
            (f"NA {objective.numerical_aperture:.3g}", INK),
            (f"{medium}n = {objective.object_index:.4g}", INK),
        ]
        limit = objective.field_limit
        if isinstance(limit, FrontAperture):
            texts += [
                ("front aperture", LIMIT),
                (f"⌀ {length_text(limit.diameter_mm)}", LIMIT),
                (f"at {length_text(limit.distance_mm)}", LIMIT),
            ]
        return texts

    def _medium_column(
        self,
        painter: QPainter,
        drawing: ObjectiveDrawing,
        texts: list[tuple[str, QColor]],
        page: QRectF,
        row: int,
    ) -> None:
        """The texts left of the sample, from the axis down, or as far up as they all need to
        stay clear of the note at the bottom."""
        y = min(drawing.axis_y - row / 2, page.bottom() - (len(texts) + 1) * row - 4)
        for number, (text, colour) in enumerate(texts):
            gap = 4 if colour is LIMIT else 0
            width = drawing.sample_x - LEFT_GAP_PX - page.left()
            box = QRectF(page.left(), y + number * row + gap, width, row)
            self._text(painter, box, text, Align.AlignRight, colour)

    def _pupil_size(
        self,
        painter: QPainter,
        drawing: ObjectiveDrawing,
        objective: AplanaticObjective,
        page: QRectF,
        row: int,
    ) -> None:
        """Right of the section: the back aperture's diameter, and the beam's if it differs."""
        x = drawing.pupil_x + SIZE_LINE_PX
        half = drawing.pupil_half_px
        for sign in (-1, 1):
            y = drawing.axis_y + sign * half
            self._witness(
                painter, QPointF(drawing.pupil_x + BEAM_BEYOND_PX + 2, y), QPointF(x + 4, y)
            )
        self._dimension(
            painter, QPointF(x, drawing.axis_y - half), QPointF(x, drawing.axis_y + half)
        )
        diameter_mm = objective.back_aperture_diameter_mm
        lines = [(f"⌀ {length_text(diameter_mm)}", INK)]
        if objective.pupil_diameter_mm is None:
            lines.append(("2 f NA", AXIS))
        beam_mm = 2.0 * objective.object_sphere_radius_mm * drawing.accepted_sine
        if abs(beam_mm - diameter_mm) > 0.005 * diameter_mm:
            lines += [("beam", RAY), (f"⌀ {length_text(beam_mm)}", RAY)]
        y = drawing.axis_y - 0.5 * len(lines) * row
        text_x = drawing.pupil_x + SIZE_TEXT_PX
        for number, (text, colour) in enumerate(lines):
            box = QRectF(text_x, y + number * row, page.right() - text_x, row)
            self._text(painter, box, text, Align.AlignLeft, colour)

    def _scale_note(
        self, painter: QPainter, drawing: ObjectiveDrawing, page: QRectF, row: int
    ) -> None:
        """At the bottom: that the section is to scale, or what in it is not."""
        names = list(drawing.not_to_scale)
        if PUPIL_DISTANCE in names and PUPIL_SIZE in names:  # the last two, as one
            names[-2:] = ["back aperture"]
        note = f"not to scale: {', '.join(names)}" if names else "to scale"
        box = QRectF(page.left(), page.bottom() - row, page.width() - 6, row)
        self._text(painter, box, note, Align.AlignRight, AXIS, italic=True)

    # ---- the cones off the axis

    def _field_column(self, painter: QPainter, column: QRectF, row: int) -> None:
        """How the accepted cone shrinks off the axis: for each height in the sample, the NA
        cone (outline) and the part of it that gets through (filled), with its share."""
        assert self.objective is not None
        for number, (text, colour) in enumerate((("accepted cone", LIMIT), ("off the axis", AXIS))):
            box = QRectF(column.left(), column.top() + number * (row - 1), column.width(), row)
            self._text(painter, box, text, colour=colour)
        top = column.top() + 2 * row + 2
        pitch = (column.bottom() - top) / len(self.cones)
        sine = self.objective.sin_theta_max
        full_deg = math.degrees(math.asin(sine))
        radius = min((pitch - 6) / (2 * sine), 40.0)
        for number, cone in enumerate(self.cones):
            tip = QPointF(column.left() + 8, top + (number + 0.5) * pitch)
            if cone.accepted_sines:
                low, high = (math.degrees(math.asin(sine)) for sine in cone.accepted_sines)
                fill = QColor(RAY)
                fill.setAlpha(95)
                painter.fillPath(_sector(tip, radius, low, high), fill)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(AXIS, 0.9))
            painter.drawPath(_sector(tip, radius, -full_deg, full_deg))
            box = QRectF(tip.x() + 48, tip.y() - row, column.right() - tip.x() - 48, row)
            self._text(painter, box, f"{cone.height_mm:.3g} mm", Align.AlignLeft)
            share = f"{100 * cone.share:.0f} %"
            self._text(painter, box.translated(0, row), share, Align.AlignLeft, RAY)


def _sector(tip: QPointF, radius: float, low_deg: float, high_deg: float) -> QPainterPath:
    """The sector of a circle about ``tip`` between two angles up from the axis."""
    box = QRectF(tip.x() - radius, tip.y() - radius, 2 * radius, 2 * radius)
    path = QPainterPath(tip)
    path.arcTo(box, low_deg, high_deg - low_deg)
    path.closeSubpath()
    return path
