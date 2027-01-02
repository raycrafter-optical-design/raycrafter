"""Focal points and foci on the side view, and snapping to them while something moves.

``PlaneGuide`` shows the focal points of the lens or assembly under the pointer (or
selected), each tagged with its distance from the glass. While something is dragged or being
placed, it shows every plane it could be put on, and the moving lens's own focal points (with
their distances), which move with it. It snaps to a plane when a point of what is
moving comes within SNAP_DISTANCE_PX of it (``core.key_planes``). Holding Alt (Option on a
Mac) moves freely. The planes are worked out when a drag starts, not on every movement.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QApplication

from raycrafter import palette
from raycrafter.core import key_planes
from raycrafter.core.key_planes import (
    FOCUS,
    LEAST_WALK,
    SCAN_PLANE,
    SCANNER,
    SOURCE,
    Anchor,
    KeyPlane,
)
from raycrafter.core.state import AnyElement, is_focusing
from raycrafter.gui.tag_labels import TagLabel

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

SNAP_DISTANCE_PX = 8
MARK_HEIGHT_FRACTION = 0.3  # of half the y range: how far a mark reaches up and down
MARK_Z_VALUE = 25  # above the rays, below the captions
PLANE_ANCHOR = [Anchor(0.0, "it")]  # of the source, image or evaluation plane


@dataclass
class _Moving:
    """What is being dragged or placed, and what it can snap to."""

    key: object  # tells one drag or placement from the next
    anchors: list[Anchor]
    planes: list[KeyPlane]
    changes_foci: bool  # True for lenses: foci behind them move with them
    snapped: str = ""  # what is snapped to what, in words; empty when free
    # The element the pointer holds, and its focal points (or its assembly's) as they were
    # when its front was at ``start_z``: they move with it, and are not worked out again.
    leader: AnyElement | None = None
    own_planes: Sequence[KeyPlane] = ()
    start_z: float = 0.0
    leader_shown: bool = True  # False while a ghost is not on the plot

    def own_planes_now(self) -> list[KeyPlane]:
        """The moving element's focal points where it is now."""
        if self.leader is None or not self.leader_shown:
            return []
        shift = self.leader.z - self.start_z
        return [replace(plane, z_mm=plane.z_mm + shift) for plane in self.own_planes]


def _offered(planes: list[KeyPlane], anchors: list[Anchor]) -> list[KeyPlane]:
    """The planes to mark while what has ``anchors`` moves: a scan plane only for a scanner,
    which alone can go on it, and the least beam walk only for what belongs there."""
    return [
        plane
        for plane in planes
        if plane.kind not in (SCAN_PLANE, LEAST_WALK)
        or any(key_planes.takes(plane, anchor) for anchor in anchors)
    ]


class PlaneGuide:
    """The marks of the key planes, and the snapping to them.

    Parameters
    ----------
    view : SideView
        The side view: its model, plot and marked elements are used.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.moving: _Moving | None = None
        self.shown: list[KeyPlane] = []  # the planes marked now
        self.measured: list[KeyPlane] = []  # those tagged with their distance from the glass
        self.curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.KEY_PLANE, width=1, style=Qt.PenStyle.DashLine), connect="finite"
        )
        self.snap_curve = pg.PlotCurveItem(pen=pg.mkPen(palette.KEY_PLANE, width=2))
        for item in (self.curve, self.snap_curve):
            item.setZValue(MARK_Z_VALUE)
            view.getPlotItem().addItem(item, ignoreBounds=True)
        self.tags: list[TagLabel] = []  # a pool: only the first len(shown) are visible
        self.snap_tag = self._new_tag()

    # ------------------------------------------------------------------ moving

    def start_element_drag(self, element_index: int) -> None:
        """An element is being dragged (call on every movement; the first one counts)."""
        if self.moving is not None and self.moving.key == "element":
            return
        state = self.view.model.state
        moving_indices = key_planes.moving_with(state, element_index)
        anchors = key_planes.anchors(state, element_index)
        self.moving = _Moving(
            key="element",
            anchors=anchors,
            planes=_offered(key_planes.targets(state, moving_indices), anchors),
            changes_foci=any(is_focusing(state.elements[i]) for i in moving_indices),
            leader=state.elements[element_index],
            own_planes=key_planes.own_focal_planes(state, element_index),
            start_z=state.elements[element_index].z,
        )

    def start_placement(self, new_elements: list[AnyElement]) -> None:
        """New elements are following the pointer; they snap by the first one's anchors."""
        state = self.view.model.state
        anchors = key_planes.new_element_anchors(
            state, new_elements[0], paired=len(new_elements) > 1
        )
        self.moving = _Moving(
            key="placement",
            anchors=anchors,
            planes=_offered(key_planes.targets(state), anchors),
            changes_foci=any(is_focusing(element) for element in new_elements),
            leader=new_elements[0],
            own_planes=key_planes.new_element_focal_planes(state, new_elements[0]),
            start_z=new_elements[0].z,
            leader_shown=False,
        )
        self.update()  # show the targets before the pointer reaches the plot

    def start_plane_drag(self, key: str) -> None:
        """The source, image or evaluation plane is being dragged."""
        if self.moving is not None and self.moving.key == key:
            return
        state = self.view.model.state
        if key == "evaluation":  # only where the evaluation plane may go (#245)
            planes = key_planes.evaluation_plane_targets(state)
            self.moving = _Moving(key, PLANE_ANCHOR, planes, changes_foci=False)
            return
        # The source plane moves the foci; the image plane changes nothing. Neither of the two
        # is put on the source plane itself, nor on a scanner or a scan plane.
        planes = [
            plane
            for plane in key_planes.targets(state)
            if plane.kind not in (SOURCE, SCANNER, SCAN_PLANE, LEAST_WALK)
        ]
        if key == "source":
            planes = [plane for plane in planes if plane.kind != FOCUS]
        self.moving = _Moving(key, PLANE_ANCHOR, planes, changes_foci=False)

    def snapped(self, front_z: float) -> float:
        """Where to put what is moving, whose front the pointer wants at ``front_z``: on a
        plane within reach, or just there."""
        moving = self.moving
        if moving is None:
            return front_z
        moving.snapped = ""
        if QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier:
            return front_z
        planes = moving.planes
        if moving.changes_foci:
            # Only a focus made in front of where the lens would go stays put, and a source
            # plane locked to a lens in front of there.
            elements = self.view.model.state.elements
            planes = [
                plane
                for plane in planes
                if not (plane.kind == FOCUS or (plane.kind == SOURCE and plane.element_indices))
                or (
                    plane.element_indices[0] < len(elements)
                    and elements[plane.element_indices[0]].back_z <= front_z
                )
            ]
        tolerance_mm = SNAP_DISTANCE_PX * self.view.getPlotItem().vb.viewPixelSize()[0]
        found = key_planes.snap(front_z, moving.anchors, planes, tolerance_mm)
        if found is None:
            return front_z
        snapped_z, anchor, plane = found
        moving.snapped = f"{anchor.name} on {plane.label}"
        self._draw_snap(plane.z_mm, moving.snapped)
        return snapped_z

    def arrived(self, wanted_z: float, actual_z: float | None) -> None:
        """What moves has been put somewhere: say that nothing is snapped if it could not get
        where it was put (None: it fits nowhere), and redraw the marks, its own focal points
        among them."""
        if self.moving is None:
            return
        if actual_z is None or abs(wanted_z - actual_z) > key_planes.MOVE_TOLERANCE_MM:
            self.moving.snapped = ""
        self.moving.leader_shown = True
        self.update()

    def hide_own_planes(self) -> None:
        """The ghost being placed has left the plot: its focal points go with it."""
        if self.moving is not None and self.moving.leader_shown:
            self.moving.leader_shown = False
            self.moving.snapped = ""
            self.update()

    def stop(self) -> None:
        """The drag or placement is over."""
        if self.moving is not None:
            self.moving = None
            self.update()

    # ------------------------------------------------------------------ drawing

    def update(self) -> None:
        """Mark what is relevant now: while something moves, every target and its own focal
        points; otherwise the focal points of the lens or assembly under the pointer or
        selected."""
        if self.moving is not None:
            own = self.moving.own_planes_now()
            self._draw(self.moving.planes + own, measured=own)
            if not self.moving.snapped:
                self.snap_curve.setData([], [])
                self.snap_tag.hide()
            return
        view = self.view
        state = view.model.state
        index = view.hovered_index if view.hovered_index is not None else view.selected_index
        planes: list[KeyPlane] = []
        if index is not None and index < len(state.elements):
            planes = key_planes.own_focal_planes(state, index)
        self.snap_curve.setData([], [])
        self.snap_tag.hide()
        self._draw(planes, measured=planes)

    def _draw(self, planes: list[KeyPlane], measured: list[KeyPlane]) -> None:
        """Mark the planes, tagging those in ``measured`` with their distance from the glass."""
        self.shown, self.measured = list(planes), list(measured)
        self.place()

    def _mark_ends_mm(self) -> tuple[float, float]:
        """The heights the marks run between: about the middle of the view, so that they show
        wherever it is panned to."""
        y_min, y_max = self.view.shown_y_range
        middle, reach = 0.5 * (y_min + y_max), MARK_HEIGHT_FRACTION * 0.5 * (y_max - y_min)
        return middle - reach, middle + reach

    def place(self) -> None:
        """Put the marks and tags of the planes marked now where they go in the view, without
        working the planes out again."""
        planes, measured = self.shown, self.measured
        z_min, z_max = self.view.getPlotItem().vb.viewRange()[0]
        mark_bottom, mark_top = self._mark_ends_mm()
        z_points, y_points = [], []
        for plane in planes:
            z_points += [plane.z_mm, plane.z_mm, float("nan")]
            y_points += [mark_bottom, mark_top, float("nan")]
        self.curve.setData(z_points, y_points)

        while len(self.tags) < len(planes):
            self.tags.append(self._new_tag())
        rows: list[list[tuple[float, float]]] = []  # (left, right) px of the tags in each row
        for tag, plane in zip(self.tags, sorted(planes, key=lambda each: each.z_mm)):
            text = plane.symbol
            if plane in measured and plane.distance_mm is not None:
                text += f" {abs(plane.distance_mm):.2f} mm"
            # A plane out of view is named at the edge, with an arrow towards it.
            if plane.z_mm > z_max:
                text += " \u2192"
            elif plane.z_mm < z_min:
                text = f"\u2190 {text}"
            tag.setText(text)
            width = tag.boundingRect().width()
            centre = self._to_pixels(min(max(plane.z_mm, z_min), z_max), mark_bottom)
            plot_left = self._to_pixels(z_min, 0.0).x()
            plot_right = self._to_pixels(z_max, 0.0).x()
            left = min(max(centre.x() - width / 2, plot_left), plot_right - width)
            # Under the mark, in the first row where it lies on no other tag.
            row = next(
                (
                    number
                    for number, taken in enumerate(rows)
                    if all(left >= end or left + width <= start for start, end in taken)
                ),
                len(rows),
            )
            if row == len(rows):
                rows.append([])
            rows[row].append((left, left + width))
            tag.setPos(left + width / 2, centre.y() + row * tag.boundingRect().height())
            tag.show()
        for tag in self.tags[len(planes) :]:
            tag.hide()

    def _draw_snap(self, z_mm: float, text: str) -> None:
        self.snap_curve.setData([z_mm, z_mm], list(self.view.shown_y_range))
        self.snap_tag.setText(text)
        above = self._to_pixels(z_mm, self._mark_ends_mm()[1])
        half_width = self.snap_tag.boundingRect().width() / 2
        view_range = self.view.getPlotItem().vb.viewRange()[0]
        left, right = (self._to_pixels(edge, 0.0).x() for edge in view_range)
        centre_x = min(max(above.x(), left + half_width), right - half_width)
        self.snap_tag.setPos(centre_x, above.y() - self.snap_tag.boundingRect().height())
        self.snap_tag.show()

    def _to_pixels(self, z_mm: float, y_mm: float) -> QPointF:
        """A point of the plot in the plot item's pixels, in which the tags are placed."""
        plot_item = self.view.getPlotItem()
        return plot_item.mapFromScene(plot_item.vb.mapViewToScene(QPointF(z_mm, y_mm)))

    def _new_tag(self) -> TagLabel:
        tag = TagLabel("", palette.KEY_PLANE, anchor=(0.5, 0))
        tag.setZValue(95)
        # A child of the plot item, as the name tag is: placed in pixels, never clipped.
        tag.setParentItem(self.view.getPlotItem())
        tag.hide()
        return tag
