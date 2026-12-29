"""The side view drawn folded: where each line of the side view lies in space (#156).

The side view is drawn unfolded: ``z`` is the distance along the light, and the path carries
straight on past each fold mirror. This module takes the same outlines and rays and puts them
where the folded path is in space (``raycrafter.core.fold_path``), so that a design can be
seen as it would sit on the table. It is a drawing to look at; the bench is edited in the
straight view. It is Qt-free and uses numpy only.

Only folds that stay in the plane of the side view (the light turned up or down) can be drawn
this way. ``folded_drawing`` says when a design has others, and the window shows a note then.

Which leg each thing is on follows ``raycrafter.core.scene``, so the 3D view and this drawing
agree: an element is on the leg after the mirrors in front of it in the order of the elements
(never decided by its z); a fold mirror's face is drawn on the leg in front of it (it is the same
seen from both legs), a curved mirror's (unfolded) face on the leg after it; a ray's row k is on
the leg after the mirrors with a lower surface number; the source plane is on the leg after the
mirrors with ``z < source_z``; the image plane and detector are on the last leg.

The drawing's coordinates are those of space seen from the same side as the straight view:
horizontal is the space Z (the first leg's z, to the right) and vertical is the space Y (up).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raycrafter.core import fold_path
from raycrafter.core.analysis import RayPaths
from raycrafter.core.apertures import DEFAULT_OPEN_DIAMETER_MM
from raycrafter.core.back_aperture import has_no_size
from raycrafter.core.cage_cube_drawing import folded_section_cut, section_cut
from raycrafter.core.detector_parts import housing_lines
from raycrafter.core.element_drawing import (
    BoxStamp,
    ObstructionLines,
    aperture_blade_mm,
    aperture_radius_mm,
    element_stamp,
    lens_outline,
    mirror_outline_mm,
    mirror_swing_outlines_mm,
    obstruction_lines_mm,
)
from raycrafter.core.fold_mirrors import face_axes, hole_radius_mm
from raycrafter.core.image_surface import image_profile
from raycrafter.core.plot_geometry import NO_SIZE_PLANE_HALF_HEIGHT_MM
from raycrafter.core.return_pass import layout, return_of
from raycrafter.core.scene import MINIMUM_PLANE_RADIUS_MM, rays_in_space
from raycrafter.core.state import (
    AXIS_START_Z,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
)

# A pair of arrays: horizontal and vertical positions (mm) of a polyline in the drawing.
Polyline = tuple[np.ndarray, np.ndarray]

# How far past the rays the image plane is drawn, and the most it may be widened for them,
# as a factor of the tallest lens (as in the 3D view).
IMAGE_PLANE_ROOM = 1.1
IMAGE_PLANE_MAX_FACTOR = 3.0


@dataclass
class ElementDrawing:
    """One element (lens, aperture or fold mirror) as the folded view draws it.

    Attributes
    ----------
    index : int
        Its index in ``OpticalState.elements``, so the view can give it the side view's colour.
    kind : str
        "lens", "paraxial", "aperture", "no size" (a back aperture with no size, drawn as a
        dashed plane), "mirror", "obstruction" (#374) or "cube" (a cage cube's cut, #450:
        its bodies are metal, filled even-odd).
    bodies : list of Polyline
        Closed shapes to fill as glass (lenses with glass only).
    lines : list of Polyline
        Lines to draw: surfaces and edges, blades, a paraxial lens's line, a mirror's face or
        an obstruction's body.
    thin_lines : list of Polyline
        Lines to draw thin: an obstruction's vanes; a scanning mirror's face turned to the
        ends of its scan, drawn faint (``element_drawing.mirror_swing_outlines_mm``).
    blades : list of Polyline
        The blades about an opening inside a lens (``LensOutline.blades``).
    stamp : BoxStamp or None
        For a black box drawn square to the page (not turned by a mirror before it), the name
        to stamp across it, in the drawing's coordinates; None otherwise.
    """

    index: int
    kind: str
    bodies: list[Polyline] = field(default_factory=list)
    lines: list[Polyline] = field(default_factory=list)
    stamp: BoxStamp | None = None
    thin_lines: list[Polyline] = field(default_factory=list)
    blades: list[Polyline] = field(default_factory=list)
    back: tuple[float, float] | None = None


@dataclass
class FoldedDrawing:
    """Everything the folded side view draws, in the drawing's coordinates (mm).

    Attributes
    ----------
    in_side_plane : bool
        False if a fold turns the light out of the plane of the side view. Nothing else is
        filled in then: such a design cannot be drawn in this plane.
    elements : list of ElementDrawing
        In the order of the elements.
    rays : list of list of Polyline
        Per field, each ray's polyline; a ray stops where it is blocked.
    axis : Polyline
        The optical axis, bending at each mirror.
    source : list of Polyline
        The source plane; empty where the straight view draws no
        plane either (a beam's source plane on the first lens).
    image : Polyline or None
        The image surface.
    detector : Polyline or None
        The detector's bar, on the image surface.
    housing : list of Polyline
        The housing of a named detector (``detector_parts``), above and below the axis.
    return_mirror : int or None
        The index of the mirror that sends the light back (#588), None without a return pass.
    """

    in_side_plane: bool
    elements: list[ElementDrawing] = field(default_factory=list)
    rays: list[list[Polyline]] = field(default_factory=list)
    axis: Polyline | None = None
    source: list[Polyline] = field(default_factory=list)
    image: Polyline | None = None
    detector: Polyline | None = None
    housing: list[Polyline] = field(default_factory=list)
    return_mirror: int | None = None


def folded_drawing(
    state: OpticalState,
    field_paths: list[RayPaths],
    aperture_open_diameters_mm: dict[int, float] | None = None,
    straight: bool = False,
) -> FoldedDrawing:
    """The folded side view of a design.

    Parameters
    ----------
    state : OpticalState
        The bench.
    field_paths : list of RayPaths
        The side view's rays of each field (``FastTrace.paths``), in path coordinates.
    aperture_open_diameters_mm : dict of int to float, optional
        ``FastTrace.aperture_open_diameters_mm``: the size each open aperture is drawn with.
    straight : bool
        True to draw the path unfolded, as the straight side view does: every leg along one line.

    Returns
    -------
    FoldedDrawing
        With ``in_side_plane`` False, and nothing drawn, if a fold leaves the side view's plane.
    """
    if not straight and not fold_path.is_in_side_plane(state):
        return FoldedDrawing(in_side_plane=False)
    legs_list = fold_path.legs(state)
    if straight:  # every leg lies on the first, which is the path itself
        legs_list = [legs_list[0]] * len(legs_list)
    last_leg = len(legs_list) - 1
    open_diameters_mm = aperture_open_diameters_mm or {}

    elements = []
    mirrors_before = 0
    for index, element in enumerate(state.elements):
        if return_of(state, index) is not None:  # a part met again (#588) is one part: drawn once
            mirrors_before += fold_path.folds_path(element)
            continue
        if isinstance(element, PlacedCubeSection):
            # Folded, the real cut, not unfolded; drawn once on the front section (#450).
            cut = section_cut(element) if straight else folded_section_cut(element)
            drawn = ElementDrawing(
                index,
                "cube",
                bodies=[] if cut is None else [(ring[:, 0], ring[:, 1]) for ring in cut.rings],
                lines=[] if cut is None else [(edge[:, 0], edge[:, 1]) for edge in cut.edges],
            )
        elif isinstance(element, PlacedObstruction):
            lines = obstruction_lines_mm(state, element)
            if fold_path.is_mirror_shadow(state, element):  # the mirror itself is drawn there
                lines = ObstructionLines(body=None, vanes=None)
            drawn = ElementDrawing(
                index,
                "obstruction",
                lines=[] if lines.body is None else [lines.body],
                thin_lines=[] if lines.vanes is None else [lines.vanes],
            )
        else:
            hole_mm = hole_radius_mm(state, element) if isinstance(element, PlacedMirror) else 0.0
            drawn = _element_drawing(index, element, open_diameters_mm.get(index), hole_mm)
        straight_body = drawn.bodies[0] if drawn.bodies else None
        # A curved mirror's outline is its face as the unfolded path sees it (the mirror image
        # of the real face), so it is the real face put on the leg after the mirror.
        leg = mirrors_before + (isinstance(element, PlacedMirror) and element.is_curved)
        drawn.bodies = [_placed(legs_list, piece, leg) for piece in drawn.bodies]
        drawn.lines = [_placed(legs_list, piece, leg) for piece in drawn.lines]
        drawn.thin_lines = [_placed(legs_list, piece, leg) for piece in drawn.thin_lines]
        drawn.blades = [_placed(legs_list, piece, leg) for piece in drawn.blades]
        if drawn.stamp is not None and straight_body is not None:
            drawn.stamp = _stamp_in_drawing(drawn.stamp, drawn.bodies[0], straight_body)
        if isinstance(element, PlacedMirror) and not straight:
            drawn.back = _back_of_mirror(legs_list, mirrors_before, element)
        elements.append(drawn)
        mirrors_before += fold_path.folds_path(element)

    rays = [
        _ray_polylines(paths if straight else rays_in_space(state, legs_list, paths))
        for paths in field_paths
    ]

    axis_end_z = max(state.image_z, state.last_back_z())
    axis_z = [AXIS_START_Z, *(fold.z for fold in fold_path.folds(state)), axis_end_z]
    axis_legs = np.minimum(np.arange(len(axis_z)), last_leg)  # a mirror's point is on both legs
    axis_x, axis_y, axis_space_z = fold_path.to_space(
        legs_list, 0.0, 0.0, np.array(axis_z, dtype=float), leg=axis_legs
    )

    plane_half_height_mm = max(
        max((lens.outside_semi_diameter_mm for lens in state.lenses), default=0.0),
        MINIMUM_PLANE_RADIUS_MM,
    )
    source_leg = sum(fold.z < state.source_z for fold in fold_path.folds(state))
    source = []
    if state.has_finite_object or not (
        state.focusing_elements and state.source_z == state.first_lens_z()
    ):
        plane = (np.full(2, state.source_z), np.array([-1.0, 1.0]) * plane_half_height_mm)
        source = [_placed(legs_list, plane, source_leg)]

    image = _placed(
        legs_list, image_profile(state, _image_half_height_mm(state, field_paths)), last_leg
    )
    detector = None
    if state.detector is not None:
        detector = _placed(legs_list, image_profile(state, state.detector.half_height_mm), last_leg)

    return FoldedDrawing(
        in_side_plane=True,
        elements=elements,
        rays=rays,
        axis=(axis_space_z, axis_y),
        source=source,
        image=image,
        detector=detector,
        housing=[_placed(legs_list, line, last_leg) for line in housing_lines(state)],
        return_mirror=None if (places := layout(state)) is None else places.mirror,
    )


def _back_of_mirror(
    legs_list: list[fold_path.Leg], mirror_number: int, mirror: PlacedMirror
) -> tuple[float, float]:
    """The direction in the drawing from a mirror's face to its back. The face turns the light
    from one leg's direction into the next one's, so its back lies along their difference; a tilted mirror's
    (``PlacedMirror.tilt_deg``), which leaves the legs alone, is behind its own face."""
    before, after = legs_list[mirror_number], legs_list[mirror_number + 1]
    back = before.frame[:, 2] - after.frame[:, 2]
    if mirror.is_tilted:
        back = before.frame @ face_axes(mirror)[:, 2]
    _x, up, along = back
    length = float(np.hypot(along, up))
    return float(along / length), float(up / length)


def _element_drawing(
    index: int,
    element: PlacedLens | PlacedAperture | PlacedMirror,
    open_diameter_mm: float | None,
    hole_mm: float = 0.0,
) -> ElementDrawing:
    """An element's outlines in path coordinates (z, y), as the straight side view draws it."""
    if isinstance(element, PlacedMirror):
        return ElementDrawing(
            index,
            "mirror",
            lines=[mirror_outline_mm(element, hole_mm)],
            thin_lines=mirror_swing_outlines_mm(element),
        )
    if isinstance(element, PlacedAperture):
        if has_no_size(element):
            reach = NO_SIZE_PLANE_HALF_HEIGHT_MM
            plane = (np.full(2, element.z), np.array([-reach, reach]))
            return ElementDrawing(index, "no size", lines=[plane])
        # As the straight view: an open aperture no ray reaches is drawn at a default size.
        diameter_mm = DEFAULT_OPEN_DIAMETER_MM if open_diameter_mm is None else open_diameter_mm
        inner, outer = aperture_blade_mm(aperture_radius_mm(element, diameter_mm))
        blades = [
            (np.full(2, element.z), np.array([inner, outer])),
            (np.full(2, element.z), np.array([-inner, -outer])),
        ]
        return ElementDrawing(index, "aperture", lines=blades)
    if element.is_ideal_thin_lens:
        half_height = element.semi_aperture
        line = (np.full(2, element.z), np.array([-half_height, half_height]))
        return ElementDrawing(index, "paraxial", lines=[line])
    shapes = lens_outline(element)
    return ElementDrawing(
        index,
        "lens",
        bodies=shapes.bodies,
        lines=shapes.lines,
        blades=shapes.blades,
        stamp=element_stamp(element),
        thin_lines=shapes.faint_lines,  # a tilted plate's far rims (#425)
    )


def _stamp_in_drawing(stamp: BoxStamp, body: Polyline, straight_body: Polyline) -> BoxStamp | None:
    """A black box's stamp moved to where its body is drawn, or None if a mirror before it
    turned the body (``straight_body`` is it as the straight view draws it), so that it is not
    square to the page (the name is stamped across, not along, the box)."""
    horizontal, vertical = body
    low_h, high_h = float(horizontal.min()), float(horizontal.max())
    low_v, high_v = float(vertical.min()), float(vertical.max())
    # Square to the page: the body spans what it did in the straight view, or (turned by 90
    # degrees) the other way round. A turn of any other angle would change the span.
    spans = sorted([high_h - low_h, high_v - low_v])
    straight_spans = sorted([np.ptp(straight_body[0]), np.ptp(straight_body[1])])
    aligned = np.allclose(spans, straight_spans, atol=1e-6)
    if not aligned:
        return None
    direction = stamp.focus_direction
    if direction is not None:
        # The turn (and mirroring) that takes the straight view's body to where it is drawn
        straight = np.column_stack(straight_body)
        drawn = np.column_stack(body)
        turn, *_ = np.linalg.lstsq(
            straight - straight.mean(axis=0), drawn - drawn.mean(axis=0), rcond=None
        )
        along_h, along_v = np.round(np.array(direction) @ turn, 6)
        direction = (float(along_h), float(along_v))
    return BoxStamp(
        stamp.text,
        0.5 * (low_h + high_h),
        0.5 * (low_v + high_v),
        high_h - low_h,
        high_v - low_v,
        focus_direction=direction,
    )


def _placed(legs_list: list[fold_path.Leg], piece: Polyline, leg: int) -> Polyline:
    """A (z, y) polyline in the plane of the side view (x = 0) on a leg, put in the drawing."""
    path_z, path_y = piece
    _x, space_y, space_z = fold_path.to_space(legs_list, 0.0, path_y, path_z, leg=leg)
    return space_z, space_y


def _ray_polylines(paths: RayPaths) -> list[Polyline]:
    """Each ray (already in space) as a polyline in the drawing, ending where it is blocked."""
    polylines = []
    for ray_index in range(paths.z.shape[1]):
        horizontal, vertical = paths.z[:, ray_index], paths.y[:, ray_index]
        blocked_from = np.flatnonzero(~(np.isfinite(horizontal) & np.isfinite(vertical)))
        end = blocked_from[0] if blocked_from.size else len(horizontal)
        if end > 1:
            polylines.append((horizontal[:end], vertical[:end]))
    return polylines


def _image_half_height_mm(state: OpticalState, field_paths: list[RayPaths]) -> float:
    """How far either side of the axis the image surface is drawn: as tall as the tallest
    lens, widened to hold the rays that reach it unless they spread far beyond the lenses (as
    in the 3D view)."""
    lens_half_height_mm = max(
        max((lens.outside_semi_diameter_mm for lens in state.lenses), default=0.0),
        MINIMUM_PLANE_RADIUS_MM,
    )
    reach_mm = 0.0
    for paths in field_paths:
        end_heights = np.abs(paths.y[-1])  # NaN for a blocked ray
        if np.isfinite(end_heights).any():
            reach_mm = max(reach_mm, float(np.nanmax(end_heights)))
    return max(
        lens_half_height_mm,
        min(IMAGE_PLANE_ROOM * reach_mm, IMAGE_PLANE_MAX_FACTOR * lens_half_height_mm),
    )
