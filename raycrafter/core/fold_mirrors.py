"""Mirrors on the bench: making them, setting them, and the face in path coordinates.

A mirror (``state.PlacedMirror``) is an element of the bench with no thickness along the light
path. It is flat (a fold mirror, #150) or curved (a sphere, paraboloid or other conic, #373).

The design stays a straight path. A flat fold mirror is traced as a tilted flat surface in air
that blocks rays outside its outline (``optic_builder``), so no reflection is traced and every
distance and result is as it would be without it, but for the light it blocks: what misses the
face, or would meet its back. A curved mirror is traced unfolded too: it reflects each ray at
the real face and then mirrors the ray through its vertex plane (``mirror_optiland``), so every
ray after it is the mirror image of the real reflected ray, with the same optical path.
Where the folded path is in space is worked out apart from the tracing, for drawing and files.

A flat mirror is placed and moved as an aperture is (``state.is_thin_insert``): it may go into
a locked gap or an assembly. It is never the aperture stop or the back aperture, and an
assembly that holds one cannot be turned round. Nothing keeps a tilted face clear of its
neighbours.

A curved mirror is for now at normal incidence only (``incidence_deg`` 0: it sends the light
straight back) and round: a tilted one has different focal lengths in its two sections, which
the paraxial trace (one section) cannot hold (#365). It focuses, so it is placed as a lens is,
and may be the aperture stop (the primary of a telescope), but not the back aperture. The sign
of its radius is defined in ``PlacedMirror`` (positive = concave, converging).

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.state import MirrorScan, MirrorShape, OpticalState, PlacedMirror

# The axis meets the face at (lowest, highest); nearly along the normal, the light would go
# back the way it came, and nearly along the face it would miss it.
INCIDENCE_RANGE_DEG = (5.0, 85.0)
SIZE_RANGE_MM = (0.1, 1000.0)
SIZE_NAMES = ("diameter_mm", "width_mm", "length_mm")
RIM_POINTS = 64  # of a round or elliptical face
PROFILE_POINTS = 41  # along a curved face's profile, for drawing
RADIUS_RANGE_MM = (1.0, 1.0e6)  # of a curved mirror's radius, either sign
CONIC_RANGE = (-1.0e3, 1.0e3)
DEFAULT_CURVED_RADIUS_MM = 200.0  # a new curved mirror's (concave, f = 100 mm)
DEFAULT_FOLD_INCIDENCE_DEG = 45.0  # a mirror made flat again


def check_mirror(mirror: PlacedMirror) -> None:
    """Raise ValueError, with a reason for the user, unless the mirror's settings are valid."""
    if not math.isfinite(mirror.z):
        raise ValueError("A position must be a finite number of mm")
    if mirror.is_curved:
        if mirror.scan is not None:
            raise ValueError("A scanning mirror is flat: stop its scan to make it curved")
        _check_curved(mirror)
    else:
        lowest, highest = INCIDENCE_RANGE_DEG
        if not lowest <= mirror.incidence_deg <= highest:  # also refuses NaN
            raise ValueError(
                f"A fold mirror's angle of incidence must be from {lowest:g} to {highest:g} "
                f"degrees, not {mirror.incidence_deg!r}"
            )
        if mirror.conic != 0.0:
            raise ValueError("A flat mirror has no conic constant: give it a radius first")
    if not math.isfinite(mirror.turn_deg):
        raise ValueError("The direction a mirror turns the light must be a finite angle")
    smallest, largest = SIZE_RANGE_MM
    for name in SIZE_NAMES:
        if not smallest <= getattr(mirror, name) <= largest:
            raise ValueError(
                f"A mirror's {name} must be from {smallest:g} to {largest:g} mm, "
                f"not {getattr(mirror, name)!r}"
            )
    if not mirror.is_curved:
        _check_offset(mirror)


def _check_curved(mirror: PlacedMirror) -> None:
    """Raise ValueError unless a curved mirror's settings are valid (see the module docstring)."""
    assert mirror.radius_mm is not None
    smallest, largest = RADIUS_RANGE_MM
    if not smallest <= abs(mirror.radius_mm) <= largest:  # also refuses NaN
        raise ValueError(
            f"A curved mirror's radius must be from {smallest:g} to {largest:g} mm (either "
            f"sign: + concave, - convex), not {mirror.radius_mm!r}; None makes it flat"
        )
    lowest, highest = CONIC_RANGE
    if not lowest <= mirror.conic <= highest:
        raise ValueError(f"A conic constant must be from {lowest:g} to {highest:g}")
    if mirror.incidence_deg != 0.0:
        raise ValueError(
            "A curved mirror is used at normal incidence for now (incidence_deg 0): a tilted "
            "one needs a paraxial trace in two sections (#365)"
        )
    if mirror.shape != MirrorShape.ROUND:
        raise ValueError("A curved mirror is round for now")
    if mirror.offset_mm != 0.0:
        raise ValueError("A curved mirror is centred on the axis: its offset must be 0")
    if not math.isfinite(face_sag_mm(mirror, 0.5 * mirror.diameter_mm)):
        raise ValueError(
            f"A conic of radius {mirror.radius_mm:g} mm and conic constant {mirror.conic:g} "
            f"does not reach a diameter of {mirror.diameter_mm:g} mm"
        )


def _check_offset(mirror: PlacedMirror) -> None:
    """Raise ValueError unless a flat mirror's offset is allowed: finite, 0 for a scanning
    mirror, and small enough that the axis still meets the face."""
    if not math.isfinite(mirror.offset_mm):
        raise ValueError("A mirror's offset must be a finite number of mm")
    if mirror.offset_mm != 0.0 and mirror.scan is not None:
        raise ValueError("A scanning mirror is centred on the axis: its offset must be 0")
    if mirror.offset_mm != 0.0 and abs(mirror.offset_mm) >= mirror.half_length_mm:
        raise ValueError(
            f"A mirror's offset must be less than half its length along the tilt "
            f"({mirror.half_length_mm:g} mm), so that the axis still meets its face, "
            f"not {mirror.offset_mm:g} mm"
        )


def make_mirror(z: float, **settings: Any) -> PlacedMirror:
    """A mirror at ``z`` (mm), not yet on the bench: a fold mirror, or a curved one if a
    ``radius_mm`` is given.

    Parameters
    ----------
    z : float
        Where the axis meets its face (its vertex).
    **settings
        Any of ``incidence_deg``, ``turn_deg``, ``shape`` (a ``MirrorShape`` or its value),
        ``diameter_mm``, ``width_mm``, ``length_mm``, ``radius_mm`` (None = flat), ``conic``,
        ``offset_mm`` (a flat mirror off centre on its face) and ``label`` (see
        ``PlacedMirror``). A curved mirror is at incidence 0 and round unless
        told otherwise (which is then refused).

    Raises
    ------
    ValueError
        As ``check_mirror``, or for a shape or setting that does not exist.
    """
    mirror = PlacedMirror(z=float(z))
    if settings.get("radius_mm") is not None:
        settings = {"incidence_deg": 0.0, "shape": MirrorShape.ROUND, **settings}
    _apply(mirror, settings)
    return mirror


def curved_settings(radius_mm: float, conic: float = 0.0) -> dict[str, Any]:
    """The settings (for ``set_mirror``) that make a mirror curved, with this radius (mm, +
    concave) and conic constant: at normal incidence and round, as a curved mirror is for now."""
    return {
        "radius_mm": radius_mm,
        "conic": conic,
        "incidence_deg": 0.0,
        "shape": MirrorShape.ROUND,
        "offset_mm": 0.0,
    }


def flat_settings() -> dict[str, Any]:
    """The settings (for ``set_mirror``) that make a curved mirror a flat fold mirror at
    ``DEFAULT_FOLD_INCIDENCE_DEG``."""
    return {"radius_mm": None, "conic": 0.0, "incidence_deg": DEFAULT_FOLD_INCIDENCE_DEG}


def set_mirror(state: OpticalState, element_index: int, **settings: Any) -> None:
    """Change some settings of a mirror on the bench (as for ``make_mirror``).

    A ``scan`` (a ``MirrorScan``, or None to stop) is set by ``scanners.set_scan``, which
    makes the fields again.

    Giving a flat mirror a radius makes it curved: unless also given, its incidence becomes 0
    and its shape round (``curved_settings``). A radius of None makes a curved mirror flat: its
    conic constant becomes 0 and, unless given, its incidence ``DEFAULT_FOLD_INCIDENCE_DEG``.

    Raises
    ------
    IndexError
        If there is no such element.
    ValueError
        If the element is not a mirror, or as ``make_mirror``. Nothing is changed then.
    """
    if not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    element = state.elements[element_index]
    if not isinstance(element, PlacedMirror):
        raise ValueError(f"Element {element_index} ({element.name}) is not a mirror")
    if "radius_mm" in settings:
        if settings["radius_mm"] is not None and not element.is_curved:
            settings = {
                "incidence_deg": 0.0,
                "shape": MirrorShape.ROUND,
                "offset_mm": 0.0,
                **settings,
            }
        elif settings["radius_mm"] is None and element.is_curved:
            settings = {"incidence_deg": DEFAULT_FOLD_INCIDENCE_DEG, "conic": 0.0, **settings}
    settings = dict(settings)
    scan_given = "scan" in settings
    scan = settings.pop("scan", None)
    if scan_given and scan is None:
        scanners.set_scan(state, element_index, None)  # first, so it may become curved
    _apply(copy.copy(element), settings)  # tried on a copy first
    before = copy.copy(element)
    _apply(element, settings)
    if scan_given and scan is not None:
        try:
            scanners.set_scan(state, element_index, scan)
        except ValueError:
            element.__dict__.update(before.__dict__)
            raise


def mirror_settings(mirror: PlacedMirror) -> dict[str, Any]:
    """The mirror's shape, angles, sizes and curvature (not its name) as keyword arguments for
    ``make_mirror``, e.g. to make another like it."""
    return {
        "shape": mirror.shape,
        "incidence_deg": mirror.incidence_deg,
        "turn_deg": mirror.turn_deg,
        **{name: getattr(mirror, name) for name in SIZE_NAMES},
        "radius_mm": mirror.radius_mm,
        "conic": mirror.conic,
        "offset_mm": mirror.offset_mm,
        "scan": mirror.scan,
    }


def _apply(mirror: PlacedMirror, settings: dict[str, Any]) -> None:
    """Change the mirror's settings and check them."""
    for name, value in settings.items():
        if name == "shape":
            try:
                mirror.shape = MirrorShape(value)
            except ValueError:
                names = ", ".join(shape.value for shape in MirrorShape)
                raise ValueError(f"A mirror's shape is one of {names}, not {value!r}") from None
        elif name == "label":
            mirror.label = "" if value is None else str(value).strip()
        elif name == "radius_mm" and value is None:
            mirror.radius_mm = None
        elif name == "scan":  # a MirrorScan or None (``scanners.set_scan`` sets it on the bench)
            if value is not None and not isinstance(value, MirrorScan):
                raise ValueError(f"A mirror's scan is a MirrorScan or None, not {value!r}")
            mirror.scan = value
        elif name in ("incidence_deg", "turn_deg", "radius_mm", "conic", "offset_mm", *SIZE_NAMES):
            try:
                setattr(mirror, name, float(value))
            except (TypeError, ValueError):
                raise ValueError(f"A mirror's {name} must be a number, not {value!r}") from None
        else:
            raise ValueError(f"A mirror has no setting {name!r}")
    check_mirror(mirror)
    mirror.turn_deg %= 360.0
    if mirror.turn_deg == 360.0:  # as a tiny negative angle rounds to
        mirror.turn_deg = 0.0


def face_axes(mirror: PlacedMirror) -> np.ndarray:
    """The face's own axes in path coordinates, as the columns of a 3x3 matrix: across the
    tilt, along it, and the normal on the side the light goes on to (unfolded).

    The matrix turns the path's axes by ``incidence_deg`` about x and then by
    ``turn_deg`` - 90 degrees about z, as ``optic_builder`` has Optiland do.
    """
    tilt = math.radians(mirror.incidence_deg)
    turn = math.radians(mirror.turn_deg - 90.0)
    about_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(tilt), -math.sin(tilt)],
            [0.0, math.sin(tilt), math.cos(tilt)],
        ]
    )
    about_z = np.array(
        [
            [math.cos(turn), -math.sin(turn), 0.0],
            [math.sin(turn), math.cos(turn), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return about_z @ about_x


def turned_face(mirror: PlacedMirror, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """A scanning mirror's face turned for an optical angle (degrees): the rotation (3x3) of
    path coordinates that turns the face at rest, and the point (mm) it turns about.

    The face turns by half the angle about its own first axis (across the tilt, ``face_axes``),
    through the pivot ``scan.pivot_depth_mm`` behind the face's centre, as
    ``scanner_optiland`` turns it. Turn a point p of the face at rest to
    ``rotation @ (p - pivot) + pivot``.
    """
    axes = face_axes(mirror)
    depth_mm = mirror.scan.pivot_depth_mm if mirror.scan is not None else 0.0
    pivot = np.array([0.0, 0.0, mirror.z]) + depth_mm * axes[:, 2]
    phi = math.radians(0.5 * angle_deg)
    about_across = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(phi), -math.sin(phi)],
            [0.0, math.sin(phi), math.cos(phi)],
        ]
    )
    return axes @ about_across @ axes.T, pivot


def swing_rims(mirror: PlacedMirror) -> list[np.ndarray]:
    """The outline of a scanning mirror's face (``rim_points``) turned to each end of its
    scan, -max then +max: what the drawings show faint to give its swing. Empty for a mirror
    that does not scan, or scans one angle."""
    if mirror.scan is None:
        return []
    angles = scanners.scan_angles(mirror.scan)
    if angles.size < 2:
        return []
    rim = rim_points(mirror)
    rims = []
    for angle_deg in (angles[0], angles[-1]):
        rotation, pivot = turned_face(mirror, float(angle_deg))
        rims.append((rim - pivot) @ rotation.T + pivot)
    return rims


def face_sag_mm(mirror: PlacedMirror, height_mm: float | np.ndarray) -> float | np.ndarray:
    """How far along the unfolded path (mm, + towards +z) a curved mirror's face is from its
    vertex plane at a height from the axis: 0 for a flat mirror, NaN where the conic does not
    reach.

    This is the face as the unfolded path sees it, the mirror image of the real face through the
    vertex plane, and the surface the traced rays are recorded on (``mirror_optiland``): a
    concave mirror (+ radius) curves towards +z, its centre of curvature at ``z + radius_mm``.
    """
    if mirror.radius_mm is None:
        return 0.0 * np.asarray(height_mm, dtype=float)
    curvature = 1.0 / mirror.radius_mm
    squared = np.asarray(height_mm, dtype=float) ** 2
    with np.errstate(invalid="ignore"):
        root = np.sqrt(1.0 - (1.0 + mirror.conic) * curvature**2 * squared)
    return curvature * squared / (1.0 + root)


def face_profile_mm(mirror: PlacedMirror) -> tuple[np.ndarray, np.ndarray]:
    """The z and y (mm) of a curved mirror's face in the y-z plane of the unfolded path (see
    ``face_sag_mm``), from the bottom of its rim to the top."""
    heights = np.linspace(-0.5, 0.5, PROFILE_POINTS) * mirror.diameter_mm
    return mirror.z + face_sag_mm(mirror, heights), heights


def rim_points(mirror: PlacedMirror) -> np.ndarray:
    """The outline of the face in path coordinates (mm): n x 3 points, closed. A curved
    mirror's rim is at its sag behind the vertex plane (``face_sag_mm``); an offset face's
    centre is ``offset_mm`` back along the tilt (``PlacedMirror.offset_mm``)."""
    if mirror.shape == MirrorShape.RECTANGLE:
        across = np.array([-1.0, 1.0, 1.0, -1.0, -1.0])
        along = np.array([-1.0, -1.0, 1.0, 1.0, -1.0])
    else:
        angle = np.linspace(0.0, 2.0 * np.pi, RIM_POINTS + 1)
        across, along = np.cos(angle), np.sin(angle)
    on_face = np.column_stack(
        [
            across * mirror.half_width_mm,
            along * mirror.half_length_mm - mirror.offset_mm,
            np.zeros_like(across),
        ]
    )
    rim_sag_mm = float(face_sag_mm(mirror, mirror.half_width_mm)) if mirror.is_curved else 0.0
    return on_face @ face_axes(mirror).T + np.array([0.0, 0.0, mirror.z + rim_sag_mm])
