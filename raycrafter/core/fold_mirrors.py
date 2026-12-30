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

A flat mirror may also be at normal incidence (``incidence_deg`` exactly 0, #421): it sends
the light straight back, as a curved mirror does, and is the flat secondary of a
Schmidt-Cassegrain. It is then round, centred and does not scan, and ``turn_deg`` has no
effect. Traced unfolded it is a flat surface that blocks what misses its rim. It may be tilted by
up to 5 degrees (``tilt_deg``, #588): the light then turns by twice the tilt while the axis, and the
lenses along it, stay where they are. A fold mirror takes the axis with it.

A flat mirror is placed and moved as an aperture is (``state.is_thin_insert``): it may go into
a locked gap or an assembly. It is never the aperture stop or the back aperture, and an
assembly that holds one cannot be turned round. Nothing keeps a tilted face clear of its
neighbours.

A curved mirror is for now at normal incidence only (``incidence_deg`` 0: it sends the light
straight back): a tilted one has different focal lengths in its two sections, which the
paraxial trace (one section) cannot hold (#365). It is round: rectangular curved mirrors are
not offered (Rob, #442). It focuses, so it is placed as a lens is,
with its face kept clear of its neighbours (``gaps.facing_surface``, #384), and may be the
aperture stop (the primary of a telescope), but not the back aperture (Rob, #385: it never
needs to be). It is coated on one side and never turned round (#383); the gaps either side of it hold
one medium (``media``, #382; flat ones too, #432). The sign of its radius is defined in ``PlacedMirror`` (positive =
concave, converging).

An off-axis parabola (#376, ``off_axis_deg`` > 0; its geometry is ``off_axis_parabola``) is a
curved mirror that is concave, round and has conic -1. It turns the path by its off-axis angle,
so its ``incidence_deg`` is always half that angle (these rules keep it so); its focal length
about the path's axis is the same in both sections, so the paraxial trace holds it.

It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from raycrafter.core import mirror_outline, off_axis_parabola, scanners, stop
from raycrafter.core.off_axis_parabola import OFF_AXIS_RANGE_DEG
from raycrafter.core.state import (
    MirrorScan,
    MirrorShape,
    OapPart,
    ObstructionShape,
    OpticalState,
    PlacedMirror,
    PlacedObstruction,
)

# A tilted flat mirror's angle of incidence (lowest, highest): the axis meets the face at that
# angle to the normal; nearly along the normal, the tilt is too small to tell from none, and
# nearly along the face the light would miss it. A flat mirror may also be at exactly 0 (#421).
INCIDENCE_RANGE_DEG = (5.0, 85.0)
# The tilt of a flat mirror at normal incidence. The trace is exact at any tilt; past a few degrees
# the light misses the lenses it goes back through, and the rim reaches far towards them.
TILT_RANGE_DEG = (0.0, 5.0)
SIZE_RANGE_MM = (0.1, 3000.0)  # up to the Hubble's 2.4 m primary (#422)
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
        if mirror.incidence_deg != 0.0 and not lowest <= mirror.incidence_deg <= highest:
            raise ValueError(  # also refuses NaN
                f"A flat mirror's angle of incidence must be 0 (normal incidence: the light "
                f"goes straight back) or from {lowest:g} to {highest:g} degrees, "
                f"not {mirror.incidence_deg!r}"
            )
        if mirror.is_normal_incidence:
            _check_normal_incidence(mirror)
        if mirror.conic != 0.0:
            raise ValueError("A flat mirror has no conic constant: give it a radius first")
        if mirror.off_axis_deg != 0.0 or mirror.collimates:
            raise ValueError("A flat mirror is not off axis: give it a radius first")
    _check_tilt(mirror)
    if not math.isfinite(mirror.turn_deg):
        raise ValueError("The direction a mirror turns the light must be a finite angle")
    smallest, largest = SIZE_RANGE_MM
    for name in SIZE_NAMES:
        if not smallest <= getattr(mirror, name) <= largest:
            raise ValueError(
                f"A mirror's {name} must be from {smallest:g} to {largest:g} mm, "
                f"not {getattr(mirror, name)!r}"
            )
    _check_outline(mirror)
    if not mirror.is_curved:
        _check_offset(mirror)


def _check_outline(mirror: PlacedMirror) -> None:
    """Raise ValueError unless a polygon mirror has a convex outline (``mirror_outline``) and
    no other mirror has one. Only a flat mirror may be a polygon."""
    if mirror.shape != MirrorShape.POLYGON:
        if mirror.outline_mm is not None:
            raise ValueError("Only a polygon mirror has an outline: its shape must be polygon")
        return
    if mirror.outline_mm is None:
        raise ValueError("A polygon mirror needs its outline (outline_mm: a list of (u, v) mm)")
    mirror_outline.check_polygon(mirror.outline_mm)
    if mirror.is_curved:
        raise ValueError("A curved mirror is round: other outlines are not offered")


def _check_normal_incidence(mirror: PlacedMirror) -> None:
    """Raise ValueError unless a flat mirror at normal incidence is round, centred and still
    (see the module docstring)."""
    if mirror.shape != MirrorShape.ROUND:
        raise ValueError(
            "A flat mirror at normal incidence is round: an ellipse or a rectangle needs a tilt"
        )
    if mirror.offset_mm != 0.0:
        raise ValueError("A flat mirror at normal incidence is centred: its offset must be 0")
    if mirror.scan is not None:
        raise ValueError("A scanning mirror is tilted: its angle of incidence cannot be 0")


def _check_tilt(mirror: PlacedMirror) -> None:
    """Raise ValueError unless the mirror's ``tilt_deg`` is one it may have."""
    lowest, highest = TILT_RANGE_DEG
    if not lowest <= mirror.tilt_deg <= highest:  # also refuses NaN
        raise ValueError(
            f"A mirror's tilt must be from {lowest:g} to {highest:g} degrees (turn_deg says "
            f"which way), not {mirror.tilt_deg!r}"
        )
    if mirror.is_tilted and not mirror.is_normal_incidence:
        raise ValueError(
            "Only a flat mirror at incidence 0 has a tilt (tilt_deg): a fold mirror has its angle "
            "of incidence, and a curved mirror is square to the axis"
        )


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
    if mirror.off_axis_deg != 0.0:
        _check_off_axis(mirror)
        return
    if mirror.collimates:
        raise ValueError("Only an off-axis parabola collimates: give it an off-axis angle")
    if mirror.incidence_deg != 0.0:
        raise ValueError(
            "A curved mirror is used at normal incidence for now (incidence_deg 0): a tilted "
            "one needs a paraxial trace in two sections (#365)"
        )
    if mirror.shape != MirrorShape.ROUND:
        raise ValueError("A curved mirror is round: other outlines are not offered")
    if mirror.offset_mm != 0.0:
        raise ValueError("A curved mirror is centred on the axis: its offset must be 0")
    if not math.isfinite(face_sag_mm(mirror, 0.5 * mirror.diameter_mm)):  # on axis only
        raise ValueError(
            f"A conic of radius {mirror.radius_mm:g} mm and conic constant {mirror.conic:g} "
            f"does not reach a diameter of {mirror.diameter_mm:g} mm"
        )


def _check_off_axis(mirror: PlacedMirror) -> None:
    """Raise ValueError unless an off-axis parabola's settings are valid (module docstring)."""
    assert mirror.radius_mm is not None
    lowest, highest = OFF_AXIS_RANGE_DEG
    if not lowest <= mirror.off_axis_deg <= highest:  # also refuses NaN
        raise ValueError(
            f"An off-axis parabola's off-axis angle must be from {lowest:g} to {highest:g} "
            f"degrees (0 for a mirror on axis), not {mirror.off_axis_deg!r}"
        )
    if mirror.conic != -1.0:
        raise ValueError("An off-axis mirror is a parabola: its conic constant must be -1")
    if mirror.radius_mm <= 0.0:
        raise ValueError("An off-axis parabola is concave: its radius must be positive")
    if abs(mirror.incidence_deg - 0.5 * mirror.off_axis_deg) > 1e-9:
        raise ValueError(
            "An off-axis parabola's angle of incidence is half its off-axis angle "
            f"({0.5 * mirror.off_axis_deg:g} degrees), not {mirror.incidence_deg:g}"
        )
    if mirror.shape != MirrorShape.ROUND:
        raise ValueError("An off-axis parabola is round")
    if mirror.offset_mm != 0.0:
        raise ValueError("An off-axis parabola is centred on the axis: its offset must be 0")


def off_axis_settings(
    reflected_focal_length_mm: float, off_axis_deg: float, collimates: bool = False
) -> dict[str, Any]:
    """The settings (for ``set_mirror`` or ``make_mirror``) of an off-axis parabola of this
    reflected focal length (mm) and off-axis angle (degrees): concave, conic -1, round, at
    half the angle's incidence."""
    parent_mm = off_axis_parabola.parent_focal_length_mm(reflected_focal_length_mm, off_axis_deg)
    return {
        "radius_mm": 2.0 * parent_mm,
        "conic": -1.0,
        "off_axis_deg": off_axis_deg,
        "collimates": collimates,
        "incidence_deg": 0.5 * off_axis_deg,
        "shape": MirrorShape.ROUND,
        "offset_mm": 0.0,
    }


def _with_off_axis_rules(mirror: PlacedMirror, settings: dict[str, Any]) -> dict[str, Any]:
    """The settings with what goes with an off-axis angle or a reflected focal length added
    (``set_mirror``'s docstring), for this mirror as it is now."""
    settings = dict(settings)
    angle_deg = settings.get("off_axis_deg", mirror.off_axis_deg if mirror.is_curved else 0.0)
    try:
        angle_deg = float(angle_deg)
    except (TypeError, ValueError):
        raise ValueError(f"A mirror's off_axis_deg must be a number, not {angle_deg!r}") from None
    if "reflected_focal_length_mm" in settings:
        reflected = settings.pop("reflected_focal_length_mm")
        try:
            reflected = float(reflected)
        except (TypeError, ValueError):
            raise ValueError(
                f"A reflected focal length must be a number of mm, not {reflected!r}"
            ) from None
        settings["radius_mm"] = reflected * (1.0 + math.cos(math.radians(angle_deg)))
    if "off_axis_deg" in settings or (mirror.is_off_axis and settings.get("radius_mm", 0)):
        if angle_deg != 0.0:
            settings.setdefault("radius_mm", mirror.radius_mm or DEFAULT_CURVED_RADIUS_MM)
            settings.update(
                conic=-1.0, incidence_deg=0.5 * angle_deg, shape=MirrorShape.ROUND, offset_mm=0.0
            )
        elif mirror.is_off_axis:  # back on axis: a parabolic mirror at normal incidence
            settings.update(incidence_deg=0.0, collimates=False)
    return settings


def _check_offset(mirror: PlacedMirror) -> None:
    """Raise ValueError unless a flat mirror's offset is allowed: finite, 0 for a scanning
    mirror, and small enough that the axis still meets the face."""
    if not math.isfinite(mirror.offset_mm):
        raise ValueError("A mirror's offset must be a finite number of mm")
    if mirror.offset_mm != 0.0 and mirror.shape == MirrorShape.POLYGON:
        raise ValueError("A polygon mirror's outline is placed by its own vertices: no offset")
    if mirror.offset_mm != 0.0 and mirror.scan is not None:
        raise ValueError("A scanning mirror is centred on the axis: its offset must be 0")
    if mirror.offset_mm != 0.0 and abs(mirror.offset_mm) >= mirror.half_length_mm:
        raise ValueError(
            f"A mirror's offset must be less than half its length along the tilt "
            f"({mirror.half_length_mm:g} mm), so that the axis still meets its face, "
            f"not {mirror.offset_mm:g} mm"
        )


def _is_zero(value: Any) -> bool:
    """True if ``value`` is a number equal to 0 (anything else, even a bad one, is not)."""
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def make_mirror(z: float, **settings: Any) -> PlacedMirror:
    """A mirror at ``z`` (mm), not yet on the bench: a fold mirror, or a curved one if a
    ``radius_mm`` is given.

    Parameters
    ----------
    z : float
        Where the axis meets its face (its vertex).
    **settings
        Any of ``incidence_deg``, ``tilt_deg``, ``turn_deg``, ``shape`` (a ``MirrorShape`` or its value),
        ``diameter_mm``, ``width_mm``, ``length_mm`` (the size of a rectangular or
        ``ellipse_free`` face), ``outline_mm`` (the corners of a ``polygon`` face), ``radius_mm``
        (None = flat), ``conic``,
        ``offset_mm`` (a flat mirror off centre on its face), ``off_axis_deg`` and
        ``collimates`` (an off-axis parabola), ``reflected_focal_length_mm`` (instead of a
        radius) and ``label`` (see ``PlacedMirror``). A curved mirror is at incidence 0 and
        round unless told otherwise (which is then refused); an off-axis parabola is round, of
        conic -1, at half its off-axis angle's incidence.

    Raises
    ------
    ValueError
        As ``check_mirror``, or for a shape or setting that does not exist.
    """
    mirror = PlacedMirror(z=float(z))
    if settings.get("radius_mm") is not None or settings.get("reflected_focal_length_mm"):
        settings = {"incidence_deg": 0.0, "shape": MirrorShape.ROUND, **settings}
    if settings.get("off_axis_deg") or "reflected_focal_length_mm" in settings:
        settings = _with_off_axis_rules(PlacedMirror(z=0.0), settings)
    if settings.get("radius_mm") is None and _is_zero(settings.get("incidence_deg")):
        settings = {"shape": MirrorShape.ROUND, **settings}  # a flat mirror at normal incidence
    _apply(mirror, settings)
    return mirror


def curved_settings(radius_mm: float, conic: float = 0.0) -> dict[str, Any]:
    """The settings (for ``set_mirror``) that make a mirror curved, with this radius (mm, +
    concave) and conic constant: at normal incidence and round, as a curved mirror is."""
    return {
        "radius_mm": radius_mm,
        "conic": conic,
        "incidence_deg": 0.0,
        "shape": MirrorShape.ROUND,
        "offset_mm": 0.0,
        "off_axis_deg": 0.0,
        "collimates": False,
    }


def flat_settings() -> dict[str, Any]:
    """The settings (for ``set_mirror``) that make a curved mirror a flat fold mirror at
    ``DEFAULT_FOLD_INCIDENCE_DEG``."""
    return {
        "radius_mm": None,
        "conic": 0.0,
        "incidence_deg": DEFAULT_FOLD_INCIDENCE_DEG,
        "off_axis_deg": 0.0,
        "collimates": False,
    }


def with_implied_settings(mirror: PlacedMirror, settings: dict[str, Any]) -> dict[str, Any]:
    """The settings with those they bring with them for this mirror: the one rule for a
    mirror on the bench and one still being placed. A flat mirror given an incidence of 0
    becomes round and centred; one made curved, or flat again, as ``set_mirror`` says.
    Settings given explicitly are kept (and may then be refused)."""
    if "radius_mm" in settings:
        if settings["radius_mm"] is not None and not mirror.is_curved:
            settings = {
                "incidence_deg": 0.0,
                "shape": MirrorShape.ROUND,
                "offset_mm": 0.0,
                **settings,
            }
        elif settings["radius_mm"] is None and mirror.is_curved:
            settings = {
                "incidence_deg": DEFAULT_FOLD_INCIDENCE_DEG,
                "conic": 0.0,
                "off_axis_deg": 0.0,
                "collimates": False,
                **settings,
            }
    if settings.get("radius_mm", 0) is not None:
        settings = _with_off_axis_rules(mirror, settings)
    if settings.get("radius_mm", mirror.radius_mm) is None and _is_zero(
        settings.get("incidence_deg")
    ):
        # Made flat at normal incidence: round and centred, unless told otherwise (refused then)
        settings = {"shape": MirrorShape.ROUND, "offset_mm": 0.0, **settings}
    elif mirror.is_tilted and not _is_zero(settings.get("incidence_deg", 0.0)):
        settings = {"tilt_deg": 0.0, **settings}  # made a fold, or curved off axis: no tilt
    if mirror.is_tilted and settings.get("radius_mm") is not None:
        settings = {"tilt_deg": 0.0, **settings}
    return settings


def set_mirror(state: OpticalState, element_index: int, **settings: Any) -> None:
    """Change some settings of a mirror on the bench (as for ``make_mirror``).

    A ``scan`` (a ``MirrorScan``, or None to stop) is set by ``scanners.set_scan``, which
    makes the fields again. A flat mirror given an incidence of 0 becomes round and centred
    unless told otherwise (which is refused); a scanning mirror cannot be set to 0.

    Giving a flat mirror a radius makes it curved: unless also given, its incidence becomes 0
    and its shape round (``curved_settings``). A radius of None makes a curved mirror flat: its
    conic constant becomes 0, it is no longer off axis and, unless given, its incidence is
    ``DEFAULT_FOLD_INCIDENCE_DEG``. A mirror made flat stops being the stop
    (``_drop_refused_roles``).

    A catalogue mirror's geometry is fixed, and so is any off-axis parabola's
    (``_refuse_shape_change``): only its turn, ``collimates``, label and place change, and no
    other mirror may become an off-axis parabola (#481).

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
    _refuse_changes_to_a_scanner_part(state, element, settings)
    settings = dict(with_implied_settings(element, settings))
    scan_given = "scan" in settings
    scan = settings.pop("scan", None)
    trial = copy.copy(element)
    if scan_given and scan is None:
        trial.scan = None  # so that it may become curved
    try:
        _apply(trial, settings)  # tried on a copy first: a refusal changes nothing
    except ValueError:
        if _has_fixed_shape(element) and settings.keys() & _shape_settings(element):
            _refuse_shape_change(element, None)  # its own, clearer reason
        raise
    _refuse_shape_change(element, trial)
    if scan_given and scan is None:
        scanners.set_scan(state, element_index, None)  # before it may become curved
    before = copy.copy(element)
    _apply(element, settings)
    if scan_given and scan is not None:
        try:
            scanners.set_scan(state, element_index, scan)
        except ValueError:
            element.__dict__.update(before.__dict__)
            raise
    _drop_refused_roles(state, element)
    if element.scan is not None and element.scan.part is not None:
        from raycrafter.core import scanner_parts  # here: scanner_parts imports this module

        scanner_parts.resync_parts(state)  # turning the first mirror turns its pair's second


# What a mirror of a catalogue scanner (``MirrorScan.part``) keeps as the part has it: its face,
# which is measured, and that it is flat and scans.
SCANNER_PART_FIXED = (
    "shape",
    "diameter_mm",
    "width_mm",
    "length_mm",
    "outline_mm",
    "radius_mm",
    "conic",
    "offset_mm",
    "off_axis_deg",
    "collimates",
)


def _refuse_changes_to_a_scanner_part(
    state: OpticalState, mirror: PlacedMirror, settings: dict[str, Any]
) -> None:
    """ValueError, with the reason, if the settings would make a mirror of a catalogue scanner
    (``scanner_parts``) curved, resize or reshape it, or stop it scanning. Settings that are
    what the mirror has already are allowed (a window sends them all back). Its angles, its
    scan and its place are the user's."""
    if mirror.scan is None or mirror.scan.part is None:
        return
    part = mirror.scan.part
    if "scan" in settings and settings["scan"] is None:
        raise ValueError(
            f"{mirror.name} is a mirror of the {part.part_number}: it scans whatever its "
            "settings; delete the scanner to take it away"
        )
    if (
        part.mirror_index == 1
        and scanners.pair_partner(state, mirror) is not None  # a lone mirror turns freely
        and "turn_deg" in settings
        and float(settings["turn_deg"]) % 360.0 != mirror.turn_deg
    ):
        raise ValueError(
            f"Turn the {part.part_number} by its first mirror: this one's turn follows it"
        )
    for name in SCANNER_PART_FIXED:
        if name not in settings:
            continue
        given, has = settings[name], getattr(mirror, name)
        if name == "shape":
            given = str(given)
            has = str(has)
        elif name == "outline_mm":
            given = None if given is None else tuple(tuple(pair) for pair in given)
        if given != has:
            raise ValueError(
                f"{mirror.name} is a mirror of the {part.part_number}: its {name.replace('_', ' ')}"
                " is the part's, measured from its drawing, and cannot be changed"
            )


def _has_fixed_shape(mirror: PlacedMirror) -> bool:
    """True for a mirror whose geometry cannot be edited: a catalogue part (``oap_parts``), or
    any off-axis parabola."""
    return mirror.is_off_axis or mirror.oap_part is not None


def _fixed_shape(mirror: PlacedMirror) -> tuple:
    """What makes a mirror of fixed shape the one it is: its face's radius, conic, angle, shape,
    size and offset. These cannot be changed on the bench (``_refuse_shape_change``)."""
    return (
        mirror.radius_mm,
        mirror.conic,
        mirror.off_axis_deg,
        mirror.shape,
        mirror.diameter_mm,
        mirror.offset_mm,
    )


# The settings that would reshape an off-axis parabola. A catalogue mirror on axis has the same,
# but for the incidence: that is how it stands, not its shape (``_shape_settings``).
OFF_AXIS_SHAPE_SETTINGS = frozenset(
    {
        "radius_mm",
        "conic",
        "off_axis_deg",
        "shape",
        "diameter_mm",
        "offset_mm",
        "incidence_deg",
        "reflected_focal_length_mm",
    }
)


def _shape_settings(mirror: PlacedMirror) -> frozenset[str]:
    """The settings that would reshape this mirror of fixed shape."""
    if mirror.is_off_axis:
        return OFF_AXIS_SHAPE_SETTINGS
    return OFF_AXIS_SHAPE_SETTINGS - {"incidence_deg"}


def _refuse_shape_change(before: PlacedMirror, after: PlacedMirror | None) -> None:
    """ValueError if a change would reshape a mirror of fixed shape, or make another mirror an
    off-axis parabola.

    A catalogue mirror (``oap_parts``) has its part's geometry, and an off-axis parabola is a
    catalogue part or one read from a file (#481, #534; Rob 261221: real systems are built from
    real parts). Its turn, which way round it is (``collimates``), its name and its place may
    change. ``after`` is None for a change already refused, to say why.
    """
    if after is not None:
        if not _has_fixed_shape(before) and not after.is_off_axis:
            return
        if _has_fixed_shape(before) and _fixed_shape(before) == _fixed_shape(after):
            return
    if before.is_off_axis:
        if before.oap_part is not None:
            who = f"{before.oap_part.vendor} {before.oap_part.part_number} is a catalogue part"
        else:
            who = f"{before.name} is an off-axis parabola, whose shape is fixed"
        raise ValueError(f"{who}: only its turn, which way round and name can change")
    if before.oap_part is not None:
        raise ValueError(
            f"{before.oap_part.vendor} {before.oap_part.part_number} is a catalogue part: its "
            "shape and size cannot change"
        )
    raise ValueError(
        "A mirror cannot be made an off-axis parabola: place one from the lens catalogue "
        "(an off-axis parabola is a catalogue part)"
    )


def _drop_refused_roles(state: OpticalState, mirror: PlacedMirror) -> None:
    """Take from a mirror the role its new settings refuse (#385): made flat, it is no longer
    the stop (and the fields stop filling one, ``stop.set_stop``)."""
    if mirror.is_stop and not mirror.is_curved:
        stop.set_stop(state, None)


def mirror_settings(mirror: PlacedMirror) -> dict[str, Any]:
    """The mirror's shape, angles, sizes and curvature (not its name) as keyword arguments for
    ``make_mirror``, e.g. to make another like it."""
    return {
        "shape": mirror.shape,
        "incidence_deg": mirror.incidence_deg,
        "tilt_deg": mirror.tilt_deg,
        "turn_deg": mirror.turn_deg,
        **{name: getattr(mirror, name) for name in SIZE_NAMES},
        "radius_mm": mirror.radius_mm,
        "conic": mirror.conic,
        "offset_mm": mirror.offset_mm,
        "scan": mirror.scan,
        "outline_mm": mirror.outline_mm,
        "off_axis_deg": mirror.off_axis_deg,
        "collimates": mirror.collimates,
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
        elif name == "outline_mm":  # the corners of a polygon face (``mirror_outline``)
            mirror.outline_mm = None if value is None else mirror_outline.check_polygon(value)
        elif name == "radius_mm" and value is None:
            mirror.radius_mm = None
        elif name == "scan":  # a MirrorScan or None (``scanners.set_scan`` sets it on the bench)
            if value is not None and not isinstance(value, MirrorScan):
                raise ValueError(f"A mirror's scan is a MirrorScan or None, not {value!r}")
            mirror.scan = value
        elif name == "oap_part":  # an ``OapPart`` or None (``oap_parts`` sets it)
            if value is not None and not isinstance(value, OapPart):
                raise ValueError(f"A mirror's oap_part is an OapPart or None, not {value!r}")
            mirror.oap_part = value
        elif name == "collimates":
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"A mirror's collimates is True or False, not {value!r}")
            mirror.collimates = bool(value)
        elif name in (
            "incidence_deg",
            "tilt_deg",
            "turn_deg",
            "radius_mm",
            "conic",
            "offset_mm",
            "off_axis_deg",
            *SIZE_NAMES,
        ):
            try:
                setattr(mirror, name, float(value))
            except (TypeError, ValueError):
                raise ValueError(f"A mirror's {name} must be a number, not {value!r}") from None
        else:
            raise ValueError(f"A mirror has no setting {name!r}")
    if mirror.shape != MirrorShape.POLYGON and "outline_mm" not in settings:
        mirror.outline_mm = None  # a polygon made another shape forgets its corners
    check_mirror(mirror)
    mirror.turn_deg %= 360.0
    if mirror.turn_deg == 360.0:  # as a tiny negative angle rounds to
        mirror.turn_deg = 0.0


def face_axes(mirror: PlacedMirror) -> np.ndarray:
    """The face's own axes in path coordinates, as the columns of a 3x3 matrix: across the
    tilt, along it, and the normal on the side the light goes on to (unfolded).

    The matrix turns the path's axes by ``face_angle_deg`` about x and then by
    ``turn_deg`` - 90 degrees about z, as ``optic_builder`` has Optiland do.
    """
    tilt = math.radians(mirror.face_angle_deg)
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


HOLE_REACH_MM = 1.0  # an obstruction this close in front of a face (beyond its sag) is a hole


def is_mirror_hole(state: OpticalState, obstruction: PlacedObstruction) -> bool:
    """True if this obstruction is a hole in a mirror (``hole_radius_mm``): the drawings leave
    it out and leave the mirror open there instead."""
    return any(
        _is_hole_in(element, obstruction)
        for element in state.elements
        if isinstance(element, PlacedMirror)
    )


def hole_radius_mm(state: OpticalState, mirror: PlacedMirror) -> float:
    """The radius (mm) of the mirror's central hole, 0 if it has none.

    A hole is traced as an opaque disc on the face, so it is any obstruction that acts as one:
    round, centred, without vanes, narrower than the mirror and just in front of it (no
    further than the face's sag and ``HOLE_REACH_MM``). Only for a mirror at normal incidence.
    """
    return max(
        (
            0.5 * element.diameter_mm
            for element in state.elements
            if isinstance(element, PlacedObstruction) and _is_hole_in(mirror, element)
        ),
        default=0.0,
    )


def _is_hole_in(mirror: PlacedMirror, obstruction: PlacedObstruction) -> bool:
    """True if the obstruction is a hole in this mirror (``hole_radius_mm``)."""
    if mirror.is_off_axis or not (mirror.is_curved or mirror.is_normal_incidence):
        return False
    if obstruction.shape != ObstructionShape.ROUND or obstruction.has_vanes:
        return False
    if not obstruction.has_body or obstruction.centre_x_mm or obstruction.centre_y_mm:
        return False
    if obstruction.diameter_mm >= mirror.diameter_mm:
        return False
    sag_mm = abs(float(face_sag_mm(mirror, mirror.half_width_mm))) if mirror.is_curved else 0.0
    return 0.0 <= mirror.z - obstruction.z <= sag_mm + HOLE_REACH_MM


def face_profile_mm(
    mirror: PlacedMirror, hole_radius_mm: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The z and y (mm) of a curved mirror's face in the y-z plane of the unfolded path (see
    ``face_sag_mm``), from the bottom of its rim to the top; with a central hole, the two
    halves with a NaN point between them."""
    heights = np.linspace(-0.5, 0.5, PROFILE_POINTS) * mirror.diameter_mm
    if hole_radius_mm > 0.0:
        upper = np.linspace(hole_radius_mm, mirror.half_width_mm, PROFILE_POINTS // 2)
        heights = np.concatenate([-upper[::-1], [np.nan], upper])
    return mirror.z + face_sag_mm(mirror, heights), heights


def rim_points(mirror: PlacedMirror) -> np.ndarray:
    """The outline of the face in path coordinates (mm): n x 3 points, closed. A curved
    mirror's rim is at its sag behind the vertex plane (``face_sag_mm``); an offset face's
    centre is ``offset_mm`` back along the tilt (``PlacedMirror.offset_mm``); an off-axis
    parabola's is its real rim mirrored through its tangent plane (``off_axis_parabola``),
    where the traced rays are recorded."""
    if mirror.is_off_axis:
        # The real rim mirrored through the tangent plane, as the unfolded path sees it.
        rim = off_axis_parabola.unfolded(mirror, off_axis_parabola.rim_local(mirror, RIM_POINTS))
        return rim + np.array([0.0, 0.0, mirror.z])
    if mirror.shape == MirrorShape.POLYGON:
        # The corners as they are (not scaled by the half sizes), on the face's own axes.
        corners = mirror_outline.rim_uv_mm(mirror.outline_mm or ())
        on_face = np.column_stack([corners, np.zeros(len(corners))])
    else:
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
