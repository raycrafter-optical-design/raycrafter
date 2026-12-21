"""A curved mirror designed from its focal length and diameter, saved as a user part (#368).

The face is one of ``FACES``: a sphere, a paraboloid (conic -1) or any other conic. Concave
mirrors have a positive focal length and convex ones a negative one (``PlacedMirror``'s sign of
``radius_mm``, R = 2 f). There is no off-axis parabola: those are catalogue parts only
(``oap_parts``, #481). Nothing is traced here: the mirror is
an ordinary ``PlacedMirror`` (``fold_mirrors.make_mirror``, whose rules apply), so a saved
part is placed like any other, with no change to ``OpticalState``.

A paraboloid focuses a collimated beam on axis without aberration; a sphere of the same
focal length has the spherical aberration of a mirror (longitudinal ~ h^2 / (4 R) at height
h); the tests check both by tracing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from raycrafter.core import fold_mirrors
from raycrafter.core.state import PlacedMirror
from raycrafter.core.user_parts import UserPart, part_from_elements, save_part

SPHERE, PARABOLA, CONIC = "sphere", "parabola", "conic"
FACES = (SPHERE, PARABOLA, CONIC)
FACE_LABELS = {
    SPHERE: "Sphere",
    PARABOLA: "Paraboloid",
    CONIC: "Other conic",
}


@dataclass(frozen=True)
class MirrorSpec:
    """What a custom mirror is asked to be.

    Attributes
    ----------
    focal_length_mm : float
        Positive for a concave mirror, negative for a convex one.
    diameter_mm : float
        Of the round face.
    face : str
        One of ``FACES``.
    conic : float
        The conic constant of an "other conic" face (0 sphere, -1 paraboloid, < -1
        hyperboloid, between -1 and 0 a prolate ellipsoid, > 0 an oblate one). Ignored for
        the other faces.
    """

    focal_length_mm: float
    diameter_mm: float
    face: str = SPHERE
    conic: float = 0.0


def design_mirror(spec: MirrorSpec) -> PlacedMirror:
    """The mirror ``spec`` asks for, at z = 0, labelled with ``mirror_name``.

    Raises
    ------
    ValueError
        If the face is unknown, the focal length is 0 or not finite, the diameter is not a
        finite positive number, or ``fold_mirrors.make_mirror`` refuses the mirror (its size,
        radius or conic out of range, or its rim past the centre of curvature).
    """
    if spec.face not in FACES:
        raise ValueError(f"A mirror's face is one of {', '.join(FACES)}, not {spec.face!r}")
    if not (math.isfinite(spec.focal_length_mm) and spec.focal_length_mm != 0.0):
        raise ValueError("A curved mirror needs a focal length other than 0")
    if not (math.isfinite(spec.diameter_mm) and spec.diameter_mm > 0.0):
        raise ValueError(f"A mirror's diameter must be above 0 mm, not {spec.diameter_mm}")
    settings: dict = {"diameter_mm": spec.diameter_mm, "label": mirror_name(spec)}
    conic = {SPHERE: 0.0, PARABOLA: -1.0}.get(spec.face, spec.conic)
    settings.update(fold_mirrors.curved_settings(2.0 * spec.focal_length_mm, conic))
    return fold_mirrors.make_mirror(0.0, **settings)


def mirror_name(spec: MirrorSpec) -> str:
    """A name that says what the mirror is, e.g. "Concave paraboloid f=100 Ø25.4"."""
    size = f"Ø{spec.diameter_mm:g}"
    way = "Concave" if spec.focal_length_mm > 0.0 else "Convex"
    face = {SPHERE: "sphere", PARABOLA: "paraboloid"}.get(spec.face, f"conic K={spec.conic:g}")
    return f"{way} {face} f={abs(spec.focal_length_mm):g} {size}"


def rim_sag_mm(mirror: PlacedMirror) -> float:
    """How far the rim of the face is from its vertex along the axis (mm, of the sign of
    the radius)."""
    return float(fold_mirrors.face_sag_mm(mirror, 0.5 * mirror.diameter_mm))


def save_mirror_part(
    spec: MirrorSpec, folder: Path, name: str | None = None, overwrite: bool = False
) -> tuple[PlacedMirror, UserPart]:
    """Design a mirror and save it as a user part in ``folder``; the mirror and the part
    (whose ``file_path`` is set).

    ``name`` names the part and labels the mirror on the bench; None or blank gives
    ``mirror_name``'s.

    Raises
    ------
    ValueError
        As ``design_mirror``, or ``user_parts.UserPartError`` if a part of that name exists
        and ``overwrite`` is False.
    """
    mirror = design_mirror(spec)
    part_name = (name or "").strip() or mirror.label
    mirror.label = part_name
    part = part_from_elements(part_name, [mirror])
    save_part(part, folder, overwrite)
    return mirror, part
