"""How far the parts of a collection path may be off their places when it is built (#609).

``BuildErrors`` are the limits that the simulated builds (``collection_builds``) draw from; the forms of the
searches for light on a detector ask for them, and ``errors_in_words`` says them beside every
result. The starting values: an objective 1 mm off, and 0.5 mm for the detector and for places along the
axis, are what Rob expects of a hand-built path (261229); 0.15 mm and 10' are those of the tolerance
analysis (``tolerance_set``); 1 % is what makers commonly state for a focal length. The end of a light guide
stands in a mount of its own, as the detector does: 0.5 mm (``GUIDE_ERRORS``, judged). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

from raycrafter.core.mount_presets import lens_limits
from raycrafter.core.tolerance_set import (
    DEFAULT_DECENTRE_MM,
    DEFAULT_GAP_MM,
    DEFAULT_OBJECTIVE_DECENTRE_MM,
    DEFAULT_TILT_DEG,
)

# How the detector (or the guide that the light goes into) can be moved once all is built
FIXED, ALONG, ACROSS, ALL_WAYS = "none", "z", "xy", "xyz"
MOVES = {
    FIXED: "not at all",
    ALONG: "along the axis",
    ACROSS: "in x and y",
    ALL_WAYS: "in x, y and z",
}
DETECTOR_MOVES = "detector_moves"  # the box of the form
VALUE_PREFIX = "build_"  # of these limits among the values of the search's form


@dataclass(frozen=True)
class BuildErrors:
    """How far each part may be from its place, plus or minus. In x and in y each, where it is off the
    axis or tilted.

    Attributes
    ----------
    objective_mm : float
        Of what the light comes from: a phantom's objective, or the end of a light guide.
    lens_mm : float
    tilt_arcmin : float
        Of each lens and mirror.
    lens_along_mm : float
        Of each lens along the axis.
    focal_percent : float
        Of each lens's focal length.
    detector_mm, detector_along_mm : float
    """

    objective_mm: float = DEFAULT_OBJECTIVE_DECENTRE_MM
    lens_mm: float = DEFAULT_DECENTRE_MM
    tilt_arcmin: float = 60.0 * DEFAULT_TILT_DEG
    lens_along_mm: float = DEFAULT_GAP_MM
    focal_percent: float = 1.0
    detector_mm: float = 0.5
    detector_along_mm: float = 0.5


GUIDE_ERRORS = BuildErrors(objective_mm=0.5)


@dataclass(frozen=True)
class ErrorKind:
    """How one of the ``BuildErrors`` is called and written; ``most`` is the largest one may ask for."""

    key: str
    name: str
    unit: str
    most: float
    decimals: int

    def name_for(self, source: str) -> str:
        """Its name where the light comes from ``source``: "objective" or "guide"."""
        return self.name.replace("Objective", source.capitalize())

    def text(self, value: float) -> str:
        """A limit in words: "\u00b1 0.15 mm"."""
        return f"\u00b1\u00a0{value:g}{self.unit}"


KINDS = (
    ErrorKind("objective_mm", "Objective off centre", " mm", 5.0, 2),
    ErrorKind("lens_mm", "Lens off centre", " mm", 5.0, 2),
    ErrorKind("tilt_arcmin", "Lens or mirror tilted", "\u2032", 300.0, 0),
    ErrorKind("lens_along_mm", "Lens along the axis", " mm", 5.0, 2),
    ErrorKind("focal_percent", "Focal length", " %", 10.0, 1),
    ErrorKind("detector_mm", "Detector off centre", " mm", 5.0, 2),
    ErrorKind("detector_along_mm", "Detector along the axis", " mm", 5.0, 2),
)
KIND = {kind.key: kind for kind in KINDS}
assert list(KIND) == [each.name for each in fields(BuildErrors)]


def errors_of(values: Mapping[str, Any], start: BuildErrors = BuildErrors()) -> BuildErrors:
    """The limits among the values of a form; those of a search saved before there were any are
    ``start``'s."""
    given = {key: values[VALUE_PREFIX + key] for key in KIND if VALUE_PREFIX + key in values}
    errors = replace(start, **{key: float(value) for key, value in given.items()})
    across_mm, along_mm, tilt_arcmin = lens_limits(
        values, errors.lens_mm, errors.lens_along_mm, errors.tilt_arcmin
    )
    return replace(errors, lens_mm=across_mm, lens_along_mm=along_mm, tilt_arcmin=tilt_arcmin)


def errors_in_words(
    errors: BuildErrors, target: str = "detector", source: str = "objective"
) -> str:
    """The limits in one sentence's worth of words. ``target``: what the light goes to; ``source``: what
    it comes from."""

    def text(key: str) -> str:
        return KIND[key].text(getattr(errors, key))

    return (
        f"{source} {text('objective_mm')} off centre; lenses {text('lens_mm')} off centre, "
        f"{text('lens_along_mm')} along the axis, tilted {text('tilt_arcmin')} (mirrors too), focal "
        f"length {text('focal_percent')}; {target} {text('detector_mm')} off centre, "
        f"{text('detector_along_mm')} along the axis"
    )


def errors_problem(errors: BuildErrors) -> str:
    """Why these limits cannot be used; empty if they can."""
    for key, kind in KIND.items():
        value = getattr(errors, key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{kind.name}: a number is needed, not {value!r}"
        if not math.isfinite(value) or not 0.0 <= value <= kind.most:
            return f"{kind.name}: 0 to {kind.most:g}{kind.unit}, not {value:g}"
    return ""
