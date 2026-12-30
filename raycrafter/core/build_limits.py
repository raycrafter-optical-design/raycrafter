"""How far the parts may be off in the simulated builds of the searches judged by image quality (#621).

``BuildLimits`` is part of every request (``search_limits.SearchLimits.build_limits``), and
``limit_rows`` are its rows on a form. A design is given the limits as its own tolerances
(``BuildLimits.put_on``) before its builds are made: so a tolerance analysis of it, once it is on the
bench, begins with the same. What makers state of their lenses, and what the user set for one lens, stays.

**A scanner** that is relayed may be up to 1 mm off, across and along the axis. As it is easily moved, the
builds are then made once more with it set to within ``SET_TO_MM`` of its place, all other errors as they
were (``with_source_set``). A user who watches the image while moving the scanner can do a little better, as
that makes up for some of the lenses' errors too.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from raycrafter.core.mount_presets import DEFAULT_MOUNT, MountPreset
from raycrafter.core.search_form import Box, Row, Values, number
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_set import (
    DEFAULT_DECENTRE_MM,
    DEFAULT_GAP_MM,
    DEFAULT_SOURCE_DECENTRE_MM,
    DEFAULT_SOURCE_GAP_MM,
    DEFAULT_SOURCE_TILT_DEG,
    DEFAULT_TILT_DEG,
)

SCANNER_ADJUSTED = "With the scanner adjusted"  # the name of that figure
SCANNER_OFF_MM = 1.0
SET_TO_MM = 0.1  # how well a scanner is set to its place by hand, across and along the axis
ARCMIN_PER_DEG = 60.0
MOST_MM, MOST_ARCMIN = 5.0, 120.0
LENS, LENS_ALONG, TILT = "off_lens_mm", "off_lens_along_mm", "off_tilt_arcmin"
SOURCE, SOURCE_ALONG = "off_source_mm", "off_source_along_mm"
FROM_BEAM, FROM_SCANNER, FROM_SOURCE, FROM_OBJECT = "Beam", "Scanner", "Source", "Object"


@dataclass(frozen=True)
class BuildLimits:
    """Each \u00b1, drawn evenly in every build.

    Attributes
    ----------
    lens_mm, lens_along_mm, tilt_arcmin : float
        Every lens: across the axis (in x and in y), the air behind it, its tilt (about x and y).
    source_mm, source_along_mm : float
        What the light comes from: across the axis, and its distance to the first lens.
    source_name : str
        What that is called: "Beam", "Scanner", "Source" or "Object".
    """

    lens_mm: float = DEFAULT_DECENTRE_MM
    lens_along_mm: float = DEFAULT_GAP_MM
    tilt_arcmin: float = DEFAULT_TILT_DEG * ARCMIN_PER_DEG
    source_mm: float = DEFAULT_SOURCE_DECENTRE_MM
    source_along_mm: float = DEFAULT_SOURCE_GAP_MM
    source_name: str = FROM_BEAM

    @property
    def mount(self) -> MountPreset:
        """The limits of the lenses as a kind of mount."""
        return replace(
            DEFAULT_MOUNT,
            decentre_mm=self.lens_mm,
            tilt_deg=self.tilt_arcmin / ARCMIN_PER_DEG,
            gap_mm=self.lens_along_mm,
        )

    @property
    def can_set_source(self) -> bool:
        """True for a scanner that is off by more than it can be set to: the builds are also made with it
        set."""
        return (
            self.source_name == FROM_SCANNER
            and max(self.source_mm, self.source_along_mm) > SET_TO_MM
        )

    def with_source_set(self) -> BuildLimits:
        """These, with the scanner set to its place as well as one can."""
        return replace(
            self,
            source_mm=min(self.source_mm, SET_TO_MM),
            source_along_mm=min(self.source_along_mm, SET_TO_MM),
        )

    def put_on(self, state: OpticalState) -> OpticalState:
        """The design with these as its tolerances; ``state`` itself is not changed."""
        return replace(
            state,
            tolerances=replace(
                state.tolerances,
                decentre_mm=self.lens_mm,
                gap_mm=self.lens_along_mm,
                tilt_deg=self.tilt_arcmin / ARCMIN_PER_DEG,
                source_decentre_mm=self.source_mm,
                source_gap_mm=self.source_along_mm,
            ),
        )

    @property
    def words(self) -> str:
        """All of them in one line: "lenses \u00b1 0.15 mm off centre, ..."."""
        turned = ""
        if self.source_name in (FROM_BEAM, FROM_SCANNER):  # a light source itself is not tilted
            turned = f", tilted \u00b1 {DEFAULT_SOURCE_TILT_DEG * ARCMIN_PER_DEG:g}\u2032"
        return (
            f"lenses \u00b1 {self.lens_mm:g} mm off centre, \u00b1 {self.lens_along_mm:g} mm along the axis, "
            f"tilted \u00b1 {self.tilt_arcmin:g}\u2032; {self.source_name.lower()} "
            f"\u00b1 {self.source_mm:g} mm off centre, \u00b1 {self.source_along_mm:g} mm along the axis{turned}"
        )


SCANNER_LIMITS = BuildLimits(
    source_mm=SCANNER_OFF_MM, source_along_mm=SCANNER_OFF_MM, source_name=FROM_SCANNER
)
SOURCE_LIMITS = BuildLimits(source_name=FROM_SOURCE)
OBJECT_LIMITS = BuildLimits(source_name=FROM_OBJECT)
# What a script or an agent may give (``build_errors``), and the most of each
GIVEN = {
    "lens_mm": MOST_MM,
    "lens_along_mm": MOST_MM,
    "tilt_arcmin": MOST_ARCMIN,
    "source_mm": MOST_MM,
    "source_along_mm": MOST_MM,
}
# What searches went by before there were rows for it: a result saved then is judged as it was
BEFORE_ROWS = {LENS: 0.15, LENS_ALONG: 0.1, TILT: 10.0, SOURCE: 0.1, SOURCE_ALONG: 0.5}


def limits_given(given: Mapping[str, float] | None, start: BuildLimits) -> BuildLimits:
    """``start`` with those that a script or an agent gave in place of its own.

    Raises
    ------
    ValueError
        For a name that is not one of ``GIVEN``, or a value that is no number from 0 to the most.
    """
    if given is None:
        return start
    if not isinstance(given, Mapping):
        raise ValueError(f"build_errors needs named values ({{...}}), not {given!r}")
    for name, value in given.items():
        if name not in GIVEN:
            raise ValueError(f"build_errors has no {name!r}; it has {', '.join(GIVEN)}")
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not 0.0 <= value <= GIVEN[name]:  # NaN is not either
            raise ValueError(f"build_errors {name} must be 0 to {GIVEN[name]:g}, not {value!r}")
    changes: dict[str, Any] = {name: float(value) for name, value in given.items()}
    return replace(start, **changes)


def limits_of(values: Mapping[str, Any], source_name: str) -> BuildLimits:
    """Those that a form asks for."""
    asked = {**BEFORE_ROWS, **{key: values[key] for key in BEFORE_ROWS if key in values}}
    return BuildLimits(
        asked[LENS],
        asked[LENS_ALONG],
        asked[TILT],
        asked[SOURCE],
        asked[SOURCE_ALONG],
        source_name,
    )


def _box(key: str, start: float, tip: str, text: str = "") -> Box:
    is_angle = key == TILT
    return number(
        key,
        round(start, 3),
        "\u2032" if is_angle else " mm",
        (0.0, MOST_ARCMIN if is_angle else MOST_MM),
        0 if is_angle else 2,
        text=text,
        tip=tip,
        sign="\u00b1 ",
    )


def limit_rows(source_name: str = FROM_BEAM, shown: Any = None) -> tuple[Row, ...]:
    """The rows for the limits, with the values to start with; ``shown`` is that of a ``Row``."""

    def always(_values: Values) -> bool:
        return True

    start = SCANNER_LIMITS if source_name == FROM_SCANNER else BuildLimits(source_name=source_name)
    is_scanner = source_name == FROM_SCANNER
    return (
        Row(
            "build_lenses",
            "Lenses off by",
            (
                _box(LENS, start.lens_mm, "Across the axis"),
                _box(LENS_ALONG, start.lens_along_mm, "Along the axis", "along"),
            ),
            "0.1 mm along in a machined mount",
            shown=shown or always,
        ),
        Row(
            "build_tilt",
            "Lenses tilted by",
            (_box(TILT, start.tilt_arcmin, "Tilt"),),
            shown=shown or always,
        ),
        Row(
            "build_source",
            f"{source_name} off by",
            (
                _box(SOURCE, start.source_mm, "Across the axis"),
                _box(SOURCE_ALONG, start.source_along_mm, "Along the axis", "along"),
            ),
            "shown with it set right too" if is_scanner else "in the simulated builds",
            shown=shown or always,
        ),
    )
