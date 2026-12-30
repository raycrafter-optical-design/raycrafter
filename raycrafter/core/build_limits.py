"""How far the parts may be off in the simulated builds of the searches judged by image quality (#621).

``BuildLimits`` is part of every request (``search_limits.SearchLimits.build_limits``), and
``limit_rows`` are its rows on a form. A design is given the limits as its own tolerances
(``BuildLimits.put_on``) before its builds are made: so a tolerance analysis of it, once it is on the
bench, begins with the same. What makers state of their lenses, and what the user set for one lens, stays.

**A scanner** that is relayed may be up to 1 mm off, across and along the axis. The form asks how it can
be moved (``source_moves``): not at all, in x and y, or in z too. The designs are ranked by builds in which it
is set as far as that goes (``scanner_setting``, #625); the same builds with it left alone are made as well.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from raycrafter.core.mount_presets import (
    CUSTOM_MACHINED,
    DEFAULT_MOUNT,
    MOUNT,
    MOUNT_PRESETS,
    OWN_MOUNT,
    THORLABS_PARTS,
    MountPreset,
    lens_limits,
)
from raycrafter.core.search_form import CHOICE, Box, Row, Values, number
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_set import (
    DEFAULT_DECENTRE_MM,
    DEFAULT_GAP_MM,
    DEFAULT_OBJECTIVE_DECENTRE_MM,
    DEFAULT_SOURCE_DECENTRE_MM,
    DEFAULT_SOURCE_GAP_MM,
    DEFAULT_SOURCE_TILT_DEG,
    DEFAULT_TILT_DEG,
    ToleranceSet,
)

SCANNER_ADJUSTED = "With the scanner adjusted"  # that figure in searches saved before #625
FIXED_THERE, IN_XY, IN_XYZ = "none", "xy", "xyz"
MOVES = {FIXED_THERE: "nothing", IN_XY: "x and y", IN_XYZ: "x, y and z"}
SCANNER_MOVES = "scanner_moves"  # the box of the form, and the name in ``build_errors``
SCANNER_OFF_MM = 1.0
SET_TO_MM = 0.1  # how well a scanner is set to its place by hand, across and along the axis
ARCMIN_PER_DEG = 60.0
MOST_MM, MOST_ARCMIN = 5.0, 120.0
LENS, LENS_ALONG, TILT = "off_lens_mm", "off_lens_along_mm", "off_tilt_arcmin"
SOURCE, SOURCE_ALONG = "off_source_mm", "off_source_along_mm"
FROM_BEAM, FROM_SCANNER, FROM_SOURCE, FROM_OBJECT = "Beam", "Scanner", "Source", "Object"
FROM_OBJECTIVE = "Objective"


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
        What that is called: "Beam", "Objective", "Scanner", "Source" or "Object".
    source_moves : str
        Of a scanner: how it can be moved once all is built, one of ``MOVES``.
    source_tilt_arcmin : float
        Of a beam, scanner or objective; the forms do not ask for it, and it is only said.
    """

    lens_mm: float = DEFAULT_DECENTRE_MM
    lens_along_mm: float = DEFAULT_GAP_MM
    tilt_arcmin: float = DEFAULT_TILT_DEG * ARCMIN_PER_DEG
    source_mm: float = DEFAULT_SOURCE_DECENTRE_MM
    source_along_mm: float = DEFAULT_SOURCE_GAP_MM
    source_name: str = FROM_BEAM
    source_moves: str = FIXED_THERE
    source_tilt_arcmin: float = DEFAULT_SOURCE_TILT_DEG * ARCMIN_PER_DEG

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
        """True for a scanner that is off by more than it can be set to: the builds are made with it set and
        without."""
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

    def with_source_moved(self) -> BuildLimits:
        """These, with the scanner set to its place in the directions that it can be moved in."""
        if not self.can_set_source or self.source_moves == FIXED_THERE:
            return self
        near = self.with_source_set()
        return near if self.source_moves == IN_XYZ else replace(self, source_mm=near.source_mm)

    @classmethod
    def of(cls, tolerances: ToleranceSet, source_name: str) -> BuildLimits:
        """Those that a design's own tolerance set has."""
        return cls(
            lens_mm=tolerances.decentre_mm,
            lens_along_mm=tolerances.gap_mm,
            tilt_arcmin=round(ARCMIN_PER_DEG * tolerances.tilt_deg, 6),
            source_mm=tolerances.source_decentre_mm,
            source_along_mm=tolerances.source_gap_mm,
            source_name=source_name,
            source_tilt_arcmin=round(ARCMIN_PER_DEG * tolerances.source_tilt_deg, 6),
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
        if self.source_name in (
            FROM_BEAM,
            FROM_OBJECTIVE,
            FROM_SCANNER,
        ):  # a light source itself is not tilted
            turned = f", tilted \u00b1 {self.source_tilt_arcmin:g}\u2032"
        return (
            f"lenses \u00b1 {self.lens_mm:g} mm off centre, \u00b1 {self.lens_along_mm:g} mm along the axis, "
            f"tilted \u00b1 {self.tilt_arcmin:g}\u2032; {self.source_name.lower()} "
            f"\u00b1 {self.source_mm:g} mm off centre, \u00b1 {self.source_along_mm:g} mm along the axis{turned}"
            + (
                f"; the scanner can be moved in {MOVES[self.source_moves]}"
                if self.source_name == FROM_SCANNER
                else ""
            )
        )


SCANNER_LIMITS = BuildLimits(
    source_mm=SCANNER_OFF_MM,
    source_along_mm=SCANNER_OFF_MM,
    source_name=FROM_SCANNER,
    source_moves=IN_XY,
)
OBJECTIVE_LIMITS = BuildLimits(source_mm=DEFAULT_OBJECTIVE_DECENTRE_MM, source_name=FROM_OBJECTIVE)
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


def limits_given(given: Mapping[str, Any] | None, start: BuildLimits) -> BuildLimits:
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
    names = [*GIVEN, *([SCANNER_MOVES] if start.source_name == FROM_SCANNER else [])]
    changes: dict[str, Any] = {}
    for name, value in given.items():
        if name not in names:
            raise ValueError(f"build_errors has no {name!r}; it has {', '.join(names)}")
        if name == SCANNER_MOVES:
            if value not in MOVES:
                raise ValueError(
                    f"build_errors {name} must be one of {', '.join(MOVES)}, not {value!r}"
                )
            changes["source_moves"] = value
            continue
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not 0.0 <= value <= GIVEN[name]:  # NaN is not either
            raise ValueError(f"build_errors {name} must be 0 to {GIVEN[name]:g}, not {value!r}")
        changes[name] = float(value)
    return replace(start, **changes)


def limits_of(values: Mapping[str, Any], source_name: str) -> BuildLimits:
    """Those that a form asks for."""
    asked = {**BEFORE_ROWS, **{key: values[key] for key in BEFORE_ROWS if key in values}}
    return BuildLimits(
        *lens_limits(values, asked[LENS], asked[LENS_ALONG], asked[TILT]),
        asked[SOURCE],
        asked[SOURCE_ALONG],
        source_name,
        values.get(SCANNER_MOVES, FIXED_THERE) if source_name == FROM_SCANNER else FIXED_THERE,
    )


SHORT_MOUNTS = {THORLABS_PARTS.key: "Thorlabs parts", CUSTOM_MACHINED.key: "Machined holders"}


def _mount_words(mount: MountPreset) -> str:
    """A kind of mount with its numbers, as they are nowhere else on the form."""
    return (
        f"{SHORT_MOUNTS[mount.key]}: \u00b1 {mount.decentre_mm:g} mm, along \u00b1 {mount.gap_mm:g} mm, "
        f"\u00b1 {mount.tilt_deg * ARCMIN_PER_DEG:.0f}\u2032"
    )


def mount_rows(across: Box, along: Box, tilt: Box, shown: Any = None) -> tuple[Row, ...]:
    """How the lenses are held, the same in every search: a kind of mount, or the user's own numbers in the
    three boxes given, which are shown only then. The tolerance analysis offers the same mounts."""

    def is_own(values: Values) -> bool:
        return values[MOUNT] == OWN_MOUNT and (shown is None or shown(values))

    choices = [(key, _mount_words(mount)) for key, mount in MOUNT_PRESETS.items()]
    mounted = Box(
        MOUNT,
        CHOICE,
        DEFAULT_MOUNT.key,
        choices=(*choices, (OWN_MOUNT, "Your own values")),
        tip="How far each lens may be off its place, across and along the axis, and tilted",
        before=lambda values: OWN_MOUNT if across.key in values else DEFAULT_MOUNT.key,
    )
    return (
        Row("build_mount_row", "Lenses held in", (mounted,), shown=shown),
        Row(
            "build_lenses",
            "Lenses off by",
            (across, along),
            "across and along the axis",
            shown=is_own,
        ),
        Row("build_tilt", "Lenses tilted by", (tilt,), shown=is_own),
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

    start = {FROM_SCANNER: SCANNER_LIMITS, FROM_OBJECTIVE: OBJECTIVE_LIMITS}.get(
        source_name, BuildLimits(source_name=source_name)
    )
    is_scanner = source_name == FROM_SCANNER
    scanner = Row(
        "scanner_moves",
        "Scanner can be moved in",
        (
            Box(
                SCANNER_MOVES,
                CHOICE,
                IN_XY,
                choices=tuple(MOVES.items()),
                tip="How you can move the scanner once all is built: designs are ranked by it",
            ),
        ),
        shown=shown or always,
    )
    return (
        *mount_rows(
            _box(LENS, start.lens_mm, "Across the axis"),
            _box(LENS_ALONG, start.lens_along_mm, "Along the axis", "along"),
            _box(TILT, start.tilt_arcmin, "Tilt"),
            shown or always,
        ),
        Row(
            "build_source",
            f"{source_name} off by",
            (
                _box(SOURCE, start.source_mm, "Across the axis"),
                _box(SOURCE_ALONG, start.source_along_mm, "Along the axis", "along"),
            ),
            "before it is adjusted" if is_scanner else "in the simulated builds",
            shown=shown or always,
        ),
        *([scanner] if is_scanner else []),
    )
