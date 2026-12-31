"""What each error of a build costs by itself, for the designs judged by their image (#622).

``SingleErrors`` asks of a design what the simulated builds of its search ask (``quick_builds``, or
``expander_measures`` where the light leaves parallel): the lowest Strehl ratio over the field and the
colours, with the focus set anew. Here one part is off at a time. ``costs`` puts every error at the end of its
limit, both ways, and ``curve`` moves one kind of error on from 0. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from raycrafter.core import expander_measures, quick_builds
from raycrafter.core.own_design_parabolas import is_parabola
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors
from raycrafter.core.state import OpticalState
from raycrafter.core.tolerance_terms import ErrorTerm, build_name, error_terms

STEPS = 6  # of a curve, from 0


@dataclass(frozen=True)
class ErrorKind:
    """One kind of error: its errors in ``perturbation``, its name, unit, and that unit in theirs."""

    key: str
    errors: tuple[str, ...]
    of_source: bool
    name: str
    unit: str
    scale: float = 1.0


ACROSS = ("decentre_x_mm", "decentre_y_mm")
TILTS = ("tilt_x_deg", "tilt_y_deg")
KINDS = (
    ErrorKind("source", ACROSS, True, "{} off centre", "mm"),
    ErrorKind("source_along", ("gap_mm",), True, "{} along the axis", "mm"),
    ErrorKind("source_tilt", TILTS, True, "{} tilted", "\u2032", 60.0),
    ErrorKind("lens", ACROSS, False, "Lens off centre", "mm"),
    ErrorKind("lens_along", ("gap_mm",), False, "Lens along the axis", "mm"),
    ErrorKind("tilt", TILTS, False, "Lens or mirror tilted", "\u2032", 60.0),
    ErrorKind("turn", ("turn_deg",), False, "Lens or mirror turned about the axis", "\u2032", 60.0),
    ErrorKind("focal", ("focal_length_percent",), False, "Focal length", "%"),
    ErrorKind("thickness", ("centre_thickness_mm",), False, "Thickness of the glass", "mm"),
    ErrorKind("wedge", ("wedge_x_deg", "wedge_y_deg"), False, "Wedge of the glass", "\u2032", 60.0),
)
KIND = {kind.key: kind for kind in KINDS}


@dataclass(frozen=True)
class Cost:
    """What one kind of error does to one part: the Strehl ratio lost at the end of its limit, in the worse
    direction, and that limit in the kind's unit."""

    kind: str
    part: str
    limit: float
    lost: float


def kind_of(term: ErrorTerm) -> ErrorKind | None:
    """The kind an error is of; None for one that is not told apart here."""
    is_source = term.element_index == SOURCE_INDEX
    for kind in KINDS:
        if kind.of_source == is_source and term.error in kind.errors:
            return kind
    return None


class SingleErrors:
    """A design, and what it is worth with one part off its place.

    Raises
    ------
    ValueError
        If its builds cannot be judged, with the reason.
    """

    def __init__(
        self, state: OpticalState, wavelengths_nm: Sequence[float], parallel: bool
    ) -> None:
        self.state = state
        self.parallel = parallel  # the light leaves so: a beam expander
        if parallel:
            self.lights = list(state.fields)
            self.spacing = expander_measures.adjusted_gap(state, self.lights)
            self.terms = error_terms(state, [self.spacing.gap])
        else:
            self.grid, self.terms, self.adjusted = quick_builds.prepared(
                state,
                [float(each) for each in wavelengths_nm],
                # As its search did: no use in the other direction, whatever its errors (#631)
                along_y=any(map(is_parabola, state.elements)),
            )
        self._worst: dict[str, tuple[int, float]] | None = None  # of each kind: which of ``terms``
        self.designed = float(self.strehls(np.zeros((1, len(self.terms))))[0])

    def strehls(self, rows: np.ndarray) -> np.ndarray:
        """The lowest Strehl ratio with each row of errors, in the order of ``terms``."""
        if not self.parallel:
            return quick_builds.worst_strehls(
                self.state, self.grid, self.terms, self.adjusted, rows
            )
        found = []
        for row in rows:
            values: dict[int, dict[str, float]] = {}
            for term, value in zip(self.terms, row, strict=True):
                values.setdefault(term.element_index, {})[term.error] = float(value)
            errors = {index: ElementErrors(**each) for index, each in values.items()}
            strehls, _moved = expander_measures.strehl_of_build(
                self.state, errors, self.lights, self.spacing, True
            )
            found.append(min(strehls))
        return np.array(found)

    def at_each_colour(self) -> list[float]:
        """Of light that leaves parallel: the Strehl ratio of the design in each of ``lights``."""
        return expander_measures.strehl_of_build(self.state, {}, self.lights, self.spacing, True)[0]

    def part(self, element_index: int) -> str:
        """What a part is called; "" for the source."""
        return "" if element_index == SOURCE_INDEX else build_name(self.state, element_index)

    def costs(self) -> list[Cost]:
        """Every kind of error of every part, the costliest first."""
        limits = np.array([term.tolerance for term in self.terms])
        rows = np.concatenate([np.diag(limits), np.diag(-limits)])
        lowest = self.strehls(rows).reshape(2, -1).min(axis=0)
        found: dict[tuple[str, int], Cost] = {}
        self._worst = {}
        for number, (term, strehl) in enumerate(zip(self.terms, lowest, strict=True)):
            kind = kind_of(term)
            if kind is None:
                continue
            cost = Cost(
                kind.key,
                self.part(term.element_index),
                term.tolerance * kind.scale,
                self.designed - float(strehl),
            )
            most = self._worst.get(kind.key)
            if most is None or strehl < most[1]:
                self._worst[kind.key] = number, float(strehl)
            before = found.get((kind.key, term.element_index))
            if before is None or cost.lost > before.lost:
                found[kind.key, term.element_index] = cost
        return sorted(found.values(), key=lambda cost: -cost.lost)

    def curve(self, kind: ErrorKind, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """The lowest Strehl ratio as one part goes off its place, up to ``reach`` (the kind's unit): the part
        and the direction (x or y) that ``costs`` found the worst, to its worse side. Empty if the design has no
        such error."""
        if self._worst is None:
            self.costs()
        assert self._worst is not None
        at = np.linspace(0.0, reach, STEPS)
        if kind.key not in self._worst:
            return at[:0], at[:0]
        number = self._worst[kind.key][0]
        rows = np.zeros((2 * (STEPS - 1), len(self.terms)))
        rows[:, number] = np.concatenate([at[1:], -at[1:]]) / kind.scale
        lowest = self.strehls(rows).reshape(2, -1).min(axis=0)
        return at, np.concatenate([[self.designed], lowest])


def room(at: np.ndarray, strehls: np.ndarray, loss: float) -> float:
    """How far a part may go off its place before it costs ``loss``; infinite if it never does on the
    curve."""
    if not len(at):
        return math.inf
    lost = strehls[0] - strehls
    over = np.flatnonzero(lost > loss)
    if not len(over):
        return math.inf
    last = int(over[0])
    share = (loss - lost[last - 1]) / (lost[last] - lost[last - 1])
    return float(at[last - 1] + share * (at[last] - at[last - 1]))
