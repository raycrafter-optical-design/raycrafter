"""What a tolerance analysis tried, part by part, and what it took as perfect (#614).

A report that says "very tolerant" is worth nothing if the part that is hard to place was never
moved. So ``checked_parts`` goes through **every** element on the bench, not only those with errors,
and says which errors were tried and by how much, which could have been and were not, and which
parts were taken as perfect. The report draws it, and scripts and agents get it as
``checked_parts``. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from raycrafter.core.assembly_errors import bodies_toleranced, body_name, sealed_bodies
from raycrafter.core.instruments import instrument_of, kind_of
from raycrafter.core.perturbation import SOURCE_INDEX
from raycrafter.core.return_pass import layout
from raycrafter.core.state import (
    AnyElement,
    OpticalState,
    PlacedAperture,
    PlacedLens,
    PlacedMirror,
    PlacedObstruction,
    is_beam_splitter_cube,
)
from raycrafter.core.tolerance_set import (
    MIRROR_ERRORS_OF_TOLERANCE,
    SOURCE_KIND,
    TOLERANCE_NAMES,
)
from raycrafter.core.tolerance_terms import ErrorTerm
from raycrafter.core.tolerances import (
    CUBE_BASIS,
    MIRROR_OWN_BASIS,
    MOUNTING_BASIS,
    OWN_BASIS,
    RETURN_MIRROR_OWN_BASIS,
    SOURCE_OWN_BASIS,
    LensTolerances,
    body_tolerances,
    lens_tolerances,
    mirror_tolerances,
    return_mirror_tolerances,
    source_name,
    source_tolerances,
)

EXCLUDED = "left out of this analysis"
SET_TO_ZERO = "its tolerance is set to 0"
SHIMMED = "adjusted at assembly"
NO_ERROR_LEFT = "every error it could have was left out or set to 0"
STOP_IN_A_BODY = "it was left in its place while its assembly was moved as one body"
STOP_ONLY = "not moved, although a stop off centre changes which light is used"
CAGE_CUBE = "a cage cube is not moved"
# The bases of a tolerance the user may set: at 0 it was turned off, not without meaning.
USERS_BASES = (
    MOUNTING_BASIS,
    OWN_BASIS,
    MIRROR_OWN_BASIS,
    RETURN_MIRROR_OWN_BASIS,
    SOURCE_OWN_BASIS,
)


@dataclass(frozen=True)
class CheckedPart:
    """What was tried on one part (or the source, ``perturbation.SOURCE_INDEX``).

    Attributes
    ----------
    element_index : int
        Its index on the bench, or the key of an assembly moved as one body (``assembly_errors``).
    name, kind : str
        What it is called, and what it is in a word or two, e.g. "Off-axis parabola".
    bends_light : bool
        True for a lens, a mirror or a beam splitter cube, which misplaced can spoil the image.
    tried : dict of str to float
        Each error tried (a name of ``perturbation.ERROR_KINDS``) and its ± tolerance.
    not_tried : dict of str to str
        Each kind of tolerance (``TOLERANCE_NAMES``) that the part could have and that was not
        tried, with the reason.
    reason : str
        Why a part with nothing tried was taken as perfect; "" for one that was moved.
    """

    element_index: int
    name: str
    kind: str
    bends_light: bool
    tried: dict[str, float] = field(default_factory=dict)
    not_tried: dict[str, str] = field(default_factory=dict)
    reason: str = ""

    @property
    def is_taken_as_perfect(self) -> bool:
        """True if the part itself had no error: at most the gap behind it did."""
        return all(error == "gap_mm" for error in self.tried)

    @property
    def is_unchecked_optic(self) -> bool:
        """True if it could spoil the image and was taken as perfect: the reader must be told."""
        return self.bends_light and self.is_taken_as_perfect

    def tolerance_of(self, tolerance_name: str) -> float | None:
        """The ± size of the errors tried of one kind of tolerance; None if none was."""
        errors = MIRROR_ERRORS_OF_TOLERANCE[tolerance_name]
        return next((self.tried[error] for error in errors if error in self.tried), None)

    def to_dict(self) -> dict:
        """The part in plain values, for scripts and agents."""
        return {
            "element": self.element_index,
            "name": self.name,
            "kind": self.kind,
            "taken_as_perfect": self.is_taken_as_perfect,
            "tried": dict(self.tried),
            "not_tried": dict(self.not_tried),
            "reason": self.reason,
        }


def checked_parts(
    state: OpticalState, terms: list[ErrorTerm], shimmed_gaps: list[int]
) -> list[CheckedPart]:
    """Every part of the design with what was tried on it: the source, then the elements in order. A
    part met twice by light sent back is listed once, and so is one in a housing of its own
    (``sealed_parts``), under the key of its errors as one body.

    Parameters
    ----------
    state : OpticalState
        The design.
    terms : list of ErrorTerm
        The errors the analysis tried.
    shimmed_gaps : list of int
        The gaps set at assembly, by the element in front.
    """
    tried: dict[int, dict[str, float]] = {}
    for term in terms:
        tried.setdefault(term.element_index, {})[term.error] = term.tolerance
    source_errors = tried.get(SOURCE_INDEX, {})
    source = source_tolerances(state)
    parts = [
        CheckedPart(
            SOURCE_INDEX,
            source_name(state),
            "Source",
            False,
            source_errors,
            _not_tried(state, source, source_errors, is_source=True),
        )
    ]
    places = layout(state)
    sealed = sealed_bodies(state)
    in_sealed = {index for members in sealed.values() for index in members}
    in_bodies = list(bodies_toleranced(state).values())
    body_of_first = {members[0]: body for body, members in bodies_toleranced(state).items()}
    for index, element in enumerate(state.elements):
        if (body := body_of_first.get(index)) in sealed:
            parts.append(_sealed_part(state, body, sealed[body], tried, shimmed_gaps))
        if index in in_sealed:
            continue
        if body is not None:
            errors = tried.get(body, {})
            left_out = _not_tried(state, body_tolerances(state, body), errors)
            name = f"{body_name(state, body)}, as one body"
            parts.append(CheckedPart(body, name, "Assembly", False, errors, left_out))
        if places is not None and places.is_return(index):
            continue
        errors = tried.get(index, {})
        tolerances = _tolerances(state, index)
        left_out = {} if tolerances is None else _not_tried(state, tolerances, errors)
        if index in shimmed_gaps:
            left_out["gap_mm"] = SHIMMED
        moved = any(error != "gap_mm" for error in errors)
        parts.append(
            CheckedPart(
                index,
                element.name,
                part_kind(element),
                isinstance(element, PlacedLens | PlacedMirror),
                errors,
                left_out,
                "" if moved else _reason(element, any(index in each for each in in_bodies)),
            )
        )
    return parts


def _sealed_part(
    state: OpticalState,
    body: int,
    members: list[int],
    tried: dict[int, dict[str, float]],
    shimmed_gaps: list[int],
) -> CheckedPart:
    """A part in one housing (``sealed_parts``), listed once, with the gap behind it."""
    moved = tried.get(body, {})
    errors = {**moved, **tried.get(members[-1], {})}
    left_out = _not_tried(state, body_tolerances(state, body), errors)
    if members[-1] in shimmed_gaps:
        left_out["gap_mm"] = SHIMMED
    kind = kind_of(instrument_of(state, members[0]).kind).title
    reason = "" if moved else NO_ERROR_LEFT
    return CheckedPart(body, body_name(state, body), kind, True, errors, left_out, reason)


def part_kind(element: AnyElement) -> str:
    """What an element is, in a word or two."""
    if isinstance(element, PlacedMirror):
        if element.scan is not None:
            return "Scanning mirror"
        if element.is_off_axis:
            return "Off-axis parabola"
        if element.is_curved:
            return "Curved mirror"
        return "Flat mirror" if element.is_normal_incidence else "Fold mirror"
    if isinstance(element, PlacedLens):
        if is_beam_splitter_cube(element):
            return "Beam splitter cube"
        return "Window" if element.window is not None else "Lens"
    if isinstance(element, PlacedAperture):
        return "Aperture"
    return "Obstruction" if isinstance(element, PlacedObstruction) else "Cage cube"


def _tolerances(state: OpticalState, index: int) -> LensTolerances | None:
    """The tolerances of an element; None for one that has none."""
    element, places = state.elements[index], layout(state)
    if places is not None and index == places.mirror:
        return return_mirror_tolerances(state)
    if isinstance(element, PlacedLens):
        return lens_tolerances(state, index)
    return mirror_tolerances(state, index) if isinstance(element, PlacedMirror) else None


def _not_tried(
    state: OpticalState,
    tolerances: LensTolerances,
    errors: dict[str, float],
    is_source: bool = False,
) -> dict[str, str]:
    """The kinds of tolerance that mean something for a part and were not tried, and why."""
    included = state.tolerances.included_tolerances
    left_out = {}
    for name in TOLERANCE_NAMES:
        if any(error in errors for error in MIRROR_ERRORS_OF_TOLERANCE[name]):
            continue
        if getattr(tolerances, name) > 0.0:
            if (SOURCE_KIND if is_source else name) not in included:
                left_out[name] = EXCLUDED
        elif tolerances.basis[name] in USERS_BASES:
            left_out[name] = SET_TO_ZERO
    return left_out


def _reason(element: AnyElement, in_body: bool = False) -> str:
    """Why an element that was not moved was not; ``in_body``: its assembly was, as one body."""
    if isinstance(element, PlacedLens) and is_beam_splitter_cube(element):
        return CUBE_BASIS
    if isinstance(element, PlacedLens | PlacedMirror):
        return NO_ERROR_LEFT
    if isinstance(element, PlacedAperture | PlacedObstruction):
        return STOP_IN_A_BODY if in_body else STOP_ONLY
    return CAGE_CUBE
