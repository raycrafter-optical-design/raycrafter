"""The errors a tolerance analysis tries (#252): one ``ErrorTerm`` for each error of each part.

``error_terms`` lists them from the design's tolerance set, each with its tolerance and its name in
words. The analysis (``tolerance_analyses``) and the searches that judge designs as built draw every
build from this list, and ``tolerance_coverage`` says from it which parts were tried. It has no Qt
code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from raycrafter.core import assembly_errors
from raycrafter.core.assembly_errors import bodies_toleranced, body_name
from raycrafter.core.instruments import single_part_indices
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors
from raycrafter.core.return_pass import layout, part_index, return_of
from raycrafter.core.sealed_parts import part_name
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tolerance_set import (
    ERRORS_OF_TOLERANCE,
    MIRROR_ERRORS_OF_TOLERANCE,
    SOURCE_KIND,
    SOURCE_TOLERANCE_OF,
    TOLERANCE_NAMES,
)
from raycrafter.core.tolerances import (
    body_tolerances,
    has_fine_alignment,
    lens_tolerances,
    mirror_tolerances,
    return_mirror_tolerances,
    source_name,
    source_tolerances,
)

# How each error is named in words.
ERROR_WORDS = {
    "decentre_x_mm": "decentre x",
    "decentre_y_mm": "decentre y",
    "decentre_z_mm": "place along the axis",
    "tilt_x_deg": "tilt x",
    "tilt_y_deg": "tilt y",
    "wedge_x_deg": "wedge x",
    "wedge_y_deg": "wedge y",
    "focal_length_percent": "focal length",
    "centre_thickness_mm": "centre thickness",
    "gap_mm": "gap behind",
    "turn_deg": "turn",
}
# The source's (#254), where they differ: its gap behind is its distance to the first lens.
SOURCE_ERROR_WORDS = {**ERROR_WORDS, "gap_mm": "distance to the first lens"}


@dataclass(frozen=True)
class ErrorTerm:
    """One error of one lens or mirror, or of the source (``element_index`` is then
    ``perturbation.SOURCE_INDEX``, -1), and its tolerance (± ``tolerance``, in the error's
    unit)."""

    element_index: int
    error: str  # a name of ``perturbation.ERROR_KINDS``
    tolerance: float
    name: str  # e.g. "AC300-100-B: decentre x"
    # An angle of a mirror (#642): what fine alignment leaves, ``tolerance`` being what coarse alignment
    # leaves; None for every other error
    fine_tolerance: float | None = None

    def errors(self, value: float) -> dict[int, ElementErrors]:
        """The build errors with this error at ``value`` and every other at 0."""
        return {self.element_index: ElementErrors(**{self.error: value})}

    def to_dict(self) -> dict:
        """The term in plain numbers."""
        return {
            "element": self.element_index,
            "error": self.error,
            "tolerance": self.tolerance,
            "name": self.name,
            "fine_tolerance": self.fine_tolerance,
        }


def fine_terms_of(terms: list[ErrorTerm]) -> list[ErrorTerm]:
    """``terms`` with the mirrors' angles as fine alignment leaves them, in the same order, so that the
    same random numbers draw the same builds, better aligned (#642). Empty if there are none."""
    if all(term.fine_tolerance is None for term in terms):
        return []
    return [
        term if term.fine_tolerance is None else replace(term, tolerance=term.fine_tolerance)
        for term in terms
    ]


def error_terms(state: OpticalState, compensator_gaps: list[int]) -> list[ErrorTerm]:
    """Every error with a tolerance above 0 among the included kinds: of every assembly moved as one
    body (``assembly_errors``), lens and mirror. The gaps that are shimmed (``compensator_gaps``) and the
    gap to the image plane have no error. The source's errors come first, if its kind is included
    (``tolerances.source_tolerances``). The mirror that sends the light back (#588) has its tilt
    (``return_mirror_tolerances``)."""
    included = state.tolerances.included_tolerances
    terms = []
    if SOURCE_KIND in included:
        source = source_name(state)
        tolerances = source_tolerances(state)
        for name in SOURCE_TOLERANCE_OF:
            tolerance = getattr(tolerances, name)
            if tolerance > 0.0:
                terms += [
                    ErrorTerm(
                        SOURCE_INDEX, error, tolerance, f"{source}: {SOURCE_ERROR_WORDS[error]}"
                    )
                    for error in ERRORS_OF_TOLERANCE[name]
                ]
    for index in bodies_toleranced(state):
        tolerances = body_tolerances(state, index)
        for name in ("decentre_mm", "tilt_deg"):
            tolerance = getattr(tolerances, name)
            if name in included and tolerance > 0.0:
                terms += [
                    ErrorTerm(
                        index,
                        error,
                        tolerance,
                        f"{_body_words(state, index)}: {ERROR_WORDS[error]}",
                    )
                    for error in ERRORS_OF_TOLERANCE[name]
                ]
    places, mirror = layout(state), return_mirror_tolerances(state)
    for index, element in enumerate(state.elements):
        errors_of = ERRORS_OF_TOLERANCE
        if places is not None and mirror is not None and index == places.mirror:
            tolerances = mirror
        elif isinstance(element, PlacedLens):
            tolerances = lens_tolerances(state, index)
        elif isinstance(element, PlacedMirror):
            tolerances, errors_of = mirror_tolerances(state, index), MIRROR_ERRORS_OF_TOLERANCE
        else:
            continue
        for name in TOLERANCE_NAMES:
            tolerance = getattr(tolerances, name)
            if name not in included or not tolerance > 0.0:
                continue
            if name == "gap_mm" and (index in compensator_gaps or _inside_one_part(state, index)):
                continue
            for error in errors_of[name]:
                name_of_part = build_name(state, index)
                is_finer = has_fine_alignment(state, index, error)
                terms.append(
                    ErrorTerm(
                        index,
                        error,
                        tolerance,
                        f"{name_of_part}: {ERROR_WORDS[error]}",
                        state.tolerances.mirror_fine_tilt_deg if is_finer else None,
                    )
                )
    return terms


def _body_words(state: OpticalState, body: int) -> str:
    """What an assembly moved as one is called before its error: a sealed part cannot move otherwise."""
    name = body_name(state, body)
    return name if body in assembly_errors.sealed_bodies(state) else f"{name} as one body"


def build_name(state: OpticalState, index: int) -> str:
    """What an element is called in the analysis, the part's name if it is of one in one housing. One met
    again on the way back of a return pass (#588) says so, as it is the same part as one in front."""
    if assembly_errors.is_body(index):
        return assembly_errors.body_name(state, index)
    name = part_name(state, part_index(state, index))
    return name if return_of(state, index) is None else f"{name} (way back)"


def _inside_one_part(state: OpticalState, element_index: int) -> bool:
    """True if the gap behind this element lies inside a part that is made in one piece (a cage
    cube, #450): it neither varies from build to build nor can be shimmed."""
    members = single_part_indices(state, element_index)
    return members is not None and element_index != members[-1]
