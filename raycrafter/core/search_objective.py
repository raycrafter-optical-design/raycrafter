"""The largest angle of the light behind an objective, from the objective and its field of view, for
the forms of the lens searches (#593).

Someone who builds a microscope knows the objective's maker and magnification and how wide a field
they want sharp, not the angle that a tube lens has to take. The focal length of an objective is
that of its maker's tube lens divided by the magnification, and light from the edge of the field
leaves it at the angle whose tangent is half the field divided by that focal length. So a Nikon 12x
has f = 200 / 12 = 16.67 mm, and a field 1.5 mm wide needs 2.58 degrees.

This is no real objective: nothing else of one is known here. The back aperture is the user's to
give, or follows from the numerical aperture if they type that: 2 x NA x focal length.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from raycrafter.core.search_form import CHOICE, EXACTLY, UP_TO, Box, Row, Values, number

MAKER_TIP = "Its magnification is for this maker's own tube lens"
ANGLE, OBJECTIVE, FIELD = "angle", "objective", "field"  # the rows
ANGLE_HOW, FROM_OBJECTIVE, AS_ANGLE = "angle_how", "from an objective", "as an angle"
MAKER, MAGNIFIES, NA, FIELD_MM = "objective_maker", "objective_x", "objective_na", "field_mm"


@dataclass(frozen=True)
class Maker:
    """A maker of objectives, and the tube lens that their magnifications are for.

    Attributes
    ----------
    name : str
    tube_lens_mm : float
        The focal length of that tube lens.
    source : str
        Where the maker says so. All looked at in December 2026.
    is_confirmed : bool
        False if no page of the maker's own gives that focal length: the form then says so.
    """

    name: str
    tube_lens_mm: float
    source: str
    is_confirmed: bool = True


MAKERS = (
    Maker(
        "Nikon",
        200.0,
        "Nikon glossary, CFI60 objective: microscope.healthcare.nikon.com/resources/glossary/"
        "cfi60-objective",
    ),
    Maker("Leica", 200.0, "Leica DMi1 instructions for use, technical description, f = 200 mm"),
    Maker(
        "Olympus / Evident",
        180.0,
        "Evident, focal distance and magnification of an objective: evidentscientific.com/en/learn/"
        "microscope/terms/focal-length",
    ),
    # No document of Zeiss's own was found that says which is theirs. Their page on infinity optics
    # lists 164.5, 180, 200 and 250 mm as the usual ones; Thorlabs gives 165 mm for Zeiss
    Maker(
        "Zeiss",
        164.5,
        "Zeiss, basic principles of infinity optical systems (a list that names no maker)",
        is_confirmed=False,
    ),
    # Some of the objectives that Thorlabs sells are for 180 mm, and say so
    Maker("Thorlabs", 200.0, "Thorlabs, infinity-corrected tube lenses, objectgroup_id=5834"),
    Maker(
        "Mitutoyo",
        200.0,
        "Mitutoyo catalogue E14020, microscope units and objectives, tube lenses",
    ),
)
BY_NAME = {maker.name: maker for maker in MAKERS}


def is_from_objective(values: Values) -> bool:
    """True if the angle comes from an objective and its field, not typed."""
    return values[ANGLE_HOW] == FROM_OBJECTIVE


def objective_focal_mm(values: Values) -> float:
    """The focal length of the objective."""
    return BY_NAME[values[MAKER]].tube_lens_mm / values[MAGNIFIES]


def largest_angle_deg(values: Values, typed: str = "angle_deg") -> float:
    """The largest angle of the light behind the objective, from either way of giving it;
    ``typed`` is the box of the angle itself."""
    if not is_from_objective(values):
        return values[typed]
    return math.degrees(math.atan(0.5 * values[FIELD_MM] / objective_focal_mm(values)))


def tube_lens_mm(values: Values) -> float | None:
    """The focal length of the maker's own tube lens; None where no maker is given."""
    return BY_NAME[values[MAKER]].tube_lens_mm if is_from_objective(values) else None


def back_aperture_mm(values: Values) -> float | None:
    """The diameter of the back aperture if the numerical aperture was typed, else None."""
    if not is_from_objective(values) or not values[NA]:
        return None
    return round(2.0 * values[NA] * objective_focal_mm(values), 1)


def back_aperture_boxes(
    key: str, start_mm: float, limits: tuple[float, float], na: float = 0.0
) -> tuple[Box, Box]:
    """The back aperture, and the numerical aperture that it can be worked out from (``na`` to start
    with; 0: not given)."""
    return (
        replace(number(key, start_mm, " mm", limits, 1), follows=back_aperture_mm),
        replace(
            number(
                NA,
                na,
                "",
                (0.0, 1.7),
                2,
                text="or from NA",
                tip="The objective's numerical aperture",
                empty="not given",
            ),
            shown=is_from_objective,
        ),
    )


def back_aperture_words(values: Values) -> str:
    """The words beside the back aperture."""
    if back_aperture_mm(values) is None:
        return "of the objective"
    return "2 \u00d7 NA \u00d7 focal length, until you type it"


def objective_words(values: Values) -> str:
    """The words beside the objective: what is taken from it."""
    maker = BY_NAME[values[MAKER]]
    focal = f"f = {objective_focal_mm(values):.2f} mm"
    if not maker.is_confirmed:
        return f"{maker.tube_lens_mm:g} mm tube lens: not confirmed by {maker.name}"
    return f"{focal}: nothing else of it is used"


def unconfirmed_words(values: Values) -> list[tuple[str, str]]:
    """For a form's outlook: that a maker's tube lens is an assumption, where it is one."""
    maker = BY_NAME[values[MAKER]]
    if maker.is_confirmed or not is_from_objective(values):
        return []
    return [
        (
            f"A {maker.name} tube lens is taken to be {maker.tube_lens_mm:g} mm",
            f"We found no page of {maker.name}'s that says so. The objective's magnification is for "
            "that lens: if yours differs, give the largest angle instead.",
        )
    ]


def magnification_words(values: Values, focal_mm: float) -> str:
    """What the objective magnifies with a tube lens that is not its maker's; empty with that."""
    own_mm = tube_lens_mm(values)
    if own_mm is None or abs(focal_mm / own_mm - 1.0) < 1e-3:
        return ""
    return f"magnifies {focal_mm / objective_focal_mm(values):.3g}\u00d7 with this"


def asked_words(values: Values) -> str:
    """The angle in the line that says what was asked."""
    angle = f"up to {largest_angle_deg(values):.3g}\u00b0"
    if not is_from_objective(values):
        return angle
    return f"{values[MAKER]} {values[MAGNIFIES]:g}\u00d7, field {values[FIELD_MM]:g} mm ({angle})"


def angle_rows(typed: Row, magnifies: float = 10.0, field_mm: float = 2.0) -> tuple[Row, Row, Row]:
    """The rows of the angle: how it is given, the objective, and the field of view. ``typed`` is
    the form's row with the angle as a number, which is shown for
    "as an angle"; ``magnifies`` and ``field_mm`` are the objective to start with."""
    how = Box(
        ANGLE_HOW,
        CHOICE,
        FROM_OBJECTIVE,
        choices=((FROM_OBJECTIVE, FROM_OBJECTIVE), (AS_ANGLE, AS_ANGLE)),
        tip="How you give it",
    )
    boxes = tuple(
        replace(box, shown=lambda values: not is_from_objective(values)) for box in typed.boxes
    )
    names = tuple((maker.name, maker.name) for maker in MAKERS)
    return (
        replace(typed, boxes=(how, *boxes)),
        Row(
            OBJECTIVE,
            "Objective",
            (
                Box(MAKER, CHOICE, MAKERS[0].name, choices=names, tip=MAKER_TIP),
                number(MAGNIFIES, magnifies, "\u00d7", (0.5, 200.0), 1, tip="Its magnification"),
            ),
            shown=is_from_objective,
            held=EXACTLY,
        ),
        Row(
            FIELD,
            "Field of view",
            (number(FIELD_MM, field_mm, " mm", (0.01, 60.0), 2, tip="At the sample"),),
            "at the sample: the largest width that must be sharp, a camera's diagonal",
            shown=is_from_objective,
            held=UP_TO,
        ),
    )
