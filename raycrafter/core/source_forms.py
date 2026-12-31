"""The forms of the searches for light from a finite distance (#618): lenses that make the light of a
source parallel (``collimator_form``), and lenses that image an object at a magnification
(``imaging_form``). They share a card on the first page. The others are in ``search_forms``, whose
module docstring says what a form is for. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.build_limits import FROM_OBJECT, FROM_SOURCE, limit_rows
from raycrafter.core.search_form import (
    AT_LEAST,
    EXACTLY,
    UP_TO,
    Family,
    Row,
    SearchForm,
    Values,
    number,
    wavelengths_of,
)
from raycrafter.core.search_forms import (
    FOCAL_WITHIN,
    FREE_SPACE,
    SPACE_NAMES,
    VISIBLE_NM,
    coating_row,
    colours_row,
    colours_words,
    in_words,
    lens_number_words,
    lenses_row,
    longest_row,
    makers_row,
    pulse_row,
    shared_hints,
    shared_problem,
    shared_words,
    space_row,
    time_words,
    within_box,
)
from raycrafter.core.search_limits import BETWEEN
from raycrafter.core.search_sketch import (
    IMAGE,
    LIGHT_SOURCE,
    Sketch,
    SketchLens,
    SketchName,
    SketchPlane,
    SketchRay,
    SketchSpan,
    add_space,
    close_lenses,
    ray_through,
)

COLLIMATOR, IMAGING = "collimator", "imaging"
FINITE = Family(
    "Collimate or image a source",
    "Makes the light of a fibre or an LED parallel, or images an object at a magnification.",
    "What to do",
    (
        (COLLIMATOR, "make its light parallel"),
        (IMAGING, "image it at a magnification"),
    ),
)
SOURCE, SOURCE_NA, BEAM, ROOM = "source", "source_na", "beam", "room"
SOURCE_MM, NA = "source_mm", "aperture"
OBJECT, OBJECT_NA, MAGNIFICATION = "object", "object_na", "magnification"
OBJECT_MM = "object_mm"
ROOM_OBJECT, ROOM_IMAGE = "room_object", "room_image"
MOST_NA = 0.6  # spherical lenses do poorly long before
# A source this many times as wide as its light's diffraction spot spreads the beam more than
# diffraction does: what the lenses add is then compared with its width
WIDE_FROM = 2.0
LONGEST_SHARE, ROOM_SHARE = 1.5, 0.1  # of the focal length
MOST_FIELD_DEG = 30.0  # what the search takes, either side of the axis
ACROSS = (-1.0, -0.5, 0.0, 0.5, 1.0)


# --------------------------------------------------------------------- make light parallel


def focal_length_mm(values: Values) -> float:
    """The focal length that makes a beam of this width of light of this NA."""
    return 0.5 * values["beam_mm"] / values[NA]


def spot_mm(values: Values) -> float:
    """The width of the diffraction spot of light of the source's NA, at the middle colour."""
    wavelengths = wavelengths_of(values)
    return 1.22 * wavelengths[len(wavelengths) // 2] * 1e-6 / values[NA]


NO_BUILDS = (
    "No builds are simulated",
    "The figures are those of the design with every part in its place: parts off their places barely change "
    "them for so wide a source. The tolerance analysis says more once the design is on the bench.",
)


def is_wide(values: Values) -> bool:
    """True if the source's own width spreads the beam more than diffraction does."""
    return values[SOURCE_MM] > WIDE_FROM * spot_mm(values)


def source_spread_deg(values: Values) -> float:
    """The full angle that the source's width spreads the beam over, whatever the lenses."""
    return math.degrees(2.0 * math.atan(0.5 * values[SOURCE_MM] / focal_length_mm(values)))


def _minutes(values: Values) -> str:
    if is_wide(values):  # no simulated builds
        return "about 5 minutes" if values["most_lenses"] > 2 else "1 to 3 minutes"
    return "about 5 minutes" if values["most_lenses"] > 2 else "1 to 2 minutes"


def _collimator_sketch(values: Values) -> Sketch:
    focal = focal_length_mm(values)
    free_mm = values["free_mm"] if values[FREE_SPACE] else 0.0
    # Drawn as lenses that focus parallel light, and then turned round
    lenses = close_lenses(focal, 0.0, values["most_lenses"], free_mm)
    half_mm = 0.5 * values["beam_mm"]
    end = ray_through((-1.0, 1.0), 0.0, lenses, lenses[-1][0] + 1e-6)
    slope = (end[-1][1] - end[-2][1]) / (end[-1][0] - end[-2][0])
    source_z = lenses[-1][0] - end[-1][1] / slope
    turned = [(source_z - z, each) for z, each in reversed(lenses)]
    last_z = turned[-1][0]
    out_z = last_z + 0.6 * source_z
    high = 0.5 * values[SOURCE_MM]
    rays = [
        SketchRay(ray_through((0.0, height), share * abs(slope) * half_mm, turned, out_z), colour)
        for colour, height in enumerate((0.0, high, -high) if high else (0.0,))
        for share in ACROSS
    ]
    reach = [max(abs(ray.points[n + 1][1]) for ray in rays) for n in range(len(turned))]
    sketch = Sketch(
        rays=rays,
        lenses=[
            SketchLens(z, 1.15 * reached, diverging=each < 0.0)
            for (z, each), reached in zip(turned, reach, strict=True)
        ],
        planes=[SketchPlane(0.0, max(high, 0.15 * half_mm), LIGHT_SOURCE, "source")],
        names=[SketchName(last_z, out_z, 1.15 * max(reach), f"beam {values['beam_mm']:g} mm wide")],
    )
    if values[FREE_SPACE]:
        add_space(sketch, BETWEEN, free_mm, out_z)
    return sketch


def collimator_form() -> SearchForm:
    """Lenses that make the light of a fibre or an LED parallel."""

    def hints(values: Values) -> dict[str, str]:
        half_deg = math.degrees(math.asin(values[NA]))
        spread = "0: a point, or a single-mode fibre"
        if values[SOURCE_MM]:
            spread = f"it spreads the beam over {source_spread_deg(values):.2g}\u00b0"
        return {
            **shared_hints(values),
            SOURCE: spread,
            SOURCE_NA: f"it shines up to {half_deg:.0f}\u00b0 from the axis",
            BEAM: f"f = {focal_length_mm(values):.3g} mm makes it",
            "lenses": lens_number_words(
                values, 2, "A third lens helps a fast source.", "", _minutes
            ),
        }

    def problem(values: Values) -> tuple[str, str]:
        row, why = shared_problem(values)
        if row:
            return row, why
        focal = focal_length_mm(values)
        if 0.5 * source_spread_deg(values) > MOST_FIELD_DEG:
            return SOURCE, f"Too wide for f = {focal:.3g} mm"
        if values["longest"] < 0.5 * focal:
            return "longest", f"Too short for f = {focal:.3g} mm"
        if values["room_mm"] >= values["longest"]:
            return ROOM, "There must be more length than room at the source"
        return "", ""

    def outlook(values: Values) -> list[tuple[str, str]]:
        if is_wide(values):
            first = (
                "The width of the source spreads the beam",
                f"By {source_spread_deg(values):.2g}\u00b0, whatever the lenses. The designs are "
                "compared by how little they add. A longer focal length spreads it less, and makes a "
                "wider beam.",
            )
        else:
            first = (
                "It says what to expect in practice too",
                "Lenses are never quite centred or spaced as drawn. Tolerancing works out each "
                "good design many times with the usual errors, and the list is in that order.",
            )
        lines = [first, colours_words(values), time_words(_minutes(values))]
        if is_wide(values):
            lines.insert(1, NO_BUILDS)
        if values[NA] > 0.3:
            lines.insert(
                1,
                (
                    "This source is fast",
                    "Aspheric lenses are not searched, and one of them may do as well here.",
                ),
            )
        return lines

    return SearchForm(
        COLLIMATOR,
        "Make the light of a source parallel",
        "From a fibre, an LED or a small spot.",
        rows=(
            Row(
                SOURCE,
                "Width of the source",
                (number(SOURCE_MM, 0.0, " mm", (0.0, 50.0), 3),),
                held=UP_TO,
            ),
            Row(
                SOURCE_NA,
                "NA of the source",
                (number(NA, 0.13, "", (0.01, MOST_NA), 2),),
                held=EXACTLY,
            ),
            Row(
                BEAM,
                "Beam diameter",
                (number("beam_mm", 10.0, " mm", (0.5, 100.0), 1), within_box(FOCAL_WITHIN, 5.0)),
            ),
            colours_row(VISIBLE_NM),
            lenses_row(3, 2),
        ),
        more=(
            makers_row(),
            coating_row(),
            _following(
                longest_row(58.0, "from the source to the last glass"),
                lambda values: _round_up(LONGEST_SHARE * focal_length_mm(values)),
            ),
            _following(
                Row(
                    ROOM,
                    "Room at the source",
                    (number("room_mm", 4.0, " mm", (0.0, 1000.0), 1),),
                    "from the source to the first glass",
                    held=AT_LEAST,
                ),
                lambda values: round(ROOM_SHARE * focal_length_mm(values), 1),
            ),
            space_row((BETWEEN,), 20.0, SPACE_NAMES),
            pulse_row(),
            *limit_rows(FROM_SOURCE, lambda values: not is_wide(values)),
        ),
        sketch=_collimator_sketch,
        asked=lambda values: (
            f"{_source_words(values)} of NA {values[NA]:g}, beam {values['beam_mm']:g} mm, "
            f"{in_words(values)}"
        ),
        outlook=outlook,
        folded=shared_words,
        hints=hints,
        problem=problem,
        family=FINITE,
    )


def _source_words(values: Values) -> str:
    return f"{values[SOURCE_MM]:g} mm source" if values[SOURCE_MM] else "point source"


def _round_up(length_mm: float) -> float:
    return math.ceil(length_mm)


def _following(row: Row, follows: Callable[[Values], float]) -> Row:
    """The row with its first box following other values until the user changes it."""
    first, *others = row.boxes
    return replace(row, boxes=(replace(first, follows=follows), *others))


# ------------------------------------------------------------- image at a magnification


def _imaging_minutes(values: Values) -> str:
    if values["most_lenses"] < 2:
        return "under a minute"
    if values["most_lenses"] > 2:
        return "3 to 5 minutes"
    return "2 to 4 minutes" if values["any_coating"] else "1 to 2 minutes"


def _imaging_sketch(values: Values) -> Sketch:
    """One lens, or two with parallel light between them, that image the object upside down. Of three,
    two stand together where the light is steepest."""
    times, free_mm = values[MAGNIFICATION], values["free_mm"] if values[FREE_SPACE] else 0.0
    two = values["most_lenses"] > 1
    between = max(1.15 * free_mm, 0.1 * values["longest"]) if two else 0.0
    # The distances of thin lenses; no longer than was asked, whatever the search will find
    object_mm = max(0.8 * values["longest"] - between, 0.2 * values["longest"]) / (1.0 + times)
    image_mm = times * object_mm
    if two:
        lenses = [(object_mm, object_mm), (object_mm + between, image_mm)]
    else:
        lenses = [(object_mm, object_mm * image_mm / (object_mm + image_mm))]
    if values["most_lenses"] > 2:
        at = 0 if times >= 1.0 else 1
        z, focal = lenses[at]
        step = 0.04 * values["longest"]
        half = step / 2.0
        # Two alike with this step between them have the focal length, to within what a sketch shows
        lenses[at : at + 1] = [(z - half, 2.0 * focal - half), (z + half, 2.0 * focal - half)]
    image_z = lenses[-1][0] + image_mm
    slope = math.tan(math.asin(values[NA]))
    high = 0.5 * values[OBJECT_MM]
    rays = []
    for colour, height in enumerate((0.0, -high, high) if high else (0.0,)):
        for share in ACROSS:
            towards = (share * slope * object_mm - height) / object_mm
            rays.append(SketchRay(ray_through((0.0, height), towards, lenses, image_z), colour))
    reach = [max(abs(ray.points[n + 1][1]) for ray in rays) for n in range(len(lenses))]
    least = 0.12 * max(reach)  # so that a point can be seen
    sketch = Sketch(
        rays=rays,
        lenses=[
            SketchLens(z, 1.15 * reached)
            for (z, _focal), reached in zip(lenses, reach, strict=True)
        ],
        planes=[
            SketchPlane(0.0, max(1.1 * high, least), LIGHT_SOURCE, "object"),
            SketchPlane(image_z, max(1.1 * times * high, least), IMAGE, "image"),
        ],
        spans=[SketchSpan(0.0, image_z, f"at most {values['longest']:g} mm")],
    )
    if values[FREE_SPACE]:
        add_space(sketch, BETWEEN, free_mm, image_z)
    return sketch


def imaging_form() -> SearchForm:
    """One to three lenses that image an object at a magnification."""

    def hints(values: Values) -> dict[str, str]:
        times = values[MAGNIFICATION]
        width = values[OBJECT_MM]
        half_deg = math.degrees(math.asin(values[NA]))
        return {
            **shared_hints(values),
            OBJECT: f"its image is {times * width:.3g} mm wide" if width else "0: a point",
            OBJECT_NA: f"takes in light up to {half_deg:.0f}\u00b0 from the axis",
            MAGNIFICATION: f"NA {values[NA] / times:.2g} at the image, which is upside down",
            "lenses": lens_number_words(
                values,
                2,
                "A third lens helps a wide object at a high NA.",
                "One lens has little to correct its errors with.",
                _imaging_minutes,
            ),
        }

    def problem(values: Values) -> tuple[str, str]:
        row, why = shared_problem(values)
        if row:
            return row, why
        if values[NA] >= values[MAGNIFICATION]:
            return MAGNIFICATION, "So small an image of light of this NA cannot be made"
        if values["room_object_mm"] + values["room_image_mm"] >= values["longest"]:
            return "longest", "Not longer than the room at the object and at the image"
        if values[FREE_SPACE] and values["most_lenses"] < 2:
            return FREE_SPACE, "It takes two lenses to have a space between them"
        return "", ""

    def outlook(values: Values) -> list[tuple[str, str]]:
        wavelengths = wavelengths_of(values)
        spot_um = 0.61 * wavelengths[len(wavelengths) // 2] * 1e-3 / values[NA]
        return [
            (
                f"The finest detail is about {spot_um:.2g} \u00b5m",
                "On the object, by the NA alone and with perfect lenses. A wide object at a high NA is "
                "hard for so few lenses: ask for no more of either than you need.",
            ),
            (
                "The light goes through the middle of the first lens",
                "From every point of the object. There is no separate aperture stop.",
            ),
            colours_words(values),
            time_words(_imaging_minutes(values)),
        ]

    return SearchForm(
        IMAGING,
        "Image an object at a magnification",
        "With one to three lenses, upside down.",
        rows=(
            Row(
                OBJECT,
                "Width of the object",
                (number(OBJECT_MM, 2.0, " mm", (0.0, 100.0), 2),),
                held=UP_TO,
            ),
            Row(
                OBJECT_NA,
                "NA at the object",
                (number(NA, 0.05, "", (0.005, MOST_NA), 3),),
                held=EXACTLY,
            ),
            Row(
                MAGNIFICATION,
                "Magnification",
                (number(MAGNIFICATION, 2.0, "\u00d7", (0.05, 20.0), 2),),
                held=EXACTLY,
            ),
            colours_row(VISIBLE_NM),
            lenses_row(3, 2),
        ),
        more=(
            makers_row(),
            coating_row(),
            longest_row(300.0, "from the object to the image"),
            Row(
                ROOM_OBJECT,
                "Room at the object",
                (number("room_object_mm", 20.0, " mm", (0.1, 1000.0), 1),),
                "from the object to the first glass",
                held=AT_LEAST,
            ),
            Row(
                ROOM_IMAGE,
                "Room at the image",
                (number("room_image_mm", 20.0, " mm", (0.1, 1000.0), 1),),
                "from the last glass to the image",
                held=AT_LEAST,
            ),
            space_row((BETWEEN,), 20.0, SPACE_NAMES),
            pulse_row(),
            *limit_rows(FROM_OBJECT),
        ),
        sketch=_imaging_sketch,
        asked=lambda values: (
            f"{_object_words(values)} at {values[MAGNIFICATION]:g}\u00d7, NA {values[NA]:g}, "
            f"{in_words(values)}"
        ),
        outlook=outlook,
        folded=shared_words,
        hints=hints,
        problem=problem,
        family=FINITE,
    )


def _object_words(values: Values) -> str:
    return f"{values[OBJECT_MM]:g} mm object" if values[OBJECT_MM] else "point object"
