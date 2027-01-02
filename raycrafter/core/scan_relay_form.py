"""The form of the search for a scan lens and a tube lens together (#593), as those of
``search_forms``. It makes the forms of two searches, which differ in what the light goes to:

- an objective, which gives the back aperture and, with the field of view, the scan angle; how much
  wider the laser is made follows;
- a next scanning mirror: the beam's width on it is given, and the scan angle.

The values say which of the two they are for (``onto_mirror``). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.build_limits import FROM_SCANNER, limit_rows
from raycrafter.core.found_on_bench import SHORTEST, BenchObjective, objective_for
from raycrafter.core.relay_request import PLAIN
from raycrafter.core.relay_to_buy import SAME_MAGNIFICATION
from raycrafter.core.search_form import (
    AT_LEAST,
    AT_MOST,
    CHOICE,
    EITHER_SIDE,
    EXACTLY,
    JOINED,
    NUMBER,
    UP_TO,
    Box,
    Family,
    Row,
    SearchForm,
    Values,
    number,
    wavelengths_of,
)
from raycrafter.core.search_forms import (
    BACK_APERTURE,
    BEAM_DIAMETER,
    FOCAL_PLANE,
    LARGEST_SCAN_DEG,
    LASER_NM,
    MIRROR_RELAY,
    PULSE,
    SCAN_AND_TUBE,
    bow_row,
    coating_row,
    colours_row,
    colours_words,
    flat_words,
    focal_plane_row,
    focal_plane_words,
    in_words,
    lens_number_words,
    maker_words,
    makers_row,
    profile_box,
    profile_words,
    pulse_row,
    shared_hints,
    shared_problem,
    time_words,
)
from raycrafter.core.search_limits import BEHIND
from raycrafter.core.search_objective import (
    ANGLE,
    FIELD,
    OBJECTIVE,
    angle_rows,
    back_aperture_boxes,
    is_from_objective,
    largest_angle_deg,
    objective_focal_mm,
    objective_words,
    unconfirmed_words,
)
from raycrafter.core.search_scanners import (
    angle_within_reach,
    scanner_choices,
    scanner_row,
)
from raycrafter.core.search_sketch import IMAGE, Sketch, SketchPlane, add_space, scan_and_tube

RELAY_MINUTES = "6 to 40 minutes"  # six lenses: 6 for one wavelength with three workers, 39 for a range with none
RELAY_MINUTES_ANY_COATING = "up to 70 minutes"  # 65, where the same with coatings took 45

RELAYS = Family(
    "Optical relays",
    "A scan lens and a tube lens in one: into an objective, or from one scan mirror onto the next.",
    "What to relay",
    (
        (SCAN_AND_TUBE, "scan and tube lens, into an objective"),
        (MIRROR_RELAY, "one scan mirror onto the next"),
    ),
)
RELAY_ROOM, WANDER = "room", "wander"
# Designs beside those found that have a row in the list and no tile above it, which has no room. Past
# searches have a symmetric one there; now it is one of the designs found
SYMMETRIC_KEY, PLOSSLS_KEY, TWICE_KEY = "symmetric", "plossls", "scan lens twice"
LIST_ONLY_KEYS = (SYMMETRIC_KEY, PLOSSLS_KEY, TWICE_KEY)
ROOM_TO_OBJECTIVE_MM, ROOM_TO_MIRROR_MM = 50.0, 18.0
# What the engine allows for the values that the forms start with
LONGEST_TO_OBJECTIVE_MM, LONGEST_TO_MIRROR_MM = 750.0, 500.0


def onto_mirror(values: Values) -> bool:
    """True if the light goes onto a next scanning mirror, not into an objective: only that form
    asks for the beam's width there. Values kept from when one form served both have the rows of
    both, and "goes_to" says which counts."""
    return "next_mm" in values and values.get("goes_to", "mirror") == "mirror"


def by_objective(values: Values) -> bool:
    """True if the scan angle comes from the objective and its field of view."""
    return not onto_mirror(values) and is_from_objective(values)


def light_goes_onto_mm(values: Values) -> float:
    """The diameter of what the light is to fill: the back aperture, or the beam on the next
    mirror."""
    return values["next_mm"] if onto_mirror(values) else values["back_mm"]


def _angle_rows(to_mirror: bool) -> tuple[Row, ...]:
    """The rows of the scan angle: typed, or from the objective where there is one."""
    typed = Row(
        ANGLE,
        "Scan angle",
        (
            replace(
                number("angle_deg", 13.0, "\u00b0", (0.5, LARGEST_SCAN_DEG), 1, sign=EITHER_SIDE),
                follows=angle_within_reach(13.0),
            ),
        ),
        held=UP_TO,
    )
    return (typed,) if to_mirror else angle_rows(typed, magnifies=16.0, field_mm=1.1)


def _goal_row(to_mirror: bool) -> Row:
    """What the light is to fill: the back aperture, or the beam's width on the next mirror."""
    if not to_mirror:
        boxes = back_aperture_boxes("back_mm", 20.0, (1.0, 60.0), na=0.8)
        return Row("back", BACK_APERTURE, boxes, held=EXACTLY)
    return Row(
        "next",
        "Beam on the next mirror",
        (
            number("next_mm", 4.0, " mm", (0.2, 50.0), 1),
            Box(
                "next_mirror",
                CHOICE,
                PLAIN,
                choices=(*scanner_choices(), (PLAIN, "plain mirror")),
                text="on a",
                tip="The next scanning mirror",
            ),
        ),
        held=EXACTLY,
        words_below=True,
    )


def _minutes(values: Values) -> str:
    """About how long the search takes."""
    return RELAY_MINUTES_ANY_COATING if values["any_coating"] else RELAY_MINUTES


def widened(values: Values) -> float:
    """How many times wider the relay makes the laser: what fills the back aperture."""
    return light_goes_onto_mm(values) / values["beam_mm"]


def keeps_width(values: Values) -> bool:
    """True if the beam is as wide on the next mirror as on the first, as far as the search goes by: only
    then does it look at symmetric relays and at one scan lens bought twice."""
    return abs(widened(values) - 1.0) <= SAME_MAGNIFICATION


def enlarged_words(values: Values) -> str:
    """What a relay between mirrors does to the beam's width, in a few words."""
    if keeps_width(values):
        return "keeps the beam's width (1:1)"
    if widened(values) < 1.0:  # refused: these searches only keep or enlarge the beam
        return "narrower than on the first mirror"
    return f"enlarges the beam {widened(values):.3g}\u00d7"


def width_outlook(values: Values) -> tuple[str, str]:
    """The same as a heading, and what follows from it."""
    words = enlarged_words(values)
    heading = f"{words[0].upper()}{words[1:]}"
    if keeps_width(values):
        return heading, "To enlarge it, ask for a wider beam on the next mirror."
    if widened(values) < 1.0:
        return heading, "This search only keeps the beam's width or enlarges it."
    return heading, (
        f"From {values['beam_mm']:g} mm on the first mirror to {values['next_mm']:g} mm on the next. "
        "Symmetric relays, and two of one pre-built scan lens, only work 1:1: to see those too, set both "
        "beams to the same width."
    )


def angle_at_mirror_deg(values: Values) -> float:
    """The largest angle of the laser at the scanning mirror, from either way of giving it."""
    if not by_objective(values):
        return values["angle_deg"]
    # The angle at the objective grows as the light narrows
    slope = widened(values) * math.tan(math.radians(largest_angle_deg(values)))
    return math.degrees(math.atan(slope))


def objective_of(values: Values) -> BenchObjective:
    """The objective that a design gets on the bench."""
    given = objective_focal_mm(values) if by_objective(values) else None
    slope = math.tan(math.radians(angle_at_mirror_deg(values))) / widened(values)
    return objective_for(light_goes_onto_mm(values), given, math.degrees(math.atan(slope)))


def too_wide_words(values: Values) -> str:
    """That the back aperture is too wide for the objective's focal length, where it is."""
    objective = objective_of(values)
    if objective.chosen != SHORTEST:
        return ""
    return f"; on the bench f = {objective.focal_length_mm:.4g} mm, the shortest for it in air"


def asked_in_words(values: Values) -> str:
    """What is asked for, in one line."""
    return (
        f"beam diameter {values['beam_mm']:g} mm ({profile_words(values)}) at "
        f"\u00b1{angle_at_mirror_deg(values):.3g}\u00b0 "
        f"onto {light_goes_onto_mm(values):g} mm"
        f"{f' on the next mirror ({enlarged_words(values)})' if onto_mirror(values) else ''}, {in_words(values)}"
        f"{flat_words(values)}"
    )


def scan_and_tube_form(
    longest_mm: Callable[[Values], float | None] | None = None, to_mirror: bool = False
) -> SearchForm:
    """A scan lens and a tube lens chosen as one system.

    Parameters
    ----------
    longest_mm : callable, optional
        Gives the length to start with for the other values.
    to_mirror : bool
        True for the search onto a next scanning mirror, False for that into an objective.
    """

    def sketch(values: Values) -> Sketch:
        ratio = widened(values)
        # Drawn longer where the room asked for in front or behind needs it: the scanner and the
        # objective are in the outer focal planes of the two
        middle_mm = 80.0 if onto_mirror(values) else 50.0  # of what the search looks through
        if onto_mirror(values):
            middle_mm = min(middle_mm, values["longest"] / (2.2 * (1.0 + ratio)))
        scan_f_mm = max(
            min(middle_mm, 250.0 / ratio), values["to_lens_mm"], 1.1 * values["room_mm"] / ratio
        )
        drawn = scan_and_tube(
            values["beam_mm"],
            angle_at_mirror_deg(values),
            scan_f_mm,
            ratio * scan_f_mm,
            1,  # how many are in each is for the search to say
            None if onto_mirror(values) else objective_of(values).focal_length_mm,
            "next mirror" if onto_mirror(values) else "",
        )
        focus = SketchPlane(
            2.0 * scan_f_mm,
            1.12 * scan_f_mm * math.tan(math.radians(angle_at_mirror_deg(values))),
            IMAGE,
            "first focus",
        )
        end_z = drawn.spans[0].end
        drawn.planes.append(focus)
        add_space(drawn, BEHIND, values["room_mm"], end_z)
        return drawn

    def hints(values: Values) -> dict[str, str]:
        ratio = widened(values)
        slope = math.tan(math.radians(angle_at_mirror_deg(values))) / ratio
        place = "next mirror" if onto_mirror(values) else "objective"
        at_objective = f"\u00b1{math.degrees(math.atan(slope)):.2f}\u00b0 at the {place}"
        shows = f"\u00b1{angle_at_mirror_deg(values):.1f}\u00b0 at the mirror, "
        if onto_mirror(values):
            goal = {"next": enlarged_words(values)}
        else:
            goal = {
                "back": f"made {ratio:.3g}\u00d7 wider, to fill it{too_wide_words(values)}",
                OBJECTIVE: objective_words(values),
                FIELD: "at the sample: the width of the scan",
            }
        return {
            **shared_hints(values),
            **goal,
            FOCAL_PLANE: focal_plane_words(values),
            RELAY_ROOM: (
                "from the last glass: for the next mirror and its mount"
                if onto_mirror(values)
                else "from the last glass: for a dichroic and its cube"
            ),
            WANDER: (
                "of its width, on the next mirror, over the scan"
                if onto_mirror(values)
                else "of the back aperture, over the scan"
            ),
            ANGLE: (shows if by_objective(values) else "") + at_objective,
            "lenses": lens_number_words(
                values,
                6,
                "At most 3 in each.",
                "Fewer are less sharp.",
                _minutes,
            ),
        }

    def problem(values: Values) -> tuple[str, str]:
        if angle_at_mirror_deg(values) > LARGEST_SCAN_DEG:
            row = FIELD if by_objective(values) else ANGLE
            return row, f"More than \u00b1{LARGEST_SCAN_DEG:g}\u00b0 at the mirror"
        if light_goes_onto_mm(values) < values["beam_mm"]:
            row = "next" if onto_mirror(values) else "back"
            return row, "Narrower than the beam at the mirror: these two lenses make it wider"
        return shared_problem(values)

    def folded(values: Values) -> str:
        words = [maker_words(values)]
        words.append("any coating" if values["any_coating"] else "coated for these colours")
        words.append(f"up to {values['longest']:g} mm long")
        goal = "next mirror" if onto_mirror(values) else "objective"
        words.append(f"{values['room_mm']:g} mm to the {goal}")
        if values[PULSE]:
            words.append(f"pulses at most {values['stretched_fs']:g} fs")
        return ", ".join(words)

    return SearchForm(
        MIRROR_RELAY if to_mirror else SCAN_AND_TUBE,
        "Relay one scan mirror onto the next" if to_mirror else "Scan and tube lens together",
        (
            "Keeps a scanned laser still on the next mirror: a resonant scanner onto a galvo, say."
            if to_mirror
            else "Fills an objective's back aperture with a scanned laser that stays still there."
        ),
        rows=(
            scanner_row(4.0),
            Row(
                "beam",
                BEAM_DIAMETER,
                (number("beam_mm", 4.0, " mm", (0.2, 50.0), 1), profile_box()),
                "on the scanning mirror",
                held=EXACTLY,
            ),
            *_angle_rows(to_mirror),
            _goal_row(to_mirror),
            colours_row(LASER_NM),
            focal_plane_row(),
            Row(
                "lenses",
                "Lenses, at most",
                (
                    Box(
                        "most_lenses",
                        JOINED,
                        6,
                        choices=((4, "4"), (5, "5"), (6, "6")),
                        tip="The greatest number of lenses, scan lens and tube lens together",
                    ),
                ),
                words_below=True,
            ),
        ),
        more=(
            makers_row(),
            coating_row(),
            Row(
                "longest",
                "Longest design",
                (
                    Box(
                        "longest",
                        NUMBER,
                        LONGEST_TO_MIRROR_MM if to_mirror else LONGEST_TO_OBJECTIVE_MM,
                        " mm",
                        (1.0, 5000.0),
                        follows=longest_mm,
                        tip="At most",
                    ),
                ),
                f"from the scanner to the {'next mirror' if to_mirror else 'objective'}",
                held=AT_MOST,
            ),
            Row(
                RELAY_ROOM,
                "Room behind the lenses",
                (
                    number(
                        "room_mm",
                        ROOM_TO_MIRROR_MM if to_mirror else ROOM_TO_OBJECTIVE_MM,
                        " mm",
                        (1.0, 500.0),
                    ),
                ),
                held=AT_LEAST,
            ),
            Row(
                "to_lens",
                "Scanner to first lens",
                (number("to_lens_mm", 18.0, " mm", (1.0, 500.0)),),
                "room for the mirror and its mount",
                held=AT_LEAST,
            ),
            Row(
                WANDER,
                "Beam may move by",
                (number("wander_percent", 3.0, " %", (0.1, 20.0), 1),),
                held=AT_MOST,
            ),
            bow_row(),
            pulse_row(),
            *limit_rows(FROM_SCANNER),
        ),
        sketch=sketch,
        asked=asked_in_words,
        outlook=lambda values: [
            *([width_outlook(values)] if onto_mirror(values) else []),
            (
                "The two are chosen as one",
                "What one lens does wrong the other may put right. The best pair chosen one by "
                "one stands beside the result, and a pair that you can buy.",
            ),
            *([] if onto_mirror(values) else unconfirmed_words(values)),
            relay_colours_words(values),
            time_words(_minutes(values)),
        ],
        folded=folded,
        hints=hints,
        problem=problem,
        family=RELAYS,
    )


def relay_colours_words(values: Values) -> tuple[str, str]:
    """As ``colours_words``, for three wavelengths."""
    try:
        found = three_wavelengths(values)
    except ValueError:
        return colours_words(values)
    if len(found) < 3:
        return colours_words(values)
    named = f"{found[0]:g}, {found[1]:g} and {found[2]:g} nm"
    return (
        f"Looked at {named}",
        "Each in its own focus, and every two in one: choose above the results.",
    )


def three_wavelengths(values: Values) -> tuple[float, ...]:
    """The two ends of the range and its middle: a relay of six lenses takes long, and over the
    range of a laser the focus changes little between them."""
    found = wavelengths_of(values)
    return (found[0], found[len(found) // 2], found[-1]) if len(found) > 3 else found
