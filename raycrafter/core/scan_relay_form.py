"""The form of the search for a scan lens and a tube lens together (#593), as those of
``search_forms``. The objective gives the back aperture and, with the field of view, the scan
angle; how much wider the laser is made follows. The light may go onto a next scanning mirror
instead (``onto_mirror``): the beam's width on it is then given, and the scan angle. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.found_on_bench import SHORTEST, BenchObjective, objective_for
from raycrafter.core.relay_request import PLAIN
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
    Row,
    SearchForm,
    Values,
    number,
    wavelengths_of,
)
from raycrafter.core.search_forms import (
    BACK_APERTURE,
    BEAM_DIAMETER,
    LARGEST_SCAN_DEG,
    LASER_NM,
    PULSE,
    SCAN_AND_TUBE,
    coating_row,
    colours_row,
    colours_words,
    in_words,
    lens_number_words,
    maker_words,
    makers_row,
    pulse_row,
    scanner_row,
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
from raycrafter.core.search_sketch import IMAGE, Sketch, SketchPlane, add_space, scan_and_tube
from raycrafter.lenscatalog.scanners import load_scanners

RELAY_MINUTES = "20 to 40 minutes"  # measured with six lenses in December 2026: 24 to 39
RELAY_MINUTES_ANY_COATING = "up to 70 minutes"  # 65, where the same with coatings took 45

RELAY_ROOM, WANDER = "room", "wander"
GOES_TO, TO_OBJECTIVE, TO_MIRROR = "goes_to", "objective", "mirror"  # what the light goes to
ROOM_TO_OBJECTIVE_MM, ROOM_TO_MIRROR_MM = 50.0, 18.0


def onto_mirror(values: Values) -> bool:
    """True if the light goes onto a next scanning mirror, not into an objective."""
    return values[GOES_TO] == TO_MIRROR


def by_objective(values: Values) -> bool:
    """True if the scan angle comes from the objective and its field of view."""
    return not onto_mirror(values) and is_from_objective(values)


def light_goes_onto_mm(values: Values) -> float:
    """The diameter of what the light is to fill: the back aperture, or the beam on the next
    mirror."""
    return values["next_mm"] if onto_mirror(values) else values["back_mm"]


def _angle_rows() -> tuple[Row, ...]:
    """The rows of the scan angle: typed, or from the objective where there is one."""
    typed = Row(
        ANGLE,
        "Scan angle",
        (number("angle_deg", 13.0, "\u00b0", (0.5, LARGEST_SCAN_DEG), 1, sign=EITHER_SIDE),),
        held=UP_TO,
    )
    how, *from_objective = angle_rows(typed, magnifies=16.0, field_mm=1.1)
    way, angle = how.boxes
    boxes = (
        replace(way, shown=lambda values: not onto_mirror(values)),
        replace(angle, shown=lambda values: not by_objective(values)),
    )
    return (
        replace(how, boxes=boxes),
        *(replace(row, shown=by_objective) for row in from_objective),
    )


def _goal_rows() -> tuple[Row, Row]:
    """What the light is to fill: the back aperture, or the beam's width on the next mirror."""
    scanners = tuple((name, name) for name, entry in load_scanners().items() if not entry.is_pair)
    return (
        Row(
            "back",
            BACK_APERTURE,
            back_aperture_boxes("back_mm", 20.0, (1.0, 60.0), na=0.8),
            held=EXACTLY,
            shown=lambda values: not onto_mirror(values),
        ),
        Row(
            "next",
            "Beam on the next mirror",
            (
                number("next_mm", 4.0, " mm", (0.2, 50.0), 1),
                Box(
                    "next_mirror",
                    CHOICE,
                    PLAIN,
                    choices=((PLAIN, "another"), *scanners),
                    text="on a",
                    tip="The next scanning mirror",
                ),
            ),
            held=EXACTLY,
            shown=onto_mirror,
        ),
    )


def _minutes(values: Values) -> str:
    """About how long the search takes."""
    return RELAY_MINUTES_ANY_COATING if values["any_coating"] else RELAY_MINUTES


def widened(values: Values) -> float:
    """How many times wider the relay makes the laser: what fills the back aperture."""
    return light_goes_onto_mm(values) / values["beam_mm"]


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


def scan_and_tube_form(longest_mm: Callable[[Values], float | None] | None = None) -> SearchForm:
    """A scan lens and a tube lens chosen as one system. ``longest_mm`` gives the length to start
    with for the other values."""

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
        return {
            **shared_hints(values),
            "back": f"made {ratio:.3g}\u00d7 wider, to fill it{too_wide_words(values)}",
            "next": f"made {ratio:.3g}\u00d7 as wide",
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
            OBJECTIVE: objective_words(values),
            FIELD: "at the sample: the width of the scan",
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
        SCAN_AND_TUBE,
        "Scan and tube lens together",
        "Fills an objective's back aperture, or the next mirror, with a scanned laser that stays "
        "still there.",
        rows=(
            scanner_row(),
            Row(
                "beam",
                BEAM_DIAMETER,
                (number("beam_mm", 4.0, " mm", (0.2, 50.0), 1),),
                "on the scanning mirror",
                held=EXACTLY,
            ),
            Row(
                GOES_TO,
                "The light goes to",
                (
                    Box(
                        GOES_TO,
                        CHOICE,
                        TO_OBJECTIVE,
                        choices=((TO_OBJECTIVE, "an objective"), (TO_MIRROR, "the next mirror")),
                        tip="What the two lenses image the scanner onto",
                    ),
                ),
            ),
            *_angle_rows(),
            *_goal_rows(),
            colours_row(LASER_NM),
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
                        750.0,
                        " mm",
                        (1.0, 5000.0),
                        follows=longest_mm,
                        tip="At most",
                    ),
                ),
                "from the scanner to the objective or the next mirror",
                held=AT_MOST,
            ),
            Row(
                RELAY_ROOM,
                "Room behind the lenses",
                (
                    replace(
                        number("room_mm", ROOM_TO_OBJECTIVE_MM, " mm", (1.0, 500.0)),
                        follows=lambda values: (
                            ROOM_TO_MIRROR_MM if onto_mirror(values) else ROOM_TO_OBJECTIVE_MM
                        ),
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
            pulse_row(),
        ),
        sketch=sketch,
        asked=lambda values: (
            f"beam diameter {values['beam_mm']:g} mm at \u00b1{angle_at_mirror_deg(values):.3g}\u00b0 "
            f"onto {light_goes_onto_mm(values):g} mm"
            f"{' on the next mirror' if onto_mirror(values) else ''}, {in_words(values)}"
        ),
        outlook=lambda values: [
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
    return f"Looked at {named}", "All are judged in one focus, at every angle."


def three_wavelengths(values: Values) -> tuple[float, ...]:
    """The two ends of the range and its middle: a relay of six lenses takes long, and over the
    range of a laser the focus changes little between them."""
    found = wavelengths_of(values)
    return (found[0], found[len(found) // 2], found[-1]) if len(found) > 3 else found
