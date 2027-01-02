"""The forms of the searches for lenses (#593): tube lens, scan lens, beam expander, light
onto a small detector. A scan lens and a tube lens together, into an objective or onto a next scanning
mirror, are in ``scan_relay_form``, and a better lens for the present design is in ``better_lens_form``.

The people who fill them in build microscopes and need not know optics. So a form asks few things,
in their words, each with a starting value; the words beside a value say what it means for them
(an angle is also given as the size of the image). What all searches can be limited by is the same
rows everywhere, folded away: whose lenses, coatings, lengths, a space to keep free
(``space_row``), and how much a short pulse may be stretched (``pulse_row``).

``search_form`` says what a form is made of. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import replace

from raycrafter.core.build_limits import FROM_BEAM, FROM_OBJECTIVE, FROM_SCANNER, limit_rows
from raycrafter.core.collection_scene import (
    BEFORE_CUBES,
    BEFORE_DETECTOR,
    BEHIND_CUBES,
    MOST_LENS_SLOTS,
)
from raycrafter.core.detector import changed_detector
from raycrafter.core.detector_parts import detector_parts, own_plain
from raycrafter.core.focal_bow import LARGE_BOW_UM, OBJECTIVE_MM
from raycrafter.core.scan_lens_request import MOST_LENSES as MOST_SCAN_LENSES
from raycrafter.core.scan_lens_request import ScanLensRequest
from raycrafter.core.scanner_parts import part_beam_fill
from raycrafter.core.search_form import (
    AT_LEAST,
    AT_MOST,
    CHOICE,
    EITHER_SIDE,
    EXACTLY,
    FROM_NM,
    HOUSING,
    JOINED,
    LONGEST_WAVELENGTH_NM,
    SHORTEST_WAVELENGTH_NM,
    TICK,
    TO_NM,
    UP_TO,
    WITHIN,
    Box,
    Row,
    SearchForm,
    Values,
    number,
    wavelengths_of,
)
from raycrafter.core.search_limits import BEFORE, BEHIND, BETWEEN, greatest_gdd_fs2
from raycrafter.core.search_objective import (
    ANGLE,
    FIELD,
    angle_rows,
    asked_words,
    back_aperture_boxes,
    back_aperture_words,
    is_from_objective,
    largest_angle_deg,
    magnification_words,
    objective_words,
    tube_lens_mm,
    unconfirmed_words,
)
from raycrafter.core.search_pupil import EVEN, GAUSSIAN
from raycrafter.core.search_scanners import angle_within_reach, scanner_row
from raycrafter.core.search_sketch import (
    MIRROR,
    REAR_FOCAL_PLANE,
    Sketch,
    add_space,
    close_lenses,
    expander,
    focusing_lens,
    telecentric_lenses,
)
from raycrafter.core.state import Detector
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.optomech import part_numbers

# The searches, in the order of the first page, and the one that is not on it
TUBE_LENS, SCAN_LENS, EXPANDER = "tube lens", "scan lens", "beam expander"
SCAN_AND_TUBE = "scan and tube lens"  # into an objective
MIRROR_RELAY = "mirror relay"  # the same two lenses, onto a next scanning mirror
PHANTOM_INTO_GUIDE = "phantom into guide"  # the same light, into a light guide with no cube
PHANTOM_PATH = "phantom path"  # from the tissue phantom and the objective on the bench
ONTO_DETECTOR, BETTER_LENS = "onto detector", "better lens"  # the first from a light guide

NO_PREFERENCE = ""
TOGETHER, ONE_BY_ONE = True, False
USUAL_DETECTOR, OWN_DETECTOR = "PDA45", "own"
FREE_SPACE, PULSE = "free_space", "pulse"  # the rows of the two shared limits
SPACE_NAMES = {
    BEFORE: "before the first lens",
    BETWEEN: "between two lenses",
    BEHIND: "behind the last lens",
}
DETECTOR_SPACE_NAMES = {
    BEFORE_DETECTOR: "in front of the detector",
    BEFORE_CUBES: "before the first cube",
    BEHIND_CUBES: "behind the last cube",
}
COLOURS = "colours"  # the row of the wavelengths
SCANNED_FIELD = "field_mm"  # its width in the tissue
VISIBLE_NM, LASER_NM = (450.0, 650.0), (920.0, 1040.0)  # the ranges the forms start with
ANY_CUBE = "any"
USUAL_CUBE = "DFM1/M"


# ------------------------------------------------------------------- shared rows


def profile_box() -> Box:
    """How a laser beam is lit across. Searches of before #632 were all judged in even light."""
    return Box(
        BEAM_PROFILE,
        CHOICE,
        GAUSSIAN,
        choices=((GAUSSIAN, "at 1/e\u00b2, Gaussian"), (EVEN, "evenly lit")),
        tip="The beam's profile",
        before=lambda _values: EVEN,
    )


def profile_of(values: Values) -> str:
    """The profile asked for."""
    return str(values.get(BEAM_PROFILE, EVEN))


def profile_words(values: Values) -> str:
    """The profile in the line of what is asked, and how the beam fills the scanner."""
    kind = "Gaussian" if profile_of(values) == GAUSSIAN else "evenly lit"
    return ", ".join(filter(None, [kind, fill_words(values)]))


def fill_words(values: Values) -> str:
    """How the beam fills the scanner chosen, as the bench has it (#635); "" with none."""
    if not values.get("scanner"):
        return ""
    fill = part_beam_fill(values["scanner"], values["beam_mm"], profile_of(values))
    if fill is None:
        return ""
    return f"fill {fill.fill_percent} %, power {fill.power_percent} %"


def colours_row(range_nm: tuple[float, float], together: bool | None = None) -> Row:
    """The range of wavelengths and, unless ``together`` is None, whether they are used at the
    same time, with that to start with."""
    limits = (SHORTEST_WAVELENGTH_NM, LONGEST_WAVELENGTH_NM)
    first, last = range_nm
    boxes = [
        number(FROM_NM, first, " nm", limits, text="from", tip="The shortest wavelength"),
        number(TO_NM, last, " nm", limits, text="to", tip="The longest wavelength"),
    ]
    if together is not None:
        boxes.append(
            Box(
                "together",
                CHOICE,
                together,
                choices=((TOGETHER, "at the same time"), (ONE_BY_ONE, "one after another")),
                tip="How they are used",
            )
        )
    return Row(COLOURS, "Wavelengths", tuple(boxes))


def uses_words(values: Values) -> tuple[str, str]:
    """``colours_words`` where the results say what each use of the wavelengths gives (#636)."""
    heading, words = colours_words(values)
    if values[FROM_NM] == values[TO_NM]:
        return heading, words
    return heading, "Each in its own focus, and every two in one: choose above the results."


def colours_words(values: Values) -> tuple[str, str]:
    """At which wavelengths the range is looked at, or what it means that there is only one: a
    heading and a sentence for a form's outlook."""
    if values[FROM_NM] == values[TO_NM]:
        words = "Colours are not corrected: light of another wavelength may be out of focus."
        return "Only one wavelength", words
    try:
        found = wavelengths_of(values)
    except ValueError:
        return "The range is not right yet", "The second wavelength must be the longer one."
    named = f"{', '.join(f'{each:g}' for each in found[:-1])} and {found[-1]:g} nm"
    words = "The focus moves smoothly from one to the next."
    return f"Looked at {named}", words


def lenses_row(
    most: int,
    start: int,
    fewest: int = 1,
    refused: Callable[[Values], dict[int, str]] | None = None,
) -> Row:
    """The greatest number of lenses."""
    return Row(
        "lenses",
        "Lenses, at most",
        (
            Box(
                "most_lenses",
                JOINED,
                start,
                choices=tuple((count, str(count)) for count in range(fewest, most + 1)),
                tip="The greatest number of lenses",
                refused=refused,
            ),
        ),
        words_below=True,
    )


def lens_number_words(
    values: Values, usual: int, more: str, fewer: str, minutes: Callable[[Values], str]
) -> str:
    """The line under the number of lenses: what is usual, and what another number costs.

    Parameters
    ----------
    values : dict
    usual : int
        The number to start with.
    more, fewer : str
        What more lenses than that do, and what a design with fewer lacks.
    minutes : callable
        How long the search takes, from the values.
    """
    most = values["most_lenses"]
    start = minutes({**values, "most_lenses": usual})
    if most == usual:
        fewer_too = ": the best with fewer is shown too" if usual > 2 else ""
        return f"{usual} is a good start{fewer_too}. {more}"
    here = minutes(values)
    time = f"{here[0].upper()}{here[1:]}" + (
        f"; with {usual} lenses {start}" if here != start else ""
    )
    return f"{more if most > usual else fewer} {time}."


def makers_row() -> Row:
    """Whose lenses may be used, and whose are preferred."""
    makers = (thorlabs.VENDOR_NAME, edmund_optics.VENDOR_NAME)
    return Row(
        "makers",
        "Lenses from",
        (
            Box("thorlabs", TICK, True, text=makers[0]),
            Box("edmund", TICK, True, text=makers[1]),
            Box(
                "preferred",
                CHOICE,
                NO_PREFERENCE,
                choices=(
                    (NO_PREFERENCE, "no preference"),
                    (makers[0], f"rather {makers[0]}"),
                    (makers[1], f"rather {makers[1]}"),
                ),
                tip="The other maker's lens only where it is clearly better",
            ),
        ),
    )


def coating_row() -> Row:
    """Coatings made for the light, or any."""
    return Row(
        "coating",
        "Coatings",
        (
            Box(
                "any_coating",
                CHOICE,
                False,
                choices=((False, "made for these colours"), (True, "any, or none")),
                tip="Which coatings are taken",
            ),
        ),
        hint="any takes longer to search, and loses more light",
    )


# Whether the field has to be flat (#646)
USED_FOR, FOR_CAMERA, FOR_SCANNING = "used_for", "camera", "scanning"
FOCAL_PLANE, FLAT_FIELD = "focal_plane", "flat_field"
LARGEST_BOW = "largest_bow"


def focal_plane_row(shown: Callable[[Values], bool] | None = None) -> Row:
    """Whether field curvature and tilt of the focal plane count as blur (``core.own_focus``, #646)."""
    return Row(
        FOCAL_PLANE,
        "Focal plane",
        (
            Box(
                FLAT_FIELD,
                JOINED,
                False,
                choices=((False, "may be curved or tilted"), (True, "must be flat")),
                tip="Whether the whole scan has to be sharp on one flat plane",
                before=lambda _values: True,  # so were they all judged
            ),
        ),
        shown=shown,
        words_below=True,
    )


def bow_row() -> Row:
    """The most that the focal plane may be curved where that does not count as blur."""
    return Row(
        LARGEST_BOW,
        "Largest bow",
        (
            number(
                "bow_um",
                LARGE_BOW_UM,
                " \u00b5m",
                (0.5, 1000.0),
                1,
                tip=f"With an objective of {OBJECTIVE_MM:g} mm where yours is not known",
            ),
        ),
        "of the focal plane, in the sample",
        switch=False,
        held=AT_MOST,
        shown=lambda values: not must_be_flat(values),
    )


def largest_bow_of(values: Values) -> float | None:
    """The limit of ``bow_row``, None where there is none."""
    if must_be_flat(values) or not values.get(LARGEST_BOW, False):
        return None
    return values["bow_um"]


def starting_with(form: SearchForm, key: str, start: object) -> SearchForm:
    """The form with one of its boxes starting at another value."""

    def changed(rows: tuple[Row, ...]) -> tuple[Row, ...]:
        return tuple(
            replace(
                row,
                boxes=tuple(
                    replace(box, start=start) if box.key == key else box for box in row.boxes
                ),
            )
            for row in rows
        )

    return replace(form, rows=changed(form.rows), more=changed(form.more))


def must_be_flat(values: Values) -> bool:
    """Whether the whole field has to be sharp on one flat plane; on a camera it has."""
    if values.get(USED_FOR, FOR_SCANNING) == FOR_CAMERA:
        return True
    return bool(values.get(FLAT_FIELD, True))


def focal_plane_words(values: Values) -> str:
    """What the choice of ``focal_plane_row`` means."""
    if must_be_flat(values):
        return "For thin or flat samples: field curvature counts as blur."
    return "For thick tissue: every point is judged in its own focus, and the bow is said beside."


def flat_words(values: Values) -> str:
    """How the search judged, for what was asked in one line."""
    if must_be_flat(values):
        return ", flat focal plane"
    largest_um = largest_bow_of(values)
    most = "" if largest_um is None else f" by {largest_um:g} \u00b5m"
    return f", focal plane may be curved{most}"


def within_box(key: str, start_percent: float) -> Box:
    """How far from the number in front of it a design may be."""
    return number(
        key, start_percent, " %", (0.0, 20.0), 1, text=WITHIN, tip="How far it may be off"
    )


def longest_row(start_mm: float, hint: str, key: str = "longest") -> Row:
    """The greatest length."""
    box = number(key, start_mm, " mm", (1.0, 5000.0))
    return Row(key, "Longest design", (box,), hint, held=AT_MOST)


def space_row(
    places: tuple[str, ...], start_mm: float, names: Mapping[str, str] = SPACE_NAMES
) -> Row:
    """A space to keep free, for a cube, a dichroic or a mount; where, is asked if there is more
    than one place. ``names``: what the places are called."""
    return Row(
        FREE_SPACE,
        "Keep a space free",
        (
            number("free_mm", start_mm, " mm", (1.0, 1000.0), tip="How long"),
            *(
                [
                    Box(
                        "free_where",
                        CHOICE,
                        places[0],
                        choices=tuple((place, names[place]) for place in places),
                        tip="Where",
                    )
                ]
                if len(places) > 1
                else []
            ),
        ),
        hint=("" if len(places) > 1 else f"{names[places[0]]}, ")
        + ("for a filter or a mount" if BEFORE_DETECTOR in places else "for a cube or a mount"),
        switch=False,
        held=AT_LEAST,
    )


def pulse_row() -> Row:
    """How much a short laser pulse may be stretched by the glass."""
    return Row(
        PULSE,
        "Short laser pulses",
        (
            number("pulse_fs", 100.0, " fs", (5.0, 5000.0), tip="Pulse length in front"),
            number("stretched_fs", 120.0, " fs", (5.0, 9999.0), text="at most", tip="Behind"),
        ),
        switch=False,
    )


def shared_hints(values: Values) -> dict[str, str]:
    """The words beside the rows that all forms share."""
    limit = greatest_gdd_fs2(values["pulse_fs"], values["stretched_fs"])
    return {PULSE: f"behind the lenses: up to {limit:,.0f} fs\u00b2 of glass"}


def shared_problem(values: Values) -> tuple[str, str]:
    """What is wrong with the rows that all forms share: the row and why, or two empty texts."""
    if FROM_NM in values:
        try:
            wavelengths_of(values)
        except ValueError as problem:
            return COLOURS, str(problem)
    if not (values["thorlabs"] or values["edmund"]):
        return "makers", "Choose at least one maker"
    if values[PULSE] and values["stretched_fs"] <= values["pulse_fs"]:
        return PULSE, "Glass always stretches a pulse a little: allow more than it starts with"
    return "", ""


def maker_words(values: Values) -> str:
    """Whose lenses may be used."""
    makers = [
        name
        for key, name in (("thorlabs", thorlabs.VENDOR_NAME), ("edmund", edmund_optics.VENDOR_NAME))
        if values[key]
    ]
    return "both makers" if len(makers) == 2 else f"{''.join(makers) or 'no maker'} only"


def shared_words(values: Values, says_longest: bool = True) -> str:
    """What the folded rows say, in one line, such as "both makers, coated for these colours, up to
    300 mm long". ``says_longest`` is False where the length is not one of them."""
    words = [maker_words(values)]
    words.append("any coating" if values["any_coating"] else "coated for these colours")
    if "longest" in values and says_longest:
        words.append(f"up to {values['longest']:g} mm long")
    if values[FREE_SPACE]:
        words.append(f"{values['free_mm']:g} mm kept free")
    if values[PULSE]:
        words.append(f"pulses at most {values['stretched_fs']:g} fs")
    return ", ".join(words)


def in_words(values: Values) -> str:
    """The wavelengths of a form in a few words, e.g. "920 to 1040 nm"."""
    first, last = values[FROM_NM], values[TO_NM]
    return f"{first:g} nm" if first == last else f"{first:g} to {last:g} nm"


def _free_mm(values: Values, where: str) -> float:
    """The space to be kept free, if it is asked for at this place; else 0."""
    return values["free_mm"] if values[FREE_SPACE] and values["free_where"] == where else 0.0


def _image_mm(focal_length_mm: float, angle_deg: float) -> float:
    """The width of the image that a lens makes of light at up to an angle either way."""
    return 2.0 * focal_length_mm * math.tan(math.radians(angle_deg))


# Every time was measured with the starting values in December 2026, since the simulated builds are
# worked out quickly: from the shortest, on a Mac of 8 cores, to the longest, on a PC of 6 cores with
# another search beside it. A tube lens of one 44 to 166 s, of two 69 to 200 s, of three 214 to 651 s;
# a scan lens of two 86 to 209 s, of three 190 to 509 s; a beam expander of two 57 to 132 s, of three
# 75 to 233 s. A scan lens of four (573 to 722 s) or five (796 s, and 938 s with two
# others beside it) was timed on the PC only
TUBE_MINUTES = {1: "1 to 3 minutes", 2: "1 to 4 minutes", 3: "4 to 11 minutes"}
SCAN_MINUTES = {
    2: "1 to 4 minutes",
    3: "3 to 9 minutes",
    4: "up to 12 minutes",
    5: "up to 16 minutes",
}
# Over a range of wavelengths the scan lenses are searched twice, for each use of them (#636): with three
# lenses 345 s, against 159 s once (Mac, both at the same time). The others are doubled from the above
SCAN_MINUTES_RANGE = {
    2: "2 to 8 minutes",
    3: "5 to 18 minutes",
    4: "up to 25 minutes",
    5: "up to 32 minutes",
}
SCAN_MINUTES_RANGE_ANY_COATING = {
    2: "up to 10 minutes",
    3: "up to 20 minutes",
    4: "up to 30 minutes",
    5: "up to 50 minutes",
}
EXPANDER_MINUTES = {2: "1 to 3 minutes", 3: "1 to 4 minutes"}
# With any coating there are up to three times the lenses. On the PC with two or three other searches
# beside each: a tube lens of one 196 s, of two 276 s, of three 856 s; a scan lens of two 272 s, of
# three 538 s, of four 887 s, of five 974 s (1298 s at 75 mm with five wavelengths); a beam expander of
# two 219 s, of three 246 s
TUBE_MINUTES_ANY_COATING = {1: "up to 4 minutes", 2: "up to 5 minutes", 3: "up to 15 minutes"}
SCAN_MINUTES_ANY_COATING = {
    2: "up to 5 minutes",
    3: "up to 10 minutes",
    4: "up to 15 minutes",
    5: "up to 25 minutes",
}
EXPANDER_MINUTES_ANY_COATING = {2: "up to 4 minutes", 3: "up to 5 minutes"}


def _minutes_of(
    minutes: Mapping[int, str], any_coating: Mapping[int, str]
) -> Callable[[Values], str]:
    """About how long a search takes, by its number of lenses: with coatings made for the colours, and
    with any."""
    return lambda values: (any_coating if values["any_coating"] else minutes)[values["most_lenses"]]


_tube_minutes = _minutes_of(TUBE_MINUTES, TUBE_MINUTES_ANY_COATING)
_expander_minutes = _minutes_of(EXPANDER_MINUTES, EXPANDER_MINUTES_ANY_COATING)


def _scan_minutes(values: Values) -> str:
    """About how long a search for a scan lens takes."""
    if values[FROM_NM] == values[TO_NM]:
        return _minutes_of(SCAN_MINUTES, SCAN_MINUTES_ANY_COATING)(values)
    return _minutes_of(SCAN_MINUTES_RANGE, SCAN_MINUTES_RANGE_ANY_COATING)(values)


# Onto a detector, with one kind of cube, by the number of lenses. Measured as above: two 56 s, three
# 218 s (187 s with no cube), four 239 s with no cube. On a PC of 6 cores: two 91 s, three 234 to
# 300 s, four 522 s with one cube and 815 s with two, five 910 s (1105 s with three other searches beside it) and 1551 s
DETECTOR_MINUTES = {2: 2.0, 3: 5.0, 4: 9.0, 5: 20.0}
WITH_TWO_CUBES_MINUTES = {4: 15.0, 5: 25.0}
# No cube between two lenses: hardly a pair can be ruled out; both makers give nine times as many
TWO_WITHOUT_CUBES_MINUTES = {1: 2.0, 2: 5.0}  # by the number of makers
# Behind an objective, where the first lens may be 2" wide: 303 s and 1233 s
TWO_WITHOUT_CUBES_BEHIND_AN_OBJECTIVE_MINUTES = {1: 5.0, 2: 20.0}
# Behind a small guide (2 mm, NA 0.3) or an objective few pairs can be ruled out
SMALL_GUIDE_MM, SMALL_GUIDE_MINUTES = 1.0, 2.5  # its width times its NA
TWO_BEHIND_AN_OBJECTIVE_MINUTES = 6.0  # one cube; three to five lenses took as long as for a guide
# "Whichever is best" of the six kinds, one cube, by the number of lenses: two 254 s, three 1090 s on
# the PC. More lenses, or two cubes (26 pairs), were not timed
ANY_CUBE_MINUTES = {2: 5.0, 3: 20.0}
NOT_TIMED = "much longer, as every cube is tried"


def is_phantom(values: Values) -> bool:
    """True for the values of ``PHANTOM_PATH`` and ``PHANTOM_INTO_GUIDE``, False for those of
    ``ONTO_DETECTOR``: only the first two ask how wide the scanned field is."""
    return SCANNED_FIELD in values


def _minutes_onto_detector(values: Values) -> str:
    """About how long a search for the lenses onto a detector takes."""
    lenses, cubes = values["most_lenses"], values["cubes"]
    minutes = DETECTOR_MINUTES[lenses]
    if cubes == 2:
        minutes = WITH_TWO_CUBES_MINUTES.get(lenses, minutes)
    if lenses == 2 and is_phantom(values):
        minutes = TWO_BEHIND_AN_OBJECTIVE_MINUTES
    elif lenses == 2 and values["source_mm"] * values["aperture"] < SMALL_GUIDE_MM:
        minutes = SMALL_GUIDE_MINUTES
    if lenses == 2 and not cubes:
        by_makers = (
            TWO_WITHOUT_CUBES_BEHIND_AN_OBJECTIVE_MINUTES
            if is_phantom(values)
            else TWO_WITHOUT_CUBES_MINUTES
        )
        minutes = by_makers[1 + (values["thorlabs"] and values["edmund"])]
    if values["cube"] == ANY_CUBE and cubes:
        if cubes != 1 or lenses not in ANY_CUBE_MINUTES:
            return NOT_TIMED
        minutes = ANY_CUBE_MINUTES[lenses]
    if minutes == SMALL_GUIDE_MINUTES:  # between two whole numbers
        return "2 to 3 minutes"
    if minutes < 15.0:
        return f"about {minutes:.0f} minutes"
    return f"about {5.0 * round(minutes / 5.0):.0f} minutes"


def time_words(minutes: str) -> tuple[str, str]:
    """How long a search takes, for a form's outlook."""
    return (
        f"It takes {minutes}",
        "Longer on a busy computer. You can go on working meanwhile, and end it early with the best "
        "designs so far.",
    )


# -------------------------------------------------------------------- the forms


# What the search scores is the wavefront from the objective to one flat image plane, the same along
# the same rays whichever way the light goes. Where the scanner is imaged it does not look at.
SCANNING_TOO = (
    "It serves a scanning microscope too",
    "There the light runs the other way, from the scan lens to the objective, and is as sharp. Not "
    "checked: whether it brings the scanner onto the objective rear focal plane.",
)


# A design has the focal length asked for wherever a gap between its lenses can give it; the
# allowance is for one lens, and for lenses that are as close as they go
FOCAL_WITHIN, OUT_WITHIN = "focal_within", "out_within"
EXACT_WITH_A_GAP = "exact where a gap can set it"
# How the distance to the first lens is given. "Any" lets the search choose it
TO_LENS_HOW, ANY_DISTANCE = "to_lens_how", "any distance"
FROM_THE_BACK = "from the back of the objective"
DRAWN_AT_SHARE = 0.4  # of the focal length: where the drawing has the first lens if any will do
LARGEST_ANGLE_DEG, LARGEST_SCAN_DEG = 30.0, 40.0
BACK_APERTURE = "Back aperture diameter"  # of the objective
BEAM_PROFILE = "beam_profile"
BEAM_DIAMETER = "Beam diameter"  # of the laser, on the scanning mirror
TOO_SHORT = "Too short for this focal length"


def tube_lens_form() -> SearchForm:
    """A tube lens behind an infinity-corrected objective."""

    def sketch(values: Values) -> Sketch:
        how, to_lens_mm = values[TO_LENS_HOW], values["to_lens_mm"]
        if how == ANY_DISTANCE:
            to_lens_mm = DRAWN_AT_SHARE * values["focal_mm"]
        if how != EXACTLY:  # a space before the lens may move it
            to_lens_mm = max(to_lens_mm, _free_mm(values, BEFORE))
        drawn = focusing_lens(
            values["beam_mm"],
            largest_angle_deg(values),
            close_lenses(
                values["focal_mm"], to_lens_mm, values["most_lenses"], _free_mm(values, BETWEEN)
            ),
            values["focal_mm"],
            REAR_FOCAL_PLANE,
            "camera",
            to_lens_words={ANY_DISTANCE: how, AT_LEAST: f"{how} {to_lens_mm:g} mm"}.get(how, ""),
        )
        if values[FREE_SPACE]:
            image_z = drawn.planes[-1].z
            add_space(drawn, values["free_where"], values["free_mm"], image_z)
        return drawn

    def hints(values: Values) -> dict[str, str]:
        angle_deg = largest_angle_deg(values)
        image_mm = _image_mm(values["focal_mm"], angle_deg)
        shows = f"\u00b1{angle_deg:.2f}\u00b0, " if is_from_objective(values) else ""
        chosen = "the search tries several and says which is best"
        return {
            **shared_hints(values),
            "angle": f"{shows}an image {image_mm:.1f} mm across",
            "objective": objective_words(values),
            "beam": back_aperture_words(values),
            "focal": magnification_words(values, values["focal_mm"]) or EXACT_WITH_A_GAP,
            "to_lens": chosen if values[TO_LENS_HOW] == ANY_DISTANCE else FROM_THE_BACK,
            FOCAL_PLANE: focal_plane_words(values),
            "lenses": lens_number_words(
                values, 3, "", "A third lens is often worthwhile.", _tube_minutes
            ),
        }

    def problem(values: Values) -> tuple[str, str]:
        if largest_angle_deg(values) > LARGEST_ANGLE_DEG:
            row = FIELD if is_from_objective(values) else ANGLE
            return (
                row,
                f"More than \u00b1{LARGEST_ANGLE_DEG:g}\u00b0: too much for this search",
            )
        if values["longest"] < 0.5 * values["focal_mm"]:
            return "longest", TOO_SHORT
        if values["room_mm"] >= values["longest"]:
            return "room", "There must be more length than room behind"
        return shared_problem(values)

    return SearchForm(
        TUBE_LENS,
        "Tube lens",
        "Makes the image behind an objective, on the camera.",
        rows=(
            *angle_rows(
                Row(
                    ANGLE,
                    "Largest angle",
                    (
                        number(
                            "angle_deg",
                            3.0,
                            "\u00b0",
                            (0.0, LARGEST_ANGLE_DEG),
                            1,
                            sign=EITHER_SIDE,
                        ),
                    ),
                    held=UP_TO,
                )
            ),
            Row(
                "focal",
                "Focal length",
                (
                    replace(
                        number("focal_mm", 200.0, " mm", (10.0, 1000.0), 1), follows=tube_lens_mm
                    ),
                    within_box(FOCAL_WITHIN, 1.0),
                ),
                EXACT_WITH_A_GAP,
            ),
            Row(
                "beam",
                BACK_APERTURE,
                back_aperture_boxes("beam_mm", 20.0, (0.5, 100.0)),
                held=EXACTLY,
            ),
            Row(
                "to_lens",
                "Objective to first lens",
                (
                    Box(
                        TO_LENS_HOW,
                        CHOICE,
                        ANY_DISTANCE,
                        choices=tuple((how, how) for how in (ANY_DISTANCE, AT_LEAST, EXACTLY)),
                        tip="Whether the distance matters to you",
                    ),
                    replace(
                        number("to_lens_mm", 150.0, " mm", (0.0, 1000.0), tip=FROM_THE_BACK),
                        shown=lambda values: values[TO_LENS_HOW] != ANY_DISTANCE,
                    ),
                ),
            ),
            colours_row(VISIBLE_NM, TOGETHER),
            Row(
                USED_FOR,
                "Used for",
                (
                    Box(
                        USED_FOR,
                        JOINED,
                        FOR_CAMERA,
                        choices=((FOR_CAMERA, "a camera"), (FOR_SCANNING, "scanning")),
                        tip="A camera needs a flat image; a scanned image of thick tissue does not",
                    ),
                ),
            ),
            focal_plane_row(lambda values: values.get(USED_FOR) == FOR_SCANNING),
            lenses_row(3, 3),
        ),
        more=(
            makers_row(),
            coating_row(),
            longest_row(300.0, "from the first glass to the camera"),
            Row(
                "room",
                "Room behind",
                (number("room_mm", 20.0, " mm", (0.0, 1000.0)),),
                "from the last glass to the camera",
                held=AT_LEAST,
            ),
            space_row((BEFORE, BETWEEN, BEHIND), 50.0),
            pulse_row(),
            *limit_rows(FROM_OBJECTIVE),
        ),
        sketch=sketch,
        asked=lambda values: (
            f"f = {values['focal_mm']:g} mm, back aperture {values['beam_mm']:g} mm, "
            f"{asked_words(values)}, {in_words(values)}"
            f"{flat_words(values) if values.get(USED_FOR) == FOR_SCANNING else ''}"
        ),
        outlook=lambda values: [
            (
                "It says what to expect in practice too",
                "Lenses are never quite centred or spaced as drawn. Tolerancing works out each "
                "good design many times with the usual errors, and the list is in that order.",
            ),
            *unconfirmed_words(values),
            SCANNING_TOO,
            colours_words(values),
            time_words(_tube_minutes(values)),
        ],
        folded=shared_words,
        hints=hints,
        problem=problem,
    )


def scan_lens_form() -> SearchForm:
    """A scan lens behind a scanning mirror."""

    def sketch(values: Values) -> Sketch:
        to_lens_mm = max(values["to_lens_mm"], _free_mm(values, BEFORE))
        drawn = focusing_lens(
            values["beam_mm"],
            values["angle_deg"],
            telecentric_lenses(
                values["focal_mm"],
                to_lens_mm,
                values["most_lenses"],
                _free_mm(values, BETWEEN),
                _free_mm(values, BEHIND),
            ),
            values["focal_mm"],
            "scanner",
            "flat image" if must_be_flat(values) else "image",
            MIRROR,
            to_lens_words=f"{AT_LEAST} {to_lens_mm:g} mm",
        )
        if values[FREE_SPACE]:
            image_z = drawn.planes[-1].z
            add_space(drawn, values["free_where"], values["free_mm"], image_z)
        return drawn

    def hints(values: Values) -> dict[str, str]:
        image_mm = _image_mm(values["focal_mm"], values["angle_deg"])
        lenses = lens_number_words(
            values,
            3,
            "4 or 5 help most over a wide range of colours.",
            "A third lens is often worthwhile.",
            _scan_minutes,
        )
        angle = f"scans a line {image_mm:.1f} mm long"
        plane = focal_plane_words(values)
        return {**shared_hints(values), "angle": angle, "lenses": lenses, FOCAL_PLANE: plane}

    def problem(values: Values) -> tuple[str, str]:
        if values["longest"] < 0.5 * values["focal_mm"]:
            return "longest", TOO_SHORT
        return shared_problem(values)

    return SearchForm(
        SCAN_LENS,
        "Scan lens",
        "Turns the angles of a scanning mirror into places on an image.",
        rows=(
            scanner_row(4.0),
            Row(
                "beam",
                BEAM_DIAMETER,
                (number("beam_mm", 4.0, " mm", (0.2, 50.0), 1), profile_box()),
                "on the scanning mirror",
                held=EXACTLY,
            ),
            Row(
                "angle",
                "Scan angle",
                (
                    replace(
                        number("angle_deg", 13.0, "\u00b0", (0.5, 40.0), 1, sign=EITHER_SIDE),
                        follows=angle_within_reach(13.0),
                    ),
                ),
                held=UP_TO,
            ),
            Row(
                "focal",
                "Focal length",
                (number("focal_mm", 50.0, " mm", (10.0, 500.0)), within_box(FOCAL_WITHIN, 1.0)),
                EXACT_WITH_A_GAP,
            ),
            Row(
                "to_lens",
                "Scanner to first lens",
                (number("to_lens_mm", 35.0, " mm", (1.0, 500.0)),),
                "room for the mirror and its mount",
                held=AT_LEAST,
            ),
            colours_row(LASER_NM),
            focal_plane_row(),
            lenses_row(MOST_SCAN_LENSES, 3, fewest=2),
        ),
        more=(
            makers_row(),
            coating_row(),
            longest_row(120.0, "from the first glass to the image"),
            bow_row(),
            space_row((BEFORE, BETWEEN, BEHIND), 25.0),
            pulse_row(),
            *limit_rows(FROM_SCANNER),
        ),
        sketch=sketch,
        asked=lambda values: (
            f"f = {values['focal_mm']:g} mm, beam diameter {values['beam_mm']:g} mm "
            f"({profile_words(values)}), "
            f"\u00b1{values['angle_deg']:g}\u00b0, {in_words(values)}{flat_words(values)}"
        ),
        outlook=lambda values: [
            (
                f"Telecentric, to within {ScanLensRequest.telecentric_limit_deg:g}\u00b0",
                "The beam meets the image at a right angle at every scan angle, so that it works "
                "with a tube lens behind it.",
            ),
            uses_words(values),
            time_words(_scan_minutes(values)),
        ],
        folded=shared_words,
        hints=hints,
        problem=problem,
    )


def expander_form() -> SearchForm:
    """A beam expander, or reducer."""

    def sketch(values: Values) -> Sketch:
        drawn = expander(
            values["in_mm"],
            values["out_mm"],
            values["longest"],
            values["focus"],
            values["most_lenses"],
        )
        if values[FREE_SPACE]:
            add_space(drawn, BETWEEN, values["free_mm"], drawn.z_range[1])
        return drawn

    def hints(values: Values) -> dict[str, str]:
        focus = (
            "a strong laser can spark in air at the focus"
            if values["focus"]
            else "safe for strong pulses, and shorter"
        )
        ratio = values["out_mm"] / values["in_mm"]
        width = f"{ratio:.3g} times as wide as before"
        lenses = lens_number_words(
            values, 2, "A third lens is seldom needed.", "", _expander_minutes
        )
        return {**shared_hints(values), "out": width, "focus": focus, "lenses": lenses}

    return SearchForm(
        EXPANDER,
        "Beam expander",
        "Makes a laser beam wider or narrower, and keeps it parallel.",
        rows=(
            Row(
                "in",
                "Beam in",
                (number("in_mm", 2.0, " mm", (0.1, 100.0), 1), profile_box()),
                "its diameter",
                held=EXACTLY,
            ),
            Row(
                "out",
                "Beam out",
                (number("out_mm", 6.0, " mm", (0.1, 100.0), 1), within_box(OUT_WITHIN, 5.0)),
            ),
            colours_row(LASER_NM),
            longest_row(200.0, "from the first glass to the last"),
            Row(
                "focus",
                "Focus between the lenses",
                (
                    Box(
                        "focus",
                        CHOICE,
                        False,
                        choices=((False, "none"), (True, "allowed")),
                        tip="Whether the light may come to a focus on the way",
                    ),
                ),
            ),
            lenses_row(3, 2, fewest=2),
        ),
        more=(
            makers_row(),
            coating_row(),
            space_row((BETWEEN,), 30.0),
            pulse_row(),
            *limit_rows(FROM_BEAM),
        ),
        sketch=sketch,
        asked=lambda values: (
            f"{values['in_mm']:g} mm to {values['out_mm']:g} mm ({profile_words(values)}), "
            f"{in_words(values)}, at most {values['longest']:g} mm long"
        ),
        outlook=lambda values: [
            colours_words(values),
            time_words(_expander_minutes(values)),
        ],
        folded=lambda values: shared_words(values, says_longest=False),
        hints=hints,
        problem=shared_problem,
    )


def _sizes_chosen(values: Values) -> dict | None:
    """A maker's detector that is chosen, for its drawing; None for the user's own, which stays."""
    chosen = values["detector"]
    if chosen == OWN_DETECTOR:
        return None
    return own_plain(changed_detector(Detector(), part_number=chosen))


def too_many_lenses(values: Values) -> dict[int, str]:
    """The numbers of lenses onto a detector that would take hours, each with the reason: more than
    three where every pair of cubes is tried."""
    if values["cubes"] != 2 or values["cube"] != ANY_CUBE:
        return {}
    return {
        count: f"{count} with every pair of cubes takes hours: choose the cube"
        for count in range(4, MOST_LENS_SLOTS + 1)
    }


def detector_lens_words(values: Values) -> str:
    """The line under the number of lenses onto a detector."""
    refused = too_many_lenses(values)
    if refused:
        return (
            f"At most {min(refused) - 1} with every pair of cubes: more takes hours. Choose the "
            f"cube for more. This: {_minutes_onto_detector(values)}."
        )
    return lens_number_words(
        values,
        4,  # with one cube or two it brought 6 to 10 points of light in four scenes
        "A fifth helps most with two cubes.",
        "A fourth lens is often worthwhile.",
        _minutes_onto_detector,
    )


def _placings(values: Values) -> tuple[str, str]:
    """How the lenses are placed among the cubes, for the outlook."""
    if values["most_lenses"] == 2:
        return "One lens before the cubes, one behind", "All pairs of lenses are considered."
    return (
        "Lenses are tried in every order",
        "Before, between and behind the cubes. Not every combination can be tried.",
    )


def detector_name(values: Values) -> str:
    """What the chosen detector is called."""
    is_own = values["detector"] == OWN_DETECTOR
    return "your own detector" if is_own else values["detector"]


def onto_detector_form(sketch: Callable[[Values], Sketch]) -> SearchForm:
    """Light from a fibre or a light guide onto a small detector. ``collection_bench_form`` makes the
    form for the light of a tissue phantom from it.

    Parameters
    ----------
    sketch : callable
        The drawing, from the values: made from what the search itself is given
        (``collection_adapter.sketch_of``), so that the two cannot differ.
    """

    def hints(values: Values) -> dict[str, str]:
        half_deg = math.degrees(math.asin(min(values["aperture"], 1.0)))
        return {
            **shared_hints(values),
            "aperture": f"light leaves it at up to {half_deg:.0f}\u00b0",
            "cubes": "the first turns the light" if values["cubes"] else "",
            "lenses": detector_lens_words(values),
        }

    def problem(values: Values) -> tuple[str, str]:
        refused = too_many_lenses(values).get(values["most_lenses"])
        if refused is not None:  # the form lowers it by itself; a script may not have
            return "lenses", f"{refused}, or 3 lenses"
        return shared_problem(values)

    def outlook(values: Values) -> list[tuple[str, str]]:
        lines = [colours_words(values), time_words(_minutes_onto_detector(values))]
        if values["cubes"]:
            lines.insert(1, _placings(values))
        return lines

    return SearchForm(
        ONTO_DETECTOR,
        "Fibre collection system",
        "Brings the light of a fibre or light guide onto a small detector, through cage cubes.",
        rows=(
            Row(
                "source_mm",
                "Width of the guide",
                (number("source_mm", 5.0, " mm", (0.1, 50.0), 1),),
                held=EXACTLY,
            ),
            Row(
                "aperture",
                "NA of the guide",
                (number("aperture", 0.59, "", (0.02, 0.95), 2),),
                held=EXACTLY,
            ),
            colours_row(VISIBLE_NM),
            Row(
                "cubes",
                "Cage cubes on the way",
                (
                    Box("cubes", JOINED, 1, choices=((0, "0"), (1, "1"), (2, "2"))),
                    Box(
                        "cube",
                        CHOICE,
                        USUAL_CUBE,
                        choices=(
                            (ANY_CUBE, "whichever is best"),
                            *((name, name) for name in part_numbers()),
                        ),
                        tip="Which cube",
                        shown=lambda values: values["cubes"] > 0,
                    ),
                ),
            ),
            Row(
                "detector",
                "Detector",
                (
                    Box(
                        "detector",
                        CHOICE,
                        USUAL_DETECTOR,
                        choices=(
                            *((name, name) for name in detector_parts()),
                            (OWN_DETECTOR, "Custom detector"),
                        ),
                        tip="The detector",
                    ),
                    Box(
                        OWN_DETECTOR,
                        HOUSING,
                        own_plain(changed_detector(Detector(), part_number=USUAL_DETECTOR)),
                        text="Its housing\u2026",
                        tip="Its sizes and housing: see or change them",
                        follows=_sizes_chosen,
                    ),
                ),
                "kept clear of the lenses",
            ),
            lenses_row(MOST_LENS_SLOTS, 4, fewest=2, refused=too_many_lenses),
        ),
        more=(
            makers_row(),
            coating_row(),
            longest_row(200.0, "from the guide to the detector"),
            space_row((BEFORE_DETECTOR, BEFORE_CUBES, BEHIND_CUBES), 20.0, DETECTOR_SPACE_NAMES),
            pulse_row(),
        ),
        sketch=sketch,
        asked=lambda values: (
            f"{values['source_mm']:g} mm guide of NA {values['aperture']:g} onto "
            f"{detector_name(values)}, {('no cube', '1 cube', '2 cubes')[values['cubes']]}, "
            f"{in_words(values)}"
        ),
        outlook=outlook,
        folded=shared_words,
        hints=hints,
        problem=problem,
    )
