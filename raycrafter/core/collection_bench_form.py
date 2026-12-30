"""The form of the search for the collection path of a tissue phantom (#593, #616): the light that the
objective on the user's bench collects, brought to a detector.

``phantom_form`` makes it from that for a light guide, which ``collection_adapter`` has. The phantom, its
depth and colour and the objective are those on the bench, which is asked for each time, as the user may
change it while the window is open. The most that lenses could do is not said before the search
here: it is counted on photons, which takes half a minute. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.build_limits import mount_rows
from raycrafter.core.collection_build_errors import (
    DETECTOR_MOVES,
    FIXED,
    KIND,
    MOVES,
    VALUE_PREFIX,
    BuildErrors,
)
from raycrafter.core.collection_builds import BUILDS
from raycrafter.core.collection_phantom import (
    PhantomSource,
    field_width_of,
    first_lens_distance_mm,
    is_without_glass,
    phantom_source,
    source_problem,
    start_z_mm,
)
from raycrafter.core.collection_scene import BEFORE_DETECTOR, DEFAULT_CLEARANCE_MM
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.scattered_collection import tissue_top_z
from raycrafter.core.search_form import (
    CHOICE,
    EXACTLY,
    FROM_NM,
    TO_NM,
    Box,
    Family,
    Row,
    SearchForm,
    Values,
    number,
    without_rows,
)
from raycrafter.core.search_forms import (
    FREE_SPACE,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
    SCANNED_FIELD,
    space_row,
    time_words,
)
from raycrafter.core.state import OpticalState, PlacedLens

BENCH = "bench"  # no row: what is wrong there is put right on the bench
FIELD, TO_LENS = SCANNED_FIELD, "to_first_lens_mm"
USUAL_TO_LENS_MM = 80.0
TO_LENS_LIMITS_MM = (1.0, 500.0)
# An objective reaches no further from the tissue than this, in the usual makes (95 mm is the longest
# common parfocal distance)
LONGEST_OBJECTIVE_MM = 95.0
USUAL_FIELD_MM = 1.0
WIDEST_FIELD_MM = 20.0
SPOT_MM = 0.05  # an emitter narrower than this is the laser's focus, not the field it scans
GUIDE_ROWS = ("source_mm", "aperture", "colours")  # that only a guide has
NEEDS_BOTH = "Your bench needs a tissue phantom as its source, and an objective after it."
NEEDS_OBJECTIVE = "Your bench needs an objective after its tissue phantom."
_START = BuildErrors()
GUIDE_MM, GUIDE_NA, GOES_IN = "guide_mm", "guide_na", "goes_in"  # rows of the form into a guide
ONE_LENS, PAIR = "one lens", "4f pair"
PATHS = Family(
    "Tissue phantom collection path",
    "Brings the light that your objective collects from a tissue phantom to a detector or a light guide.",
    "Where the light goes",
    (
        (PHANTOM_PATH, "onto a detector, through cage cubes"),
        (PHANTOM_INTO_GUIDE, "into a light guide"),
    ),
)
HOW_IT_GOES_IN = {
    ONE_LENS: (
        "One lens: the light scans over the guide",
        "Short and simple. Where the light lands on the guide's face moves as the laser scans.",
    ),
    PAIR: (
        "Two lenses image the back aperture onto the guide",
        "A short 4f system: the light stays in place on the guide's face while the laser scans.",
    ),
}
INTO_GUIDE_MINUTES = {ONE_LENS: "about a minute", PAIR: "1 to 3 minutes"}
Bench = Callable[[], OpticalState]


def _limit(key: str, text: str = "", start: BuildErrors = _START) -> Box:
    """The box for one limit of the simulated builds (``collection_build_errors``)."""
    kind = KIND[key]
    return number(
        VALUE_PREFIX + key,
        getattr(start, key),
        kind.unit,
        (0.0, kind.most),
        kind.decimals,
        text=text,
        tip=kind.name,
        sign="\u00b1 ",
    )


def build_rows(
    target: str = "Detector", source: str = "Objective", start: BuildErrors = _START
) -> tuple[Row, ...]:
    """How far each part may be off its place in the simulated builds, with the values to start with.
    ``target`` and ``source``: what the light goes to and comes from, as their rows are called."""
    return (
        Row(
            "build_objective",
            f"{source} off by",
            (_limit("objective_mm", start=start),),
            "across the axis",
        ),
        *mount_rows(_limit("lens_mm"), _limit("lens_along_mm", "along"), _limit("tilt_arcmin")),
        Row("build_make", "Focal lengths off by", (_limit("focal_percent"),)),
        Row(
            "build_target",
            f"{target} off by",
            (_limit("detector_mm"), _limit("detector_along_mm", "along")),
            f"for {BUILDS} simulated builds",
        ),
        Row(
            "build_moves",
            f"{target} can be moved",
            (
                Box(
                    DETECTOR_MOVES,
                    CHOICE,
                    FIXED,
                    choices=tuple(MOVES.items()),
                    before=lambda _values: FIXED,
                    tip="How you can move it once all is built, to find the most light: equally good "
                    "designs are put in order by it",
                ),
            ),
        ),
    )


def is_into_guide(values: Values) -> bool:
    """True for the values of the form for a light guide (``PHANTOM_INTO_GUIDE``)."""
    return GUIDE_NA in values


def source_of(values: Values, bench: OpticalState) -> PhantomSource:
    """The light of the bench's phantom, as the form asks for it.

    Raises
    ------
    ValueError
        As ``phantom_source``.
    """
    return phantom_source(bench, values[FIELD], to_first_lens_mm=values[TO_LENS])


def _housing_words(bench: OpticalState, values: Values) -> list[tuple[str, str]]:
    """That the first lens may stand inside the objective's housing, where the bench cannot tell and
    the lens is so near."""
    from_tissue_mm = start_z_mm(bench) - tissue_top_z(bench) + values[TO_LENS]
    if from_tissue_mm > LONGEST_OBJECTIVE_MM or not is_without_glass(bench):
        return []
    return [
        (
            "How far the objective's housing reaches is not known",
            f"The first lens will stand {from_tissue_mm:.0f} mm from the tissue. If that is inside the "
            "housing, give a longer distance.",
        )
    ]


def _light_problem(values: Values, bench: OpticalState) -> tuple[str, str] | None:
    """What is wrong with the field or the distance to the first lens: the row and why."""
    if values[TO_LENS] <= DEFAULT_CLEARANCE_MM:
        return TO_LENS, f"Glass is kept {DEFAULT_CLEARANCE_MM:g} mm clear of the objective"
    try:
        source_of(values, bench)
    except ValueError as refused:
        return TO_LENS if "first lens" in str(refused) else FIELD, str(refused)
    return None


def _light_words(bench: OpticalState) -> list[tuple[str, str]]:
    """What the light is, or what the bench needs first."""
    if source_problem(bench):
        return [
            (
                "Your bench has to have both",
                "The objective is the lens marked as back aperture, and the tissue phantom is "
                "set at the source. What stands behind the objective is left out: the lenses found "
                "take its place.",
            )
        ]
    phantom, emitter = design_phantom(bench)
    return [
        (
            f"Light of {phantom.wavelength_nm:g} nm from {emitter.depth_um:g} \u00b5m deep",
            "The share is of the light that your objective collects. It is given for the whole field, "
            "for its centre and for its edge.",
        )
    ]


def missing_on(bench: OpticalState) -> str:
    """What the bench lacks before this search can be chosen: a tissue phantom, and a lens after it. That
    the objective is marked as the back aperture is asked for on the form."""
    if bench.tissue_phantom is None:
        return NEEDS_BOTH
    if not any(isinstance(element, PlacedLens) for element in bench.elements):
        return NEEDS_OBJECTIVE
    return ""


def phantom_form(guide_form: SearchForm, now: Bench) -> SearchForm:
    """The form for the phantom on the bench that ``now`` gives, from that for a light guide."""
    form = without_rows(guide_form, *GUIDE_ROWS)

    def usual_field_mm(_values: Values) -> float:
        bench = now()
        width_mm = 0.0 if bench.tissue_phantom is None else field_width_of(bench)
        return USUAL_FIELD_MM if width_mm < SPOT_MM else round(width_mm, 2)

    def usual_to_lens_mm(_values: Values) -> float:
        there_mm = first_lens_distance_mm(now())
        if there_mm is None or not TO_LENS_LIMITS_MM[0] <= there_mm <= TO_LENS_LIMITS_MM[1]:
            return USUAL_TO_LENS_MM
        return round(there_mm, 1)

    field = Row(
        FIELD,
        "Width of the scanned field",
        (
            replace(
                number(FIELD, USUAL_FIELD_MM, " mm", (0.01, WIDEST_FIELD_MM), 2),
                follows=usual_field_mm,
            ),
        ),
    )
    to_lens = Row(
        TO_LENS,
        "Objective to first lens",
        (
            replace(
                number(TO_LENS, USUAL_TO_LENS_MM, " mm", TO_LENS_LIMITS_MM, 1),
                follows=usual_to_lens_mm,
            ),
        ),
        "from its back aperture",
        held=EXACTLY,
    )

    def coloured(values: Values) -> Values:
        """The values with the phantom's one colour, where there is one."""
        phantom = now().tissue_phantom
        if phantom is None:
            return values
        return {**values, FROM_NM: phantom.wavelength_nm, TO_NM: phantom.wavelength_nm}

    def problem(values: Values) -> tuple[str, str]:
        bench = now()
        why = source_problem(bench)
        if why:
            return BENCH, why
        return _light_problem(values, bench) or form.problem(coloured(values))

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(coloured(values))
        words[FIELD] = "in the tissue: the light comes from all over it"
        words["longest"] = words.get("longest", "").replace("guide", "objective")
        return words

    def asked(values: Values) -> str:
        # The guide's form begins with its sizes
        _guide, _, onto = form.asked(coloured(values)).partition(" onto ")
        return (
            f"tissue phantom and objective, field {values[FIELD]:g} mm, "
            f"first lens at {values[TO_LENS]:g} mm, onto {onto}"
        )

    def outlook(values: Values) -> list[tuple[str, str]]:
        bench = now()
        light = _light_words(bench)
        if source_problem(bench):
            return light
        # The first line about a guide's light is that on its colours
        return [*light, *_housing_words(bench, values), *form.outlook(coloured(values))[1:]]

    return replace(
        form,
        key=PHANTOM_PATH,
        name="Tissue phantom collection path",
        sentence="Brings the light that your objective collects from a tissue phantom to a detector.",
        family=PATHS,
        rows=(field, to_lens, *form.rows, *build_rows()),
        problem=problem,
        hints=hints,
        asked=asked,
        outlook=outlook,
        missing=lambda: missing_on(now()),
    )


def into_guide_form(phantom: SearchForm, now: Bench) -> SearchForm:
    """The form for the same light into a light guide, with no cube, from ``phantom_form``'s."""
    form = without_rows(phantom, "cubes", "detector", "lenses")
    others = tuple(row for row in form.rows if not row.key.startswith(VALUE_PREFIX))
    guide = (
        Row(
            GUIDE_MM,
            "Width of the guide",
            (number(GUIDE_MM, 5.0, " mm", (0.1, 50.0), 1),),
            "of its core",
            held=EXACTLY,
        ),
        Row(
            GUIDE_NA,
            "NA of the guide",
            (number(GUIDE_NA, 0.59, "", (0.02, 0.95), 2),),
            held=EXACTLY,
        ),
        Row(
            GOES_IN,
            "Lenses",
            (
                Box(
                    GOES_IN,
                    CHOICE,
                    ONE_LENS,
                    choices=(
                        (ONE_LENS, "one lens"),
                        (PAIR, "4f pair, images the back aperture"),
                    ),
                    tip="How the light goes in",
                ),
            ),
        ),
    )

    at_the_guide = space_row((BEFORE_DETECTOR,), 20.0, {BEFORE_DETECTOR: "in front of the guide"})

    def problem(values: Values) -> tuple[str, str]:
        bench = now()
        why = source_problem(bench)
        if why:
            return BENCH, why
        light = _light_problem(values, bench)
        if light is not None:
            return light
        if not (values["thorlabs"] or values["edmund"]):
            return "makers", "Choose at least one maker"
        return "", ""

    def hints(values: Values) -> dict[str, str]:
        half_deg = math.degrees(math.asin(min(values[GUIDE_NA], 1.0)))
        return {
            FIELD: "in the tissue: the light comes from all over it",
            GUIDE_NA: f"it takes light at up to {half_deg:.0f}\u00b0",
            "longest": "from objective to guide",
        }

    def asked(values: Values) -> str:
        how = {ONE_LENS: "with one lens", PAIR: "with a 4f pair"}[values[GOES_IN]]
        return (
            f"tissue phantom and objective, field {values[FIELD]:g} mm, first lens at "
            f"{values[TO_LENS]:g} mm, into a {values[GUIDE_MM]:g} mm guide of NA "
            f"{values[GUIDE_NA]:g} {how}"
        )

    def outlook(values: Values) -> list[tuple[str, str]]:
        bench = now()
        lines = _light_words(bench)
        if source_problem(bench):
            return lines
        how = values[GOES_IN]
        return [
            *lines,
            *_housing_words(bench, values),
            HOW_IT_GOES_IN[how],
            time_words(INTO_GUIDE_MINUTES[how]),
        ]

    return replace(
        form,
        key=PHANTOM_INTO_GUIDE,
        sentence="Brings the light that your objective collects from a tissue phantom into a light guide.",
        rows=(*others, *guide, *build_rows("Guide")),
        more=tuple(at_the_guide if row.key == FREE_SPACE else row for row in form.more),
        problem=problem,
        hints=hints,
        asked=asked,
        outlook=outlook,
    )
