"""The rows of the light collection search's form that ask where the light comes from (#593): a light
guide, or the tissue phantom and the objective on the user's bench.

``with_bench`` adds them to the form that ``collection_adapter`` makes. The bench is asked for each
time, as the user may change it while the window is open. The most that lenses could do is not said
before the search here: it is counted on photons, which takes half a minute. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from raycrafter.core.collection_phantom import (
    PhantomSource,
    field_width_of,
    is_without_glass,
    phantom_source,
    source_problem,
    start_z_mm,
)
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.scattered_collection import tissue_top_z
from raycrafter.core.search_form import (
    CHOICE,
    FROM_NM,
    TO_NM,
    Box,
    Row,
    SearchForm,
    Values,
    number,
)
from raycrafter.core.state import OpticalState

SOURCE, GUIDE, PHANTOM = "source", "guide", "phantom"
FIELD, ROOM = "field_mm", "behind_mm"
USUAL_FIELD_MM = 1.0
WIDEST_FIELD_MM = 20.0
SPOT_MM = 0.05  # an emitter narrower than this is the laser's focus, not the field it scans
GUIDE_ROWS = ("source_mm", "aperture", "colours")  # that only a guide has
Bench = Callable[[], OpticalState]


def is_phantom(values: Values) -> bool:
    """True if the light is that of the phantom on the bench."""
    return values.get(SOURCE, GUIDE) == PHANTOM


def source_of(values: Values, bench: OpticalState) -> PhantomSource:
    """The light of the bench's phantom, as the form asks for it.

    Raises
    ------
    ValueError
        As ``phantom_source``.
    """
    return phantom_source(bench, values[FIELD], values[ROOM] or 0.0)


def _housing_words(bench: OpticalState, values: Values) -> list[tuple[str, str]]:
    """That the lenses may be put inside the objective's housing, where the bench cannot tell and no
    room is asked for."""
    if values[ROOM] or not is_without_glass(bench):
        return []
    from_tissue_mm = start_z_mm(bench) - tissue_top_z(bench)
    return [
        (
            "How far the objective's housing reaches is not known",
            f"Lenses may stand right behind its back aperture, {from_tissue_mm:.0f} mm from the tissue. "
            "If that is inside the housing, give the rest of it under More choices.",
        )
    ]


def with_bench(form: SearchForm, now: Bench) -> SearchForm:
    """The form with the choice of the source at its top, and the rows that a phantom needs."""

    def usual_field_mm(_values: Values) -> float:
        bench = now()
        width_mm = 0.0 if bench.tissue_phantom is None else field_width_of(bench)
        return USUAL_FIELD_MM if width_mm < SPOT_MM else round(width_mm, 2)

    source = Row(
        SOURCE,
        "The light comes from",
        (
            Box(
                SOURCE,
                CHOICE,
                GUIDE,
                choices=(
                    (GUIDE, "a light guide"),
                    (PHANTOM, "tissue phantom and objective on your bench"),
                ),
                tip="Where the light comes from",
            ),
        ),
    )
    field = Row(
        FIELD,
        "Width of the scanned field",
        (
            replace(
                number(FIELD, USUAL_FIELD_MM, " mm", (0.01, WIDEST_FIELD_MM), 2),
                follows=usual_field_mm,
            ),
        ),
        shown=is_phantom,
    )
    room = Row(
        ROOM,
        "Free behind the objective",
        (number(ROOM, 0.0, " mm", (0.0, 200.0), 0, empty="none"),),
        "for the rest of its housing, and the laser's dichroic",
        shown=is_phantom,
    )

    def only_a_guides(row: Row) -> Row:
        if row.key not in GUIDE_ROWS:
            return row
        return replace(row, shown=lambda values: not is_phantom(values))

    def colour_of(values: Values) -> Values:
        """The values with the phantom's one colour, where there is one."""
        phantom = now().tissue_phantom
        if not is_phantom(values) or phantom is None:
            return values
        return {**values, FROM_NM: phantom.wavelength_nm, TO_NM: phantom.wavelength_nm}

    def problem(values: Values) -> tuple[str, str]:
        if is_phantom(values):
            bench = now()
            why = source_problem(bench)
            if why:
                return SOURCE, why
            try:
                source_of(values, bench)
            except ValueError as refused:
                return FIELD, str(refused)
        return form.problem(colour_of(values))

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(colour_of(values))
        if is_phantom(values):
            words[FIELD] = "in the tissue: the light comes from all over it"
            words["longest"] = words.get("longest", "").replace("guide", "objective")
        return words

    def asked(values: Values) -> str:
        if not is_phantom(values):
            return form.asked(values)
        # The form begins with the guide's sizes
        _guide, _, onto = form.asked(colour_of(values)).partition(" onto ")
        return f"tissue phantom and objective, field {values[FIELD]:g} mm, onto {onto}"

    def outlook(values: Values) -> list[tuple[str, str]]:
        lines = form.outlook(colour_of(values))
        if not is_phantom(values):
            return lines
        bench = now()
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
        light = (
            f"Light of {phantom.wavelength_nm:g} nm from {emitter.depth_um:g} \u00b5m deep",
            "The share is of the light that your objective collects. It is given for the whole field, "
            "for its centre and for its edge.",
        )
        # The first line about a guide's light is that on its colours
        return [light, *_housing_words(bench, values), *lines[1:]]

    return replace(
        form,
        sentence="Collects light from a light guide or an objective, through cage cubes.",
        rows=(source, field, *map(only_a_guides, form.rows)),
        more=(*form.more, room),
        problem=problem,
        hints=hints,
        asked=asked,
        outlook=outlook,
    )
