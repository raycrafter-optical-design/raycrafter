"""The form of the search for the collection path of a tissue phantom (#593, #616): the light that the
objective on the user's bench collects, brought to a detector.

``phantom_form`` makes it from that for a light guide, which ``collection_adapter`` has. The phantom, its
depth and colour and the objective are those on the bench, which is asked for each time, as the user may
change it while the window is open. The most that lenses could do is not said before the search
here: it is counted on photons, which takes half a minute. It has no Qt code.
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
    FROM_NM,
    TO_NM,
    Row,
    SearchForm,
    Values,
    number,
    without_rows,
)
from raycrafter.core.search_forms import PHANTOM_PATH, SCANNED_FIELD
from raycrafter.core.state import OpticalState, PlacedLens

BENCH = "bench"  # no row: what is wrong there is put right on the bench
FIELD, ROOM = SCANNED_FIELD, "behind_mm"
USUAL_FIELD_MM = 1.0
WIDEST_FIELD_MM = 20.0
SPOT_MM = 0.05  # an emitter narrower than this is the laser's focus, not the field it scans
GUIDE_ROWS = ("source_mm", "aperture", "colours")  # that only a guide has
NEEDS_BOTH = "Your bench needs a tissue phantom as its source, and an objective after it."
NEEDS_OBJECTIVE = "Your bench needs an objective after its tissue phantom."
Bench = Callable[[], OpticalState]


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
    room = Row(
        ROOM,
        "Free behind the objective",
        (number(ROOM, 0.0, " mm", (0.0, 200.0), 0, empty="none"),),
        "for the rest of its housing, and the laser's dichroic",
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
        try:
            source_of(values, bench)
        except ValueError as refused:
            return FIELD, str(refused)
        return form.problem(coloured(values))

    def hints(values: Values) -> dict[str, str]:
        words = form.hints(coloured(values))
        words[FIELD] = "in the tissue: the light comes from all over it"
        words["longest"] = words.get("longest", "").replace("guide", "objective")
        return words

    def asked(values: Values) -> str:
        # The guide's form begins with its sizes
        _guide, _, onto = form.asked(coloured(values)).partition(" onto ")
        return f"tissue phantom and objective, field {values[FIELD]:g} mm, onto {onto}"

    def outlook(values: Values) -> list[tuple[str, str]]:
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
        return [light, *_housing_words(bench, values), *form.outlook(coloured(values))[1:]]

    return replace(
        form,
        key=PHANTOM_PATH,
        name="Tissue phantom collection path",
        sentence="Brings the light that your objective collects from a tissue phantom to a detector.",
        rows=(field, *form.rows),
        more=(*form.more, room),
        problem=problem,
        hints=hints,
        asked=asked,
        outlook=outlook,
        missing=lambda: missing_on(now()),
    )
