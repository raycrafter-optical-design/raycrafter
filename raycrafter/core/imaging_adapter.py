"""The search for lenses that image an object at a magnification (``imaging_search``, #618) for the
search window. See ``search_adapter`` for what an adapter is. It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.build_limits import FROM_OBJECT
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.imaging_request import ImagingRequest, checked_imaging
from raycrafter.core.imaging_search import find_imaging_lenses, imaging_light, shares_of
from raycrafter.core.search_adapter import News, Stop, preferred_of, suppliers_of
from raycrafter.core.search_form import SearchForm, Values, wavelengths_of
from raycrafter.core.search_forms import COLOURS
from raycrafter.core.search_report import Fact, SearchResult
from raycrafter.core.searched_design import reported_fields
from raycrafter.core.source_forms import (
    MAGNIFICATION,
    NA,
    OBJECT,
    OBJECT_MM,
    OBJECT_NA,
    ROOM_IMAGE,
    ROOM_OBJECT,
    imaging_form,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.strehl_adapter import (
    ADJUST,
    BUILD,
    CHECK,
    FEW,
    READ,
    THREES,
    Advice,
    Reporter,
    Steps,
    light_lost,
    request_limits,
    spot_facts,
    with_engine_check,
)
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult

TIMES = {READ: 5.0, FEW: 25.0, THREES: 50.0, CHECK: 6.0, BUILD: 40.0, ADJUST: 20.0}


THREES_WORDS = (
    "Groups of three: a third lens added in every place of the best pairs, then each lens exchanged "
    "for every other"
)


def joined_form() -> SearchForm:
    """The form of the search."""
    return with_engine_check(
        imaging_form(), lambda values: checked_imaging(request_of(values)), OBJECT
    )


def request_of(values: Values) -> ImagingRequest:
    """What the form asks for."""
    return ImagingRequest(
        object_mm=values[OBJECT_MM],
        numerical_aperture=values[NA],
        magnification=values[MAGNIFICATION],
        wavelengths_nm=wavelengths_of(values),
        longest_mm=values["longest"],
        least_room_object_mm=values["room_object_mm"],
        least_room_image_mm=values["room_image_mm"],
        most_lenses=values["most_lenses"],
        suppliers=suppliers_of(values),
        preferred_supplier=preferred_of(values),
        any_coating=values["any_coating"],
        **request_limits(values, FROM_OBJECT),
    )


class ImagingReporter(Reporter):
    """Says of a design what the window shows: across the object, not against an angle."""

    def _across(self) -> tuple[str, str, float]:
        return "Object height", " mm", 0.5 * self.request.object_mm


def reporter_of(request: ImagingRequest) -> ImagingReporter:
    """What says of a design what the window shows. The request is checked."""
    return ImagingReporter(
        request,
        lambda design: _facts(design, request),
        "at the worst place of the image and the worst colour",
        only_place="",  # a point has no middle
        focus_moves="the object" if request.magnification > 1.0 else "the camera or image plane",
    )


def edge_magnification(state: OpticalState, request: ImagingRequest) -> float | None:
    """The size of the image of the whole object over the object's, by the chief rays of the middle
    colour: with the distortion. None for a point."""
    light = imaging_light(request)
    if not light.object_half_mm:
        return None
    at_edge = (len(reported_fields(light)) - 1) * len(light.wavelengths_nm) + light.reference
    summary = compute_design_summary(replace(state, selected_field_index=at_edge))
    return abs(summary.chief_ray_image_mm[at_edge][1]) / light.object_half_mm


def _facts(design: FoundDesign, request: ImagingRequest) -> list[Fact]:
    measures = design.measures
    assert design.state is not None
    object_mm = float(design.state.lenses[0].z - design.state.source_z)
    facts = [
        Fact("Object to first lens", f"{object_mm:.1f} mm", "to its glass, on the axis"),
        Fact("Last lens to image", f"{measures.room_behind_mm:.1f} mm", "from its glass"),
        Fact("Object to image", f"{object_mm + measures.length_mm:.0f} mm"),
    ]
    times = edge_magnification(design.state, request)
    if times is not None:
        facts.append(Fact("Magnification", f"{times:.3f}\u00d7", "of the whole object, distorted"))
    facts.append(light_lost(design, request.wavelengths_nm))
    return [*facts, *spot_facts(design, len(request.wavelengths_nm) > 1)]


def run(values: Values, news: News, stop: Stop) -> SearchResult:
    """Search with the values of the form (see ``search_adapter``).

    Raises
    ------
    ValueError
        If the values make no sense together, with the reason.
    """
    request = checked_imaging(request_of(values))
    reporter = reporter_of(request)
    steps = Steps(TIMES, shares_of(request), news, {FEW: "Trying every single lens and pair"})
    asked = imaging_form().asked(values)
    try:
        result = find_imaging_lenses(
            request, None, steps, stop, lambda design: steps.show_best(reporter, design)
        )
    except ValueError as reason:  # it makes sense, but there is no lens to try
        why, advice = _why_nothing(request, None)
        return reporter.nothing(asked, why, advice, None, engine_words=[str(reason)])
    if not result.designs:
        why, advice = _why_nothing(request, result)
        return reporter.nothing(
            asked, why, advice, result, THREES_WORDS, engine_words=result.covered
        )
    return reporter.report(asked, result, [], THREES_WORDS)


def _why_nothing(
    request: ImagingRequest, result: TubeLensResult | None
) -> tuple[str, list[Advice]]:
    """Why there is no design, and which rows of the form to change."""
    makers = " or ".join(request.suppliers)
    if result is not None and any(each.allowed for each in result.coverage):
        why = (
            "Every design with this magnification loses light at the rim of a lens, or failed "
            "RayCrafter's full check."
        )
        advice = [
            (OBJECT_NA, "Ask for a smaller NA: the light is then narrower at the lenses."),
            (OBJECT, "Ask for a smaller object."),
        ]
    else:
        why = (
            f"No lenses of {makers} image at {request.magnification:g}\u00d7 with "
            f"{request.least_room_object_mm:g} mm or more at the object, "
            f"{request.least_room_image_mm:g} mm or more at the image and "
            f"{request.longest_mm:g} mm or less in all, and let these colours through."
        )
        advice = [
            ("longest", "Allow a longer design."),
            (ROOM_OBJECT, "Ask for less room at the object."),
            (ROOM_IMAGE, "Ask for less room at the image."),
        ]
    if request.most_lenses < 3:
        advice.append(("lenses", "Allow more lenses."))
    if not request.any_coating:
        advice.append(("coating", "Allow any coating: each lens may then lose more light."))
        if len(request.wavelengths_nm) > 1:
            advice.append((COLOURS, "Ask for a shorter range of wavelengths."))
    return why, advice
