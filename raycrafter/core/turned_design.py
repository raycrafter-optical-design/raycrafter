"""A design that focuses parallel light, turned round to collimate a source (#618).

Light takes the same path backwards, so lenses that focus a parallel beam onto a point make the light
of a source at that point parallel, with the same errors. The search for a collimator
(``collimator_adapter``) therefore looks for a lens that focuses, as a tube lens does, and what it
found is turned round here: the lenses for the bench (``collimating``), for its simulated builds, in
which the source is to be off its place (``to_judge``), and what is said of them, whose
lenses and gaps are then counted from the other end (``adjustments_turned``). It
has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import replace

from raycrafter.core import light_guide, sealed_parts
from raycrafter.core.adjustments import (
    GAP,
    ORDINALS,
    AdjustmentAdvice,
    advice_sentence,
    imaging_advice,
)
from raycrafter.core.assemblies import turned_round
from raycrafter.core.back_aperture import clear_radius_mm
from raycrafter.core.model import OpticalModel
from raycrafter.core.relay_measures import PERFECT_OBJECTIVE_F_NUMBER
from raycrafter.core.state import AnyElement, ObjectPoint, OpticalState
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

FIRST_LENS_MM = 100.0  # where the first lens goes on the bench, if the source has room there
IDEAL_BEHIND_MM = 10.0  # where an ideal lens stands behind light that leaves parallel
PLANE_BEHIND_MM = 50.0  # the evaluation plane behind the last lens, where the light is parallel


def mirrored(elements: Sequence[AnyElement], front_mm: float = 0.0) -> list[AnyElement]:
    """Copies of the elements in the reverse order, each turned round, with the distances between them
    as they were; the first starts at ``front_mm``."""
    end_mm = float(elements[-1].back_z)
    found = []
    for element in reversed(elements):
        (turned,) = turned_round([copy.deepcopy(element)])
        turned.z = front_mm + end_mm - float(element.back_z)
        turned.locked_to_next = False
        found.append(turned)
    return found


def collimating(
    focusing: OpticalState,
    source_mm: float,
    numerical_aperture: float,
    wavelengths_nm: Sequence[float],
    catalog: LensCatalog | None = None,
) -> OpticalState:
    """The bench of a design that focuses, turned round: a source of this width and NA where the focus
    was, the lenses, and parallel light behind them.

    A source with a width is a light guide, whose points all shine along the axis, as a fibre's and
    about as an LED's do; one of no width is a point on the axis. The middle colour is selected.
    """
    model = OpticalModel(load_catalog() if catalog is None else catalog, empty=True)
    state = model.state
    distance_mm = float(focusing.image_z - focusing.elements[-1].back_z)
    first_mm = max(FIRST_LENS_MM, distance_mm + 10.0)
    state.elements = mirrored(focusing.elements, first_mm)
    state.tolerances = copy.deepcopy(focusing.tolerances)
    # The user's own lenses may hold a part in one housing (``own_design``). They were turned round to
    # focus, so here it stands as its inputs say
    state.instruments = copy.deepcopy(focusing.instruments)
    state.assembly_names = dict(focusing.assembly_names)
    state.next_assembly_id = focusing.next_assembly_id
    sealed_parts.lock_inside(state)
    state.source_gap_locked = False
    state.source_z = first_mm - distance_mm
    state.image_z = float(state.elements[-1].back_z) + PLANE_BEHIND_MM
    wavelengths = [float(each) for each in wavelengths_nm]
    points = [
        ObjectPoint(numerical_aperture=numerical_aperture, wavelength_nm=each)
        for each in wavelengths
    ]
    state.fields = [*points]
    state.selected_field_index = len(wavelengths) // 2
    if source_mm > 0.0:
        light_guide.set_light_guide(state, source_mm, numerical_aperture)
    return state


def with_ideal_lens(state: OpticalState) -> OpticalState:
    """A collimator with an ideal lens behind it, which makes an image of its parallel light and has no
    errors of its own."""
    model = OpticalModel(empty=True)
    model.state = copy.deepcopy(state)
    last = len(model.state.elements) - 1
    last_z = float(model.state.elements[last].back_z)
    widest = max(2.0 * float(clear_radius_mm(each) or 0.0) for each in state.elements)
    focal_mm = PERFECT_OBJECTIVE_F_NUMBER * widest
    lens = model.make_paraxial_lens(focal_mm, last_z + IDEAL_BEHIND_MM, 2.0 * widest)
    model.insert_element(lens)
    model.set_image_z(last_z + IDEAL_BEHIND_MM + focal_mm)
    model.set_element_tolerances(
        last + 1, decentre_mm=0.0, tilt_deg=0.0, gap_mm=0.0, focal_length_percent=0.0
    )
    model.set_element_tolerances(last, gap_mm=0.0)
    return model.state


def to_judge(focusing: OpticalState, request: TubeLensRequest) -> OpticalState:
    """The same design as it will stand, to simulate builds of: a source, the lenses turned round, and an
    ideal lens that shows how parallel the light is. In the design that focuses, an error of "the source"
    would be one of the parallel beam, which costs something else.

    The source is as wide, and shines into the angle, that the beam of the ``request`` and its spread stand
    for."""
    source_mm = 2.0 * request.focal_length_mm * math.tan(math.radians(request.field_deg))
    aperture = 0.5 * request.beam_diameter_mm / request.focal_length_mm
    return with_ideal_lens(collimating(focusing, source_mm, aperture, request.wavelengths_nm))


def adjustments_turned(advice: AdjustmentAdvice, lens_count: int) -> AdjustmentAdvice:
    """The advice on what to make adjustable, with lenses and gaps counted from the other end."""

    def gap(number: int) -> int:
        return lens_count - number

    needed = []
    for each in advice.needed:
        if each.kind == GAP:
            number = gap(each.number)
            what = f"the {ORDINALS[number - 1]} gap (between lens {number} and lens {number + 1})"
        else:
            number = lens_count + 1 - each.number
            what = each.what.replace(f"lens {each.number}", f"lens {number}", 1)
        needed.append(replace(each, what=what, number=number))
    turned = replace(
        advice,
        needed=needed,
        tried=[],
        fixed_gaps=sorted(gap(each) for each in advice.fixed_gaps),
        focus_what="moving the source",
    )
    return replace(turned, advice=advice_sentence(turned))


def advice_for_collimator(
    focusing: OpticalState,
    request: TubeLensRequest,
    progress: Callable[[float, str], None],
    stop: Callable[[], bool],
) -> AdjustmentAdvice:
    """What to make adjustable in a collimator, from the same bench as its builds (``to_judge``). Lenses
    and gaps are counted as in the design that focuses, as everything else the search says is."""
    judged = to_judge(focusing, request)
    ideal = judged.elements[-1]
    image_mm = float(judged.image_z - ideal.back_z)
    advice = imaging_advice(
        judged,
        [float(each) for each in request.wavelengths_nm],
        progress=progress,
        stop=stop,
        source_per_focus=(request.focal_length_mm / image_mm) ** 2,
    )
    return adjustments_turned(advice, len(sealed_parts.parts(focusing)))
