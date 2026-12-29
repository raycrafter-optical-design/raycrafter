"""A design that focuses parallel light, turned round to collimate a source (#618).

Light takes the same path backwards, so lenses that focus a parallel beam onto a point make the light
of a source at that point parallel, with the same errors. The search for a collimator
(``collimator_adapter``) therefore looks for a lens that focuses, as a tube lens does, and what it
found is turned round here: the lenses for the bench (``collimating``), and what is said of
them, whose lenses and gaps are then counted from the other end (``adjustments_turned``). It
has no Qt code.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import replace

from raycrafter.core import light_guide
from raycrafter.core.adjustments import GAP, ORDINALS, AdjustmentAdvice, advice_sentence
from raycrafter.core.assemblies import turned_round
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import AnyElement, ObjectPoint, OpticalState
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.lenscatalog.vendors import load_catalog

FIRST_LENS_MM = 100.0  # where the first lens goes on the bench, if the source has room there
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
