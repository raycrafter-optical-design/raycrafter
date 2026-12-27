"""The object points that stand for a tissue phantom's emitter: its unscattered rays.

With a tissue phantom (``phantom_settings``) the fields are object points at the middle of the
emitter's thickness, on the axis and at its edge in y. They are the light that crosses the tissue
without being scattered, and every analysis but the photons' uses them. This module says where
they are and how wide their cones are (``emitter_points``).

**Where they start.** Inside the tissue, so their light crosses the tissue at its own index and is
refracted at its top. The optical system starts at the source plane, so a point holds how deep it
is and in what index (``ObjectPoint.in_tissue``) and its rays are launched where they cross the
source plane, already refracted (``field_launch``). That is exact, as the photons are launched
(``scattered_collection``), and no surface is added to the design.

**How wide they are.** They fill the objective (``objective_cone``):

- with an NA that is stated (a datasheet objective, a black box, a published objective), to that
  NA, each cone about the axis, as an objective is telecentric towards the sample;
- otherwise as wide as the marked back aperture, else the aperture stop, else the first element
  that is not a window lets light through on the axis, found by tracing. The cones are about the
  axis with a back aperture marked, else about the direction to the first element.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.field_launch import launch_from_point, transmitted
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import trace_reference_rays
from raycrafter.core.scattered_collection import tissue_top_z
from raycrafter.core.state import ObjectPoint, OpticalState, PlacedLens, PointInTissue
from raycrafter.core.stated_aperture import stated_lens_aperture
from raycrafter.core.stop import stop_index, stop_radius_mm
from raycrafter.core.tissue_scattering import UM_PER_MM, Emitter, TissuePhantom
from raycrafter.core.windows import is_window

NA_DECIMALS = 5  # a traced NA is rounded down to these, so that it reads well and gets through

# The NA of the points while there is no objective to fill
NA_WITHOUT_OBJECTIVE = 0.1
# A ray's NA is less than the least index on its way, or it is totally reflected
LARGEST_SHARE_OF_INDEX = 0.999
# The widest cone is found with one trace of this many rays (in y, and as many in x), each
# 0.2 % wider than the last. One trace, as it is made while an element is dragged.
SEARCH_RAYS = 3000
NARROWEST_SHARE = 2e-3  # of the largest NA: the first of them
REMEMBERED_CONES = 32

_cones: OrderedDict[str, float | None] = OrderedDict()


@dataclass(frozen=True)
class ObjectiveCone:
    """The cone that fills the objective: its NA, whether it is about the axis for every point
    (else towards the first element), and whether there is an objective to fill."""

    numerical_aperture: float
    about_axis: bool
    fills_objective: bool = True


NO_OBJECTIVE = ObjectiveCone(NA_WITHOUT_OBJECTIVE, about_axis=False, fills_objective=False)


def emitter_points(
    state: OpticalState, phantom: TissuePhantom, emitter: Emitter
) -> list[ObjectPoint]:
    """An object point on the axis and one at the emitter's edge in y (the axis alone for a
    pencil), at the middle of the emitter's thickness, their cones filling the objective."""
    middle_mm = (emitter.depth_um + 0.5 * emitter.thickness_um) / UM_PER_MM
    # Under a coverslip the tissue's top may be a few um behind the source plane
    depth_mm = middle_mm - (tissue_top_z(state) - state.source_z)
    in_tissue = PointInTissue(depth_mm, phantom.refractive_index)
    cone = objective_cone(state, in_tissue, phantom.wavelength_nm)
    edge_mm = emitter.lateral_half_extent_mm()[1]
    return [
        ObjectPoint(
            height_y_mm=height_mm,
            numerical_aperture=cone.numerical_aperture,
            wavelength_nm=phantom.wavelength_nm,
            in_tissue=replace(in_tissue, cone_about_axis=cone.about_axis),
        )
        for height_mm in ([0.0, edge_mm] if edge_mm > 0.0 else [0.0])
    ]


def objective_cone(
    state: OpticalState, in_tissue: PointInTissue, wavelength_nm: float
) -> ObjectiveCone:
    """The cone from a point on the axis in the tissue that fills the design's objective (see
    the module's description); ``NO_OBJECTIVE`` with none that lets light through."""
    front = next(
        (
            index
            for index, element in enumerate(state.elements)
            if element.surface_count
            and not is_window(element)
            and not state.is_in_front_of_source(element)
        ),
        None,
    )
    if front is None or not state.focusing_elements:
        return NO_OBJECTIVE
    media = [state.medium_at_source(), *(state.medium_behind(index) for index in range(front))]
    least_index = min(in_tissue.index, *(medium_index(medium, wavelength_nm) for medium in media))
    largest_na = LARGEST_SHARE_OF_INDEX * least_index
    marked = back_aperture_index(state)
    stated = _stated_na(state.elements[front])
    if stated is not None:
        return ObjectiveCone(min(stated, largest_na), about_axis=True)
    last = next((index for index in (marked, stop_index(state)) if index is not None), front)
    widest = _widest_na(state, max(last, front), in_tissue, wavelength_nm, largest_na)
    if widest is None:
        return NO_OBJECTIVE
    return ObjectiveCone(widest, about_axis=marked is not None)


def _stated_na(element: object) -> float | None:
    """The NA an objective is stated to have, if it is one with its sample side to the light:
    for a datasheet objective what its back aperture lets through of it. None if not stated."""
    if not isinstance(element, PlacedLens):
        return None
    if element.objective is not None:
        return stop_radius_mm(element) / element.objective.focal_length_mm
    stated, sample_in_front = stated_lens_aperture(element)
    return stated if sample_in_front else None


def _widest_na(
    state: OpticalState,
    last_element: int,
    in_tissue: PointInTissue,
    wavelength_nm: float,
    largest_na: float,
) -> float | None:
    """The NA of the widest cone from the point on the axis that gets through the elements up to
    ``last_element``, up to ``largest_na``; None if none does. An obstruction is seen through: it
    is a hole in the cone, not its edge."""
    point = ObjectPoint(
        numerical_aperture=largest_na,
        wavelength_nm=wavelength_nm,
        in_tissue=replace(in_tissue, cone_about_axis=True),
    )
    elements = state.elements[: last_element + 1]
    cut_off = OpticalState(
        elements=elements,
        fields=[point],
        source_z=state.source_z,
        source_medium=state.source_medium,
        image_z=elements[-1].back_z + 1.0,
    )
    key = repr(cut_off)
    if key in _cones:
        _cones.move_to_end(key)
        return _cones[key]
    optic = build_optic(cut_off)
    shares = np.geomspace(NARROWEST_SHARE, 1.0, SEARCH_RAYS)  # of ``largest_na``
    nothing = np.zeros_like(shares)
    rays = launch_from_point(
        cut_off, point, optic, np.append(nothing, shares), np.append(shares, nothing)
    )
    trace_reference_rays(optic, rays)
    stopped = ~transmitted(rays).reshape(2, -1).all(axis=0)  # in y or in x
    first_stopped = int(np.argmax(stopped)) if stopped.any() else SEARCH_RAYS
    share = shares[first_stopped - 1] if first_stopped else 0.0
    widest = math.floor(share * largest_na * 10**NA_DECIMALS) / 10**NA_DECIMALS
    _cones[key] = widest if widest > 0.0 else None
    if len(_cones) > REMEMBERED_CONES:
        _cones.popitem(last=False)
    return _cones[key]


def on_source_plane(point: ObjectPoint) -> ObjectPoint:
    """An ordinary object point in place of an emitter's, for a design without its phantom."""
    return replace(point, numerical_aperture=NA_WITHOUT_OBJECTIVE, in_tissue=None)


def held_cone_note(state: OpticalState) -> str:
    """What to know about a search of a phantom's design that keeps the light as it is: its cones
    are as wide as the design lets through now, and widen or narrow once it is changed. "" where
    their NA is a stated one, or there is no phantom."""
    light = state.fields[0] if state.fields else None
    if not isinstance(light, ObjectPoint) or light.in_tissue is None:
        return ""
    if state.fields_fill_stop and stop_index(state) is not None:
        return ""
    first = state.first_lens_behind_windows()
    if first is None or _stated_na(first) is not None:
        return ""
    return (
        f"The unscattered rays are kept at their present NA, {light.numerical_aperture:.2f}, in the "
        "search. They fill the objective again once the design is changed, so its numbers then "
        "differ if another NA gets through"
    )


def unscattered_rays_text(state: OpticalState) -> str:
    """One line on the design's unscattered rays, e.g. "Unscattered rays fill the objective,
    NA 0.80" ("" with no phantom)."""
    points = [light for light in state.fields if isinstance(light, ObjectPoint)]
    if state.tissue_phantom is None or not points or points[0].in_tissue is None:
        return ""
    if state.fields_fill_stop and stop_index(state) is not None:
        return "Unscattered rays fill the aperture stop"
    aperture = f"NA {points[0].numerical_aperture:.2f}"
    cone = objective_cone(state, points[0].in_tissue, points[0].wavelength_nm)
    if not cone.fills_objective:
        return f"Unscattered rays: {aperture} until there is an objective"
    return f"Unscattered rays fill the objective, {aperture}"
