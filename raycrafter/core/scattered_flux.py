"""The light of a tissue phantom at each place of a design, with what glass and coatings take
(#540).

``scattered_collection`` counts the photons still going at each place: geometric shares. Here
each photon also carries what the glass faces behind the objective have passed of it, at its own
angle of incidence at each (``ray_losses``), so that the light at a place is the sum of what
its photons still carry. The losses that are not worked out ray by ray (absorption in the
glass and in filled gaps, black boxes with a measured transmission, polarising parts) multiply
in as ``transmission`` has them along the central ray of the field nearest the axis, at the
phantom's wavelength, each from the place behind its element on (``CentralShares``).

As for the light delivered (``collection``), the objective's own losses are left out: the light
at the objective's back aperture is what it lets through. Where a loss is not known (a black box
without measured data, a central ray that is blocked), there is no light with losses, only the
geometric shares, and ``PlaceFlux.reason`` says why.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core.face_reflection import ASSUMED, VARIANTS
from raycrafter.core.state import ObjectPoint, OpticalState
from raycrafter.core.transmission import TransmissionResult, compute_transmission
from raycrafter.lenscatalog.catalog import LensCatalog


@dataclass(frozen=True)
class CentralShares:
    """What the losses that are not taken ray by ray pass, along the central ray.

    Attributes
    ----------
    result : TransmissionResult
        The central ray's transmission behind the objective, at the phantom's wavelength.
    """

    result: TransmissionResult

    def up_to(self, element_index: int) -> float:
        """What they pass from the objective to just behind an element: the glass of the
        lenses and the black boxes up to it, the filled gaps in front of it, and the polarising
        parts up to it."""
        result = self.result
        passed = [lens.glass for lens in result.lenses if lens.element_index <= element_index]
        passed += [
            box.transmission for box in result.black_boxes if box.element_index <= element_index
        ]
        # A filled gap has the index of the element in front of it
        passed += [
            medium.internal_transmission
            for medium in result.media
            if medium.element_index < element_index
        ]
        share = 1.0
        if result.polarisation is not None:
            behind = [
                step.share
                for step in result.polarisation.steps
                if step.element_index <= element_index
            ]
            share = behind[-1] if behind else 1.0
        return float(np.prod(passed)) * share

    @property
    def in_all(self) -> float:
        """What they pass up to the image plane."""
        return self.result.without_surfaces


def central_shares(
    state: OpticalState,
    wavelength_nm: float,
    uncounted: Collection[int],
    catalog: LensCatalog | None = None,
) -> tuple[CentralShares | None, str]:
    """The central ray's losses behind the objective at the phantom's wavelength; (None, why)
    if they are not known.

    The central ray is that of the object point nearest the axis, taken at ``wavelength_nm``
    whatever its own wavelength is.
    """
    nearest = min(
        (math.hypot(light.height_x_mm, light.height_y_mm), number)
        for number, light in enumerate(state.fields)
        if isinstance(light, ObjectPoint)
    )[1]
    fields = list(state.fields)
    fields[nearest] = replace(fields[nearest], wavelength_nm=wavelength_nm)
    at_wavelength = replace(state, fields=fields)
    result = compute_transmission(at_wavelength, nearest, catalog, leave_out=uncounted)
    if result.unavailable_reason:
        return None, result.unavailable_reason
    return CentralShares(result), ""


@dataclass(frozen=True)
class PlaceFlux:
    """The light at one place with the glass and coating losses behind the objective.

    Attributes
    ----------
    of_emitted, of_oba : float
        As shares of the light emitted, and of the light leaving the objective. NaN if the
        losses are not known.
    standard_error_of_emitted, standard_error_of_oba : float
        From the spread of the replicates (NaN with one).
    range_of_oba : tuple of (float, float)
        The least and the most ``of_oba`` can be, by how coatings known only at normal
        incidence do at an angle (``face_reflection``).
    """

    of_emitted: float = math.nan
    of_oba: float = math.nan
    standard_error_of_emitted: float = math.nan
    standard_error_of_oba: float = math.nan
    range_of_oba: tuple[float, float] = (math.nan, math.nan)


@dataclass
class ReplicateLight:
    """One replicate's photons behind the objective, as ``place_fluxes`` needs them.

    Attributes
    ----------
    emitted : int
        The photons emitted.
    stopped_at : numpy.ndarray
        For each photon leaving the objective, the index of the element that stopped it;
        ``len(elements)`` if it was lost at the image plane, one more if at the detector, and
        two more if it was delivered.
    passed_by_element : dict of int to numpy.ndarray
        What the faces of each element passed of each photon (``RayLosses.by_element``).
    """

    emitted: int
    stopped_at: np.ndarray
    passed_by_element: dict[int, np.ndarray]


def _spread(values: list[float]) -> float:
    """The standard error of the mean of the replicates' values (NaN with one)."""
    if len(values) < 2 or not np.all(np.isfinite(values)):
        return math.nan
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def place_fluxes(
    replicates: list[ReplicateLight],
    stages: list[int],
    central: CentralShares,
) -> list[PlaceFlux]:
    """The light with losses at each place behind the objective.

    Parameters
    ----------
    replicates : list of ReplicateLight
    stages : list of int
        One for each place, in order: the photons still going there are those whose
        ``stopped_at`` is greater. The index of the element for the place behind it, and
        ``len(elements)`` and one more for the image plane and the detector (where every
        element's losses count).
    central : CentralShares
        The losses not taken ray by ray.
    """
    fluxes = []
    for stage in stages:
        light = []  # each replicate's, shape (VARIANTS,)
        for each in replicates:
            going = each.stopped_at > stage
            passed = np.ones((VARIANTS, int(going.sum())))
            for element_index, share in each.passed_by_element.items():
                if element_index <= stage:
                    passed = passed * share[:, going]
            light.append(passed.sum(axis=1))
        rest = central.up_to(stage)
        summed = rest * np.sum(light, axis=0)
        emitted = sum(each.emitted for each in replicates)
        at_oba = sum(each.stopped_at.size for each in replicates)
        of_oba = summed / at_oba if at_oba else np.full(VARIANTS, math.nan)
        fluxes.append(
            PlaceFlux(
                of_emitted=float(summed[ASSUMED] / emitted),
                of_oba=float(of_oba[ASSUMED]),
                standard_error_of_emitted=_spread(
                    [rest * one[ASSUMED] / each.emitted for one, each in zip(light, replicates)]
                ),
                standard_error_of_oba=_spread(
                    [
                        rest * one[ASSUMED] / each.stopped_at.size
                        if each.stopped_at.size
                        else math.nan
                        for one, each in zip(light, replicates)
                    ]
                ),
                range_of_oba=(float(np.min(of_oba)), float(np.max(of_oba))),
            )
        )
    return fluxes
