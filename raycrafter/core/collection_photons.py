"""The photons that a phantom's objective collects, sent through a whole bench behind it (#609).

``Traced.of`` sends the photons that score the designs of a search (``collection_phantom.figure_rays``)
from the back of the objective through any bench, whatever stands on it, with each photon's own losses
(``collection._behind_objective``). It says where each is on the image plane and what stopped the
others. ``narrowed`` gives the bench with its lenses in mounts. Used for a design of the user's own
(``own_design_phantom``), for simulated builds (``collection_builds``) and for the page that compares
designs. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import collection
from raycrafter.core.clear_aperture import clear_diameter_in_mount
from raycrafter.core.collection_phantom import PhantomSource, bench_of, figure_rays
from raycrafter.core.collection_trace import light_landed
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.ray_losses import design_losses
from raycrafter.core.scattered_flux import central_shares
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.vendors import load_catalog

# How far the detector may stand behind the last part where the bench has none, and how finely
MOST_TO_DETECTOR_MM, DETECTOR_STEPS_MM = 200.0, (4.0, 0.5, 0.1)


@dataclass(frozen=True)
class Traced:
    """The photons behind one bench: where each is on the image plane, in air (the detector's own
    window is no part of the bench: ``detector_window``), and what is left of it.

    ``weight`` (VARIANTS, photons) is 0 for those that did not get there; ``stopped_at`` the place
    of the element that stopped each, or the number of elements.
    """

    x: np.ndarray
    y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    weight: np.ndarray
    stopped_at: np.ndarray
    reason: str

    @property
    def is_known(self) -> bool:
        """False if the losses are not known, and only what is blocked counts."""
        return not self.reason

    @classmethod
    def of(
        cls,
        state: OpticalState,
        last: int,
        source: PhantomSource,
        start_z: float,
        every: int = 1,
        off_mm: tuple[float, float] = (0.0, 0.0),
    ) -> Traced:
        """The search's photons sent on through ``state`` from the back of its objective, at ``last``.

        ``every``: only each so-many-th of them. ``off_mm``: the light leaves this far off the axis in
        x and in y, as where the objective and the field it scans stand beside it."""
        phantom, _emitter = design_phantom(bench_of(source))
        nm = float(phantom.wavelength_nm)
        start = figure_rays(source).start[:, ::every].copy()
        start[0] += off_mm[0]
        start[1] += off_mm[1]
        count = start.shape[1]
        ones = np.ones(count)
        values = dict(zip("xyLMN", start), z=start_z * ones, i=ones, w=nm / 1000.0 * ones)
        leaving = collection._ObjectiveRays(
            np.empty(0), np.empty(0), values, np.ones(count, dtype=bool), np.zeros(count)
        )
        uncounted = range(last + 1)
        central, reason = central_shares(state, nm, uncounted)
        losses = None if central is None else design_losses(state, nm, leave_out=uncounted)
        labelled = replace(
            state,
            elements=[replace(each, label=str(at)) for at, each in enumerate(state.elements)],
        )
        traced = collection._behind_objective(labelled, build_optic(state), leaving, losses)
        assert traced.at_image is not None and traced.reached_image is not None
        x, y, L, M, N = traced.at_image  # noqa: N806
        elements = len(state.elements)
        stopped_at = np.full(count, elements)
        for place in np.unique(traced.lost_at.astype(str)):
            number = place.split(" ")[0]
            if number.isdigit():
                stopped_at[traced.lost_at == place] = int(number)
        passed = np.ones((3, count)) if traced.passed is None else traced.passed
        rest = 1.0 if central is None else central.up_to(elements)
        arrived = traced.reached_image & np.isfinite(x) & np.isfinite(y) & (N > 0.0)
        x, y, L, M, N = (np.where(arrived, each, 1.0) for each in (x, y, L, M, N))  # noqa: N806
        weight = np.ascontiguousarray(np.where(arrived, passed * rest, 0.0))
        return cls(x, y, L / N, M / N, weight, stopped_at, reason)

    def score(
        self,
        detector: np.ndarray,
        off_mm: float = 0.0,
        variant: int = ASSUMED,
        among: np.ndarray | None = None,
        across_mm: tuple[float, float] = (0.0, 0.0),
    ) -> float:
        """The share of the light on this detector, ``off_mm`` behind the image plane and
        ``across_mm`` off the axis in x and in y."""
        weight = self.weight[variant]
        if among is not None:
            weight = weight * among
        landed = light_landed(
            detector,
            variant if self.is_known else -1,
            self.x + off_mm * self.slope_x - across_mm[0],
            self.y + off_mm * self.slope_y - across_mm[1],
            self.slope_x,
            self.slope_y,
            weight,
        )
        return float(landed) / (len(weight) if among is None else int(among.sum()))

    def share_past(self, place: int) -> float:
        """The share that gets through the element at this place, with no losses in glass."""
        return float(np.mean(self.stopped_at > place))

    def best_place(self, detector: np.ndarray, least_mm: float) -> float:
        """How far behind the image plane most light lands on the detector."""
        low, high, best = least_mm, least_mm + MOST_TO_DETECTOR_MM, least_mm
        for step_mm in DETECTOR_STEPS_MM:
            tried = np.arange(low, high + 0.5 * step_mm, step_mm)
            best = float(tried[int(np.argmax([self.score(detector, at) for at in tried]))])
            low, high = max(least_mm, best - step_mm), best + step_mm
        return best


def narrowed(
    state: OpticalState, last: int, in_mount: bool = False, share: float = 1.0
) -> OpticalState:
    """A copy whose round lenses behind the objective pass light over ``share`` of their width and,
    ``in_mount``, catalogue lenses no further out than their clear aperture."""
    elements = list(state.elements)
    for place, each in enumerate(elements):
        if place <= last or not isinstance(each, PlacedLens) or each.rectangle_mm is not None:
            continue
        most_mm = math.inf
        part = load_catalog().get(each.part_number, each.vendor) if each.vendor else None
        if in_mount and part is not None and not is_window(each):
            most_mm = 0.5 * clear_diameter_in_mount(part)[0]

        def narrow(semi_mm: float, most_mm: float = most_mm) -> float:
            return share * min(semi_mm, most_mm)

        elements[place] = replace(
            each,
            semi_aperture=narrow(each.semi_aperture),
            surfaces=[
                surface
                if surface.semi_aperture_mm is None
                else replace(surface, semi_aperture_mm=narrow(surface.semi_aperture_mm))
                for surface in each.surfaces
            ],
        )
    return replace(state, elements=elements)
