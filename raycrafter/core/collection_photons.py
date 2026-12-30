"""The light that a search for a collection path is about, sent through a whole bench (#609).

``Traced.of`` sends the rays that score the designs of a search (``Light``: the photons that a
phantom's objective collects, or a light guide's rays) from where they start through any bench,
whatever stands on it, with each one's own losses (``collection._behind_objective``). It says where
each is on the image plane and what stopped the others. ``narrowed`` gives the bench with its lenses
in mounts. Used for a design of the user's own (``own_design_phantom``), for simulated builds
(``collection_builds``) and for the page that compares designs. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from raycrafter.core import collection
from raycrafter.core.clear_aperture import clear_diameter_in_mount
from raycrafter.core.collection_problem import scoring_rays
from raycrafter.core.collection_scene import CollectionScene
from raycrafter.core.collection_trace import light_landed
from raycrafter.core.face_reflection import ASSUMED, VARIANTS
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_losses import design_losses
from raycrafter.core.scattered_flux import CentralShares, central_shares
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.windows import is_window
from raycrafter.lenscatalog.vendors import load_catalog

# How far the detector may stand behind the last part where the bench has none, and how finely
MOST_TO_DETECTOR_MM, DETECTOR_STEPS_MM = 200.0, (4.0, 0.5, 0.1)


@dataclass(frozen=True)
class Light:
    """The rays that score a search's designs, where they set out.

    Attributes
    ----------
    start : ndarray
        As ``collection_trace.Rays.start``: (5, rays).
    colour : ndarray
        Each ray's place in ``wavelengths_nm``.
    wavelengths_nm : tuple of float
    last : int
        The place of the last element that they have passed: the objective's; -1 for a light guide.
    """

    start: np.ndarray
    colour: np.ndarray
    wavelengths_nm: tuple[float, ...]
    last: int

    @classmethod
    def of(cls, scene: CollectionScene, last: int) -> Light:
        """That of a search's scene, from the element at ``last`` on."""
        rays = scoring_rays(scene)
        return cls(rays.start, np.asarray(rays.colour), tuple(scene.wavelengths_nm), last)

    def two_colours(self) -> Light:
        """The rays of two colours, a quarter of the way in from either end; all of them if there are no
        more than two."""
        count = len(self.wavelengths_nm)
        if count <= 2:
            return self
        kept = sorted({round(0.25 * (count - 1)), round(0.75 * (count - 1))})
        mine = np.isin(self.colour, kept)
        return replace(
            self,
            start=self.start[:, mine],
            colour=np.searchsorted(kept, self.colour[mine]),
            wavelengths_nm=tuple(self.wavelengths_nm[each] for each in kept),
        )

    def fewer(self, every: int) -> Light:
        """Each so-many-th ray of every colour."""
        if every == 1:
            return self
        kept = np.sort(
            np.concatenate(
                [
                    np.flatnonzero(self.colour == colour)[::every]
                    for colour in range(len(self.wavelengths_nm))
                ]
            )
        )
        return replace(self, start=self.start[:, kept], colour=self.colour[kept])


Central = tuple[CentralShares | None, str]  # as ``scattered_flux.central_shares`` gives


def central_losses(state: OpticalState, light: Light) -> dict[float, Central]:
    """By wavelength, what glass and coatings take of the light's central ray. A build with parts a little
    off their places has those of the design."""
    uncounted = range(light.last + 1)
    return {nm: central_shares(state, nm, uncounted) for nm in light.wavelengths_nm}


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
        light: Light,
        start_z: float,
        off_mm: tuple[float, float] = (0.0, 0.0),
        central: Mapping[float, Central] | None = None,
    ) -> Traced:
        """The light sent through ``state`` from ``start_z``. ``off_mm``: it sets out this far off the
        axis in x and in y, as where the objective and the field it scans, or the guide, stand beside
        it. ``central``: ``central_losses`` of these colours, if they are known already."""
        if central is None:
            central = central_losses(state, light)
        count, elements, last = light.start.shape[1], len(state.elements), light.last
        x, y, slope_x, slope_y = np.zeros((4, count))
        weight, stopped_at = np.zeros((VARIANTS, count)), np.full(count, elements)
        reason = ""
        labelled = replace(
            state,
            elements=[replace(each, label=str(at)) for at, each in enumerate(state.elements)],
        )
        optic = build_optic(state)
        uncounted = range(last + 1)
        for colour, nm in enumerate(light.wavelengths_nm):
            mine = np.flatnonzero(light.colour == colour)
            if not len(mine):
                continue
            start = light.start[:, mine].copy()
            start[0] += off_mm[0]
            start[1] += off_mm[1]
            ones = np.ones(len(mine))
            values = dict(zip("xyLMN", start), z=start_z * ones, i=ones, w=nm / 1000.0 * ones)
            leaving = collection._ObjectiveRays(
                np.empty(0),
                np.empty(0),
                values,
                np.ones(len(mine), dtype=bool),
                np.zeros(len(mine)),
            )
            along, why = central[nm]
            losses = None if along is None else design_losses(state, nm, leave_out=uncounted)
            traced = collection._behind_objective(
                labelled, optic, leaving, losses, first=1 if last < 0 else None
            )
            assert traced.at_image is not None and traced.reached_image is not None
            at_x, at_y, L, M, N = traced.at_image  # noqa: N806
            for place in np.unique(traced.lost_at.astype(str)):
                number = place.split(" ")[0]
                if number.isdigit():
                    stopped_at[mine[traced.lost_at == place]] = int(number)
            passed = np.ones((VARIANTS, len(mine))) if traced.passed is None else traced.passed
            rest = 1.0 if along is None else along.up_to(elements)
            arrived = traced.reached_image & np.isfinite(at_x) & np.isfinite(at_y) & (N > 0.0)
            at_x, at_y, L, M, N = (  # noqa: N806
                np.where(arrived, each, 1.0) for each in (at_x, at_y, L, M, N)
            )
            x[mine], y[mine], slope_x[mine], slope_y[mine] = at_x, at_y, L / N, M / N
            weight[:, mine] = np.where(arrived, passed * rest, 0.0)
            reason = reason or why
        return cls(x, y, slope_x, slope_y, weight, stopped_at, reason)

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
