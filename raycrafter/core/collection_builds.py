"""What a collection path delivers once it is built: simulated builds of a design (#609).

A design is scored with every part exactly in its place. Nobody builds it so. Here a design is built
``BUILDS`` times, each time with random errors (``BuildErrors``, which the search's form asks for),
each drawn evenly within plus or minus its limit:

- **the objective** off the axis, in x and in y. The field that the laser scans goes with it, as the
  laser comes to a focus on the objective's own axis, so the light leaves at the same angles beside the
  place it should. Where the light comes from **a light guide**, its end is off the axis in its place;
- **each lens** off the axis in x and y, tilted about x and y, and moved along the axis on its own;
  its focal length longer or shorter;
- **each mirror**, those in cage cubes too, tilted as a lens is;
- **the detector** off the axis in x and y, and along the axis.

The rays that score the design (``collection_photons.Light``) are sent through each build, every
``EVERY``-th of them. The same photons through the design as drawn say how much that build *loses*,
which is taken off the design's own score: so the chance in a smaller number of photons falls out.
Of several colours two stand for all in the builds, as each colour is traced apart: what nine builds in
ten reach came out within 0.3 points of that with five (three designs, 261229).
Designs are compared fairly, as lens 1 of each has the same errors in the same build (``_draws``).

Each build counts **as placed**, and with the detector then **set for most light**: slid by hand
within ``TRAVEL_MM``, as one does with a signal to look at, along the axis, in x and y, or in all three
(``MOVES``): so one sees which mount is worth having. Designs are ordered by the way the user can
move it. What is given is
what nine builds in ten reach (``at_least``).

``one_at_a_time`` says which error matters: what is lost with one part at the end of one of its limits
and all else perfect. ``curve`` follows one error past its limit, and ``room`` reads off how far it may
go for a loss of so many points. ``where_light_goes`` accounts for all of the light.

Left out: windows, irises and the walls of cubes off their place, wedge and thickness errors of the
glass, a tilted detector or objective, and dirt. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from raycrafter.core.collection_build_errors import ACROSS, ALL_WAYS, ALONG, FIXED, BuildErrors
from raycrafter.core.collection_phantom import _objective_index, start_z_mm
from raycrafter.core.collection_photons import Central, Light, Traced, central_losses, narrowed
from raycrafter.core.collection_scene import CollectionScene, detector_array
from raycrafter.core.collection_trace import _on_detector
from raycrafter.core.detector_window import without_window
from raycrafter.core.face_reflection import ASSUMED
from raycrafter.core.perturbation import ElementErrors, perturbed
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.windows import is_window

BUILDS = 200
PHOTONS = 4096  # about so many go through each build
SEED = 609
IN_TEN = 9  # builds in ten reach the figure that is given
TRAVEL_MM = 2.0  # how far the detector can be slid, either way
FEW_POINTS = 0.02  # a loss that ``room`` asks about: 2 points of light
OBJECTIVE, DETECTOR, LENS, MIRROR = "objective", "detector", "lens", "mirror"
_STREAMS = {OBJECTIVE: 0, DETECTOR: 1, LENS: 2, MIRROR: 3}


@dataclass(frozen=True)
class Builds:
    """The simulated builds of one design; shares of the light, as ``FoundDesign.score``.

    Attributes
    ----------
    errors : BuildErrors
    designed : float
        With every part in its place.
    as_placed, adjusted : tuple of float
        Of each build: as it is, and once its detector is set for most light in x, y and z.
    along, across : tuple of float
        The same with the detector slid along the axis only, and in x and y only.
    moves : str
        How the user can move it, one of ``MOVES``.
    """

    errors: BuildErrors
    designed: float
    as_placed: tuple[float, ...] = field(repr=False)
    adjusted: tuple[float, ...] = field(repr=False)
    along: tuple[float, ...] = field(default=(), repr=False)
    across: tuple[float, ...] = field(default=(), repr=False)
    moves: str = FIXED

    def shares(self, moves: str) -> tuple[float, ...]:
        """Every build with its detector set in one of the ways of ``MOVES``."""
        return {
            FIXED: self.as_placed,
            ALONG: self.along,
            ACROSS: self.across,
            ALL_WAYS: self.adjusted,
        }[moves]

    def reaches(self, moves: str) -> float:
        """What nine builds in ten reach with the detector set in that way."""
        return reached(self.shares(moves))

    @property
    def own_way(self) -> tuple[float, ...]:
        """Every build with the detector set as the user can set it."""
        return self.shares(self.moves)

    @property
    def at_least(self) -> float:
        """What nine builds in ten reach."""
        return reached(self.as_placed)

    @property
    def adjusted_at_least(self) -> float:
        """What nine builds in ten reach once the detector is set for most light."""
        return reached(self.adjusted)


def reached(shares: tuple[float, ...]) -> float:
    """What ``IN_TEN`` in ten of these are at least."""
    return float(np.quantile(shares, 1.0 - IN_TEN / 10.0))


@dataclass(frozen=True)
class Loss:
    """What one error alone costs (``one_at_a_time``): ``part`` "Lens 2", ``part_number``, ``kind`` of
    ``KINDS``, and the points of light ``lost`` (a share) at the end of its limit, the worse way."""

    part: str
    part_number: str
    kind: str
    lost: float


@dataclass(frozen=True)
class Fate:
    """Where some of the light ends: in words, and its share."""

    key: str
    what: str
    share: float


class BuildablePath:
    """A design behind a phantom's objective or a light guide, to be built with errors.

    Parameters
    ----------
    state : OpticalState
        With its objective marked, as every design of a search for a phantom is. It is not changed.
    scene : CollectionScene
        What the search was asked for: its light and its detector.
    photons : int
        About how many go through each build.
    """

    def __init__(
        self,
        state: OpticalState,
        scene: CollectionScene,
        photons: int = PHOTONS,
    ) -> None:
        detector = scene.detector
        self.source_name = scene.source_name
        last = _objective_index(state) if scene.from_objective else -1
        assert last is not None
        state, _window = without_window(state, detector.part)  # it is in ``self.detector``
        self.last, self.light = last, Light.of(scene, last)
        self.has_window = detector.part is not None and detector.part.window is not None
        self.detector, depth_mm = detector_array(detector, scene.wavelengths_nm)
        bare = copy.copy(state)
        bare.detector, bare.image_semi_aperture_mm = None, None
        self.state = narrowed(bare, last, in_mount=True)
        self.start_z = start_z_mm(state) if scene.from_objective else float(state.source_z)
        few = self.light.two_colours()
        self.few_light = few.fewer(max(1, few.start.shape[1] // photons))
        self.lenses: list[int] = []
        self.mirrors: list[int] = []
        for place, each in enumerate(state.elements):
            if place > last and isinstance(each, PlacedLens) and not is_window(each):
                self.lenses.append(place)
            elif place > last and isinstance(each, PlacedMirror):
                self.mirrors.append(place)
        # How far the detector can go towards the last part before its housing touches it
        self.free_mm = float(state.image_z - depth_mm - state.elements[-1].back_z)
        self.nearest_mm = -min(max(self.free_mm, 0.0), TRAVEL_MM)

    @cached_property
    def whole(self) -> Traced:
        """All of the photons through the design as drawn."""
        return Traced.of(self.state, self.light, self.start_z)

    @cached_property
    def designed(self) -> float:
        """The design's own score."""
        return self.whole.score(self.detector)

    @cached_property
    def _central(self) -> dict[float, Central]:
        return central_losses(self.state, self.few_light)

    @cached_property
    def _few(self) -> Traced:
        """The builds' photons through the design as drawn."""
        return self.traced({})

    def traced(
        self, errors: dict[int, ElementErrors], off_mm: tuple[float, float] = (0.0, 0.0)
    ) -> Traced:
        """The builds' photons through a build with these errors, its objective or guide
        ``off_mm``."""
        built = perturbed(self.state, errors) if errors else self.state
        return Traced.of(built, self.few_light, self.start_z, off_mm, self._central)

    def share(
        self,
        traced: Traced,
        across_mm: tuple[float, float] = (0.0, 0.0),
        along_mm: float = 0.0,
    ) -> float:
        """What a build delivers: the design's score less what the same photons lose."""
        there = traced.score(self.detector, along_mm, across_mm=across_mm)
        return min(max(self.designed + there - self._few_score, 0.0), 1.0)

    @cached_property
    def _few_score(self) -> float:
        return self._few.score(self.detector)

    def set_for_most(
        self, traced: Traced, start: tuple[float, float, float], moves: str = ALL_WAYS
    ) -> float:
        """What a build delivers with its detector slid from ``start`` (x, y, z) to where most
        light lands, in the directions that it can be ``moves``."""
        goes_along, goes_across = moves in (ALONG, ALL_WAYS), moves in (ACROSS, ALL_WAYS)
        axes = (*((0, 1) if goes_across else ()), *((2,) if goes_along else ()))
        most, place = self.share(traced, start[:2], start[2]), np.array(start)
        there = traced.weight[ASSUMED] > 0.0
        if not there.any():
            return most
        for along_mm in np.linspace(self.nearest_mm, TRAVEL_MM, 7) if goes_along else start[2:]:
            x, y = start[:2]
            if goes_across:
                x = float(np.median((traced.x + along_mm * traced.slope_x)[there]))
                y = float(np.median((traced.y + along_mm * traced.slope_y)[there]))
                x, y = (min(max(each, -TRAVEL_MM), TRAVEL_MM) for each in (x, y))
            share = self.share(traced, (x, y), float(along_mm))
            if share > most:
                most, place = share, np.array([x, y, along_mm])
        for step_mm in (0.3, 0.1):
            for axis in axes:
                for way in (-step_mm, step_mm):
                    tried = place.copy()
                    tried[axis] += way
                    least = self.nearest_mm if axis == 2 else -TRAVEL_MM
                    if not least <= tried[axis] <= TRAVEL_MM:
                        continue
                    share = self.share(traced, (tried[0], tried[1]), tried[2])
                    if share > most:
                        most, place = share, tried
        return most

    def part(self, place: int) -> tuple[str, str]:
        """What the element at this place is called, and its part number."""
        element = self.state.elements[place]
        if place in self.lenses:
            number = getattr(element, "part_number", "") or element.name
            return f"Lens {self.lenses.index(place) + 1}", number
        if place in self.mirrors:
            which = f" {self.mirrors.index(place) + 1}" if len(self.mirrors) > 1 else ""
            return f"Mirror{which}", ""
        return element.name, ""


def simulated(
    path: BuildablePath,
    errors: BuildErrors,
    builds: int | None = None,
    threads: int = 1,
    moves: str = FIXED,
) -> Builds:
    """Build a design ``BUILDS`` times, or ``builds`` (see the module docstring). ``moves``: how the
    user can move its detector."""
    builds = BUILDS if builds is None else builds
    objective = _draws(OBJECTIVE, 0, builds, 2) * errors.objective_mm
    limits = [errors.detector_mm, errors.detector_mm, errors.detector_along_mm]
    detector = _draws(DETECTOR, 0, builds, 3) * limits
    lens_draws = [_draws(LENS, number, builds, 6) for number in range(len(path.lenses))]
    mirror_draws = [_draws(MIRROR, number, builds, 2) for number in range(len(path.mirrors))]
    path.share(path._few)  # worked out once, before the threads need it

    def one(build: int) -> tuple[float, float, float, float]:
        off = {
            place: _lens_errors(errors, draws[build])
            for place, draws in zip(path.lenses, lens_draws, strict=True)
        }
        for place, draws in zip(path.mirrors, mirror_draws, strict=True):
            off[place] = _tilted(errors, *draws[build])
        x, y = objective[build]
        traced = path.traced(off, (float(x), float(y)))
        x, y, z = (float(each) for each in detector[build])
        placed = path.share(traced, (x, y), z)
        # No one leaves the detector at a place that gives less
        start = x, y, max(z, path.nearest_mm)
        along, across, both = (
            max(placed, path.set_for_most(traced, start, way)) for way in (ALONG, ACROSS, ALL_WAYS)
        )
        return placed, max(both, along, across), along, across

    with ThreadPoolExecutor(threads) as pool:
        as_placed, adjusted, along, across = zip(*pool.map(one, range(builds)), strict=True)
    return Builds(errors, path.designed, as_placed, adjusted, along, across, moves)


def _draws(kind: str, number: int, builds: int, count: int) -> np.ndarray:
    """Even draws from -1 to 1 for the ``number``-th part of a kind, (builds, count): the same for
    every design."""
    generator = np.random.default_rng([SEED, _STREAMS[kind], number])
    return generator.uniform(-1.0, 1.0, (builds, count))


def _tilted(errors: BuildErrors, x: float, y: float) -> ElementErrors:
    return ElementErrors(
        tilt_x_deg=x * errors.tilt_arcmin / 60.0, tilt_y_deg=y * errors.tilt_arcmin / 60.0
    )


def _lens_errors(errors: BuildErrors, draws: np.ndarray) -> ElementErrors:
    x, y, tilt_x, tilt_y, along, focal = (float(each) for each in draws)
    return ElementErrors(
        decentre_x_mm=x * errors.lens_mm,
        decentre_y_mm=y * errors.lens_mm,
        decentre_z_mm=along * errors.lens_along_mm,
        focal_length_percent=focal * errors.focal_percent,
    ).plus(_tilted(errors, tilt_x, tilt_y))


# ------------------------------------------------------------------ one error at a time


def _ways(kind: str, value: float) -> list[ElementErrors]:
    """A lens or mirror off by this much, in each direction there is."""
    names = {
        "lens_mm": ("decentre_x_mm", "decentre_y_mm"),
        "tilt_arcmin": ("tilt_x_deg", "tilt_y_deg"),
        "lens_along_mm": ("decentre_z_mm",),
        "focal_percent": ("focal_length_percent",),
    }[kind]
    size = value / 60.0 if kind == "tilt_arcmin" else value
    return [ElementErrors(**{name: way * size}) for name in names for way in (-1.0, 1.0)]


_ACROSS = ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0))


def one_at_a_time(path: BuildablePath, errors: BuildErrors) -> list[Loss]:
    """What each error costs alone, at the end of its limit, the most first."""
    losses = []

    def add(part: str, number: str, kind: str, shares: list[float]) -> None:
        losses.append(Loss(part, number, kind, path.designed - min(shares)))

    for kind, name in (
        ("objective_mm", path.source_name.capitalize()),
        ("detector_mm", "Detector"),
    ):
        limit = getattr(errors, kind)
        add(name, "", kind, [_moved(path, kind, limit * x, limit * y) for x, y in _ACROSS])
    along = errors.detector_along_mm
    add("Detector", "", "detector_along_mm", [_slid(path, way * along) for way in (-1.0, 1.0)])
    for place in [*path.lenses, *path.mirrors]:
        kinds = ("lens_mm", "tilt_arcmin", "lens_along_mm", "focal_percent")
        for kind in kinds if place in path.lenses else ("tilt_arcmin",):
            ways = _ways(kind, getattr(errors, kind))
            add(*path.part(place), kind, [path.share(path.traced({place: way})) for way in ways])
    return sorted(losses, key=lambda loss: -loss.lost)


def _moved(path: BuildablePath, kind: str, x: float, y: float) -> float:
    """The share with the objective or the detector off the axis."""
    if kind == "objective_mm":
        return path.share(path.traced({}, (x, y)))
    return path.share(path._few, (x, y))


def _slid(path: BuildablePath, along_mm: float) -> float:
    """The share with the detector off along the axis."""
    return path.share(path._few, along_mm=along_mm)


def curve(path: BuildablePath, kind: str, at: np.ndarray) -> np.ndarray:
    """The share with one part off by each of these: the objective or the detector across the axis (the
    mean of the four ways), the detector along it, or the last lens along it (``lens_along_mm``)."""
    if kind == "detector_along_mm":
        return np.array([_slid(path, float(each)) for each in at])
    if kind == "lens_along_mm":
        last = path.lenses[-1]
        return np.array(
            [path.share(path.traced({last: ElementErrors(decentre_z_mm=float(z))})) for z in at]
        )
    return np.array([np.mean([_moved(path, kind, v * x, v * y) for x, y in _ACROSS]) for v in at])


def room(at: np.ndarray, shares: np.ndarray, designed: float, lose: float = FEW_POINTS) -> float:
    """How far either way an error of ``curve`` may go before more than ``lose`` is lost: the smaller of
    the two ways. Infinite if it is not lost within the curve."""
    found = math.inf
    for way in (-1.0, 1.0):
        order = np.argsort(way * at)
        along, lost = (way * at)[order], designed - shares[order]
        keep = along >= 0.0
        along, lost = along[keep], lost[keep]
        over = np.flatnonzero(lost > lose)
        if not len(over):
            continue
        first = int(over[0])
        if first == 0:
            return 0.0
        share = (lose - lost[first - 1]) / (lost[first] - lost[first - 1])
        found = min(found, float(along[first - 1] + share * (along[first] - along[first - 1])))
    return found


# ------------------------------------------------------------------ where the light goes

LANDS, LOST_IN_GLASS, MISSES, CUT, BESIDE = "lands", "glass", "misses", "cut", "beside"


def where_light_goes(path: BuildablePath) -> list[Fate]:
    """All of the light that leaves the objective or the guide, by where it ends; the shares add up to 1. A
    photon that something stops counts there, whatever glass had taken of it by then."""
    whole, count = path.whole, len(path.whole.x)
    arrives = whole.stopped_at >= len(path.state.elements)
    lands = _lands(path)
    first = path.lenses[0]
    beside = whole.stopped_at <= first
    cut = ~arrives & ~beside
    kept = whole.score(path.detector)
    return [
        Fate(LANDS, "Lands on the detector", kept),
        Fate(LOST_IN_GLASS, "Lost in glass and coatings", float(lands.sum()) / count - kept),
        Fate(MISSES, "Misses the detector", float((arrives & ~lands).sum()) / count),
        Fate(CUT, "Cut off further on", float(cut.sum()) / count),
        Fate(BESIDE, "Does not get into the first lens", float(beside.sum()) / count),
    ]


def cut_most_by(path: BuildablePath) -> tuple[str, float]:
    """The part behind the first lens that stops the most light, and how much; ("", 0) if none does."""
    stopped = path.whole.stopped_at
    shares = {
        place: float(np.mean(stopped == place))
        for place in range(path.lenses[0] + 1, len(path.state.elements))
    }
    place = max(shares, key=lambda each: shares[each], default=None)
    if place is None or not shares[place]:
        return "", 0.0
    name, number = path.part(place)
    return f"{name} ({number})" if number else name, shares[place]


def _lands(path: BuildablePath) -> np.ndarray:
    """Which of all the photons land on the active area."""
    whole = path.whole
    there = whole.weight[ASSUMED] > 0.0
    lands = np.zeros(len(there), dtype=bool)
    for each in np.flatnonzero(there):
        lands[each] = (
            _on_detector(
                path.detector, -1, 0.0, whole.x[each], whole.y[each],
                whole.slope_x[each], whole.slope_y[each],
            )
            > 0.5
        )  # fmt: skip
    return lands
