"""What a light collection search is asked for (#593, recipe A): the *scene*.

A scene says where the light comes from, what stands on the way in which order, and what it is
to land on: a light guide, then lens slots and cubes, then a detector. The search
(``collection_search``) fills the slots with catalogue lenses. A scene is plain data, so a
window, a script and an agent can all write one, and ``scene_from_plain`` reads one from JSON.

**The ceiling comes first** (``ceiling``): size x NA is kept by any optics, so no lenses can put
more of the guide's light on the detector than the detector, seen through its housing, can
take. Nobody should hunt for a design that cannot exist.

**What cannot be served is refused** (``check_scene``, a ``ValueError`` with the reason), never
searched half-way.

It has no Qt code.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import MISSING, asdict, dataclass, fields, replace
from numbers import Real
from typing import Any

import numpy as np
from scipy.stats import qmc

from raycrafter.core import cage_cubes
from raycrafter.core.collection_build_errors import (
    FIXED,
    GUIDE_ERRORS,
    MOVES,
    BuildErrors,
    errors_problem,
)
from raycrafter.core.collection_phantom import PhantomSource, most_light_in, wavelength_nm
from raycrafter.core.collection_trace import PASSES_AT, RIMS_AT, WINDOW_AT
from raycrafter.core.detector_parts import (
    DetectorPart,
    check_housing,
    housing_from_plain,
    part_of,
)
from raycrafter.core.detector_window import window_data
from raycrafter.core.glass_path import AIR
from raycrafter.core.light_guide import check_settings
from raycrafter.core.state import Detector, DetectorShape
from raycrafter.lenscatalog.vendors import load_catalog
from raycrafter.optomech import load_part, part_numbers

ANY_CUBE = "any"  # in place of a cage cube's part number: whichever of them does best
REFLECTED = "reflected"  # the light is turned by 90 degrees in the cube
STRAIGHT = "straight"  # it goes straight through
WAYS = (REFLECTED, STRAIGHT)
ROUND, SQUARE = "round", "square"
GUIDE, PHANTOM = (
    "guide",
    "phantom",
)  # the ``kind`` of a source as plain data; a guide's may be left out

DEFAULT_CLEARANCE_MM = 2.0
DEFAULT_FOCAL_LENGTHS_MM = (8.0, 80.0)
# Between an objective and the first cube: the light there may be wide and nearly parallel
OPEN_FOCAL_LENGTHS_MM = (8.0, 200.0)
OPEN_LENS_MM = 50.9  # the widest lens tried there, where no cage has to take it
DEFAULT_MARGIN_POINTS = 5.0
MOST_LENS_SLOTS = 5
# Where a space can be kept free: next to the cubes, or in front of the detector's housing
BEFORE_CUBES, BEHIND_CUBES, BEFORE_DETECTOR = "before cubes", "behind cubes", "before detector"
FREE_PLACES = (BEFORE_CUBES, BEHIND_CUBES, BEFORE_DETECTOR)
CEILING_SAMPLES = 2**16
MOST_SINE_SQUARED = 0.9999
# The widest lens a cage takes, by the cage's name in ``optomech`` (a mounted lens of the cage's
# nominal size, with the makers' tolerance), and the narrowest worth trying in it
CAGE_LENS_MM = {"16 mm cage": 12.8, "30 mm cage": 25.6, "60 mm cage": 50.9}
NARROWEST_SHARE = 0.47  # of the widest: 12 mm in a 30 mm cage


@dataclass(frozen=True)
class GuideSource:
    """The end of a light guide: even over its core and, within its NA, in the sine of the
    angle to the axis (``light_guide`` with the uniform profile)."""

    diameter_mm: float
    numerical_aperture: float
    medium: str = AIR


@dataclass(frozen=True)
class LensSlot:
    """A place for one lens.

    Attributes
    ----------
    part_number : str or None
        A lens the user keeps here; the search then only places it.
    turned : bool or None
        For a kept lens: True if it is to stand turned round from how the catalogue has it,
        False if not, None to try both.
    focal_length_range_mm : (float, float) or None
        Of the lenses tried; None for what suits the place (``focal_length_range_mm``).
    diameter_range_mm : (float, float) or None
        Their outer diameter; None for what fits the place (``lens_diameter_range_mm``).
    """

    part_number: str | None = None
    turned: bool | None = None
    focal_length_range_mm: tuple[float, float] | None = None
    diameter_range_mm: tuple[float, float] | None = None


@dataclass(frozen=True)
class CageCube:
    """A cage cube (``cage_cubes``), and the way the light takes through it.

    Attributes
    ----------
    part : str
        Its part number, or ``ANY_CUBE``.
    way : str
        ``REFLECTED`` or ``STRAIGHT``.
    holds : str or None
        What is at its centre (``cage_cubes.INSERTS``). None for a dichroic that reflects
        (``REFLECTED``) or nothing (``STRAIGHT``).
    gap_after_mm : float
        The air to the next cube, where one follows at once.
    """

    part: str = ANY_CUBE
    way: str = REFLECTED
    holds: str | None = None
    gap_after_mm: float = 0.0

    @property
    def insert(self) -> str:
        """What it holds, as ``cage_cubes`` names it."""
        if self.holds is not None:
            return self.holds
        return cage_cubes.DICHROIC_REFLECTS if self.way == REFLECTED else cage_cubes.NOTHING


@dataclass(frozen=True)
class GlassCube:
    """A cube of glass (``beam_splitter_cube``) on the way. Not yet served by the search."""

    size_mm: float = 25.4
    way: str = STRAIGHT


@dataclass(frozen=True)
class DetectorChoice:
    """The detector: a named one with its housing (``detector_parts``), or a size.

    Attributes
    ----------
    part_number : str or None
    shape : str
        ``ROUND`` or ``SQUARE``, where no part is named.
    size_mm : float
        The diameter or the width, where no part is named.
    own : Detector or None
        The user's own detector with its housing, in place of all these.
    numerical_aperture : float or None
        For a round size alone: the end of a light guide, which takes light within this NA only.
    """

    part_number: str | None = None
    shape: str = ROUND
    size_mm: float = 5.0
    own: Detector | None = None
    numerical_aperture: float | None = None

    @property
    def part(self) -> DetectorPart | None:
        """What is known of the detector and its housing; None for a size alone."""
        return part_of(self.own or Detector(part_number=self.part_number))


@dataclass(frozen=True)
class CollectionScene:
    """A light collection task (see the module docstring).

    Attributes
    ----------
    source : GuideSource or PhantomSource
        A light guide's end, or the light of a tissue phantom behind an objective.
    parts : tuple of LensSlot, CageCube or GlassCube
        In the order the light meets them.
    detector : DetectorChoice
    clearance_mm : float
        The least air between glass and the source (the guide's end, the objective's back), a
        cube's face, the front of the detector's housing or another lens. It stands for the lens
        mounts, which are not known.
    wavelengths_nm : tuple of float
        The score is the mean over them. A phantom's light has one, its own.
    suppliers : tuple of str or None
        Whose lenses are taken, by their full names (``CatalogEntry.vendor``); None for all.
    preferred_supplier : str or None
        A supplier whose lenses are taken unless a design with another's is better by more than
        ``preference_margin_points``.
    preference_margin_points : float
        In points of the share of light (5 means 0.05), for each such lens.
    longest_mm : float or None
        The longest the design may be, from the source to the detector's active area.
    any_placing : bool
        True if the lens slots may also stand at other places among the cubes than ``parts``
        says (``placings``). Two slots have one placing only.
    images_back : bool
        Behind an objective, for two lenses with no cube and an exact distance to the first: the
        detector stands where they image the objective's back (a short 4f pair), so that the light
        stays in place while the laser scans.
    free_space_mm : float
        More air than the clearance at one place, for a filter or a mount; 0 for none.
    free_space_at : str
        Where: ``BEFORE_CUBES`` (between a lens and the first cube), ``BEHIND_CUBES`` (the last cube
        and a lens) or ``BEFORE_DETECTOR`` (the last lens and the detector's housing).
    build_errors : BuildErrors
        Behind an objective: how far the parts may be off their places in the simulated builds
        (``collection_builds``). They do not change what is searched.
    detector_moves : str
        How the detector can be moved once all is built, one of ``MOVES``: equally good designs are in
        the order of what their builds then reach.
    """

    source: GuideSource | PhantomSource
    parts: tuple[LensSlot | CageCube | GlassCube, ...]
    detector: DetectorChoice
    clearance_mm: float = DEFAULT_CLEARANCE_MM
    wavelengths_nm: tuple[float, ...] = (555.0,)
    suppliers: tuple[str, ...] | None = None
    preferred_supplier: str | None = None
    preference_margin_points: float = DEFAULT_MARGIN_POINTS
    longest_mm: float | None = None
    any_placing: bool = False
    images_back: bool = False
    free_space_mm: float = 0.0
    free_space_at: str = BEFORE_DETECTOR
    build_errors: BuildErrors = BuildErrors()
    detector_moves: str = FIXED

    def _air_mm(self, is_there: bool) -> float:
        return max(self.clearance_mm, self.free_space_mm) if is_there else self.clearance_mm

    def air_behind_mm(self, spacer: int) -> float:
        """The least air behind the lens in front of this spacer (``spacers``)."""
        first = next((number for number, cubes in enumerate(self.spacers) if cubes), None)
        return self._air_mm(self.free_space_at == BEFORE_CUBES and spacer == first)

    def air_in_front_mm(self, spacer: int) -> float:
        """The least air between this spacer's last cube and the lens behind it; 0 without cubes, as
        the air is then all behind the other lens."""
        with_cubes = [number for number, cubes in enumerate(self.spacers) if cubes]
        if spacer not in with_cubes:
            return 0.0
        return self._air_mm(self.free_space_at == BEHIND_CUBES and spacer == with_cubes[-1])

    @property
    def air_to_detector_mm(self) -> float:
        """The least air between the last lens and the detector's housing."""
        return self._air_mm(self.free_space_at == BEFORE_DETECTOR)

    @property
    def from_objective(self) -> bool:
        """True for the light of a phantom behind an objective, False for a light guide's."""
        return isinstance(self.source, PhantomSource)

    @property
    def source_name(self) -> str:
        """What the light comes from, in a word: "guide" or "objective"."""
        return "objective" if self.from_objective else "guide"

    @property
    def slots(self) -> tuple[LensSlot, ...]:
        """The lens slots, in order."""
        return tuple(part for part in self.parts if isinstance(part, LensSlot))

    @property
    def spacers(self) -> tuple[tuple[CageCube, ...], ...]:
        """The cubes between each two lens slots, in order; an empty tuple where two lenses
        follow each other."""
        groups: list[list[CageCube]] = []
        for part in self.parts:
            if isinstance(part, LensSlot):
                groups.append([])
            elif groups:
                groups[-1].append(part)  # type: ignore[arg-type]
        return tuple(tuple(group) for group in groups[:-1])


def check_scene(scene: CollectionScene) -> None:
    """Refuse a scene the search cannot serve.

    Raises
    ------
    ValueError
        With the reason, in words for the user.
    """
    if scene.detector_moves not in MOVES:
        raise ValueError(
            f"detector_moves is one of {', '.join(MOVES)}, not {scene.detector_moves!r}"
        )
    if problem := errors_problem(scene.build_errors):
        raise ValueError(problem)
    _check_numbers(scene)
    source = scene.source
    if isinstance(source, PhantomSource):
        if tuple(scene.wavelengths_nm) != (wavelength_nm(source),):
            raise ValueError(
                f"A phantom's light has one wavelength, its own: {wavelength_nm(source):g} nm"
            )
    else:
        check_settings(source.diameter_mm, source.numerical_aperture)
        if source.numerical_aperture >= 1.0:
            raise ValueError(f"In air a guide's NA is below 1, not {source.numerical_aperture:g}")
        if source.medium != AIR:
            raise ValueError(f"The search works in air only, not with the guide in {source.medium}")
    if not scene.wavelengths_nm:
        raise ValueError("A search needs at least one wavelength")
    if len(set(scene.wavelengths_nm)) < len(scene.wavelengths_nm):
        raise ValueError("Give each wavelength once")
    slots = scene.slots
    is_single = len(slots) == 1 and scene.from_objective and len(scene.parts) == 1
    if not is_single and not 2 <= len(slots) <= MOST_LENS_SLOTS:
        raise ValueError(
            f"A search needs two to five lens slots, not {len(slots)}: a single lens is only served "
            "behind an objective with no cube, and six are too many to search"
        )
    if scene.images_back:
        exact = isinstance(source, PhantomSource) and source.to_first_lens_mm is not None
        if not exact or len(scene.parts) != 2:
            raise ValueError(
                "Only two lenses with no cube, behind an objective and at an exact distance from it, "
                "can be asked to image its back (images_back)"
            )
    if not isinstance(scene.parts[0], LensSlot) or not isinstance(scene.parts[-1], LensSlot):
        raise ValueError(
            f"The first and the last part must be lens slots: a cube next to the {scene.source_name} or the "
            "detector, with no lens between, is not served yet"
        )
    for part in scene.parts:
        if isinstance(part, GlassCube):
            raise ValueError("A cube of glass on the way is not served yet: only cage cubes are")
        if isinstance(part, CageCube):
            _check_cube(part)
        if isinstance(part, LensSlot):
            _check_slot(part)
    if scene.free_space_at not in FREE_PLACES:
        raise ValueError(
            f"A space is kept free at one of {', '.join(FREE_PLACES)}, not {scene.free_space_at!r}"
        )
    if scene.free_space_mm and scene.free_space_at != BEFORE_DETECTOR and not any(scene.spacers):
        raise ValueError("A space next to the cubes cannot be kept free where there is no cube")
    detector = scene.detector
    if detector.own is not None or detector.part_number is not None:
        if detector.part is None:  # ValueError for a name that is not known
            raise ValueError("A detector of your own needs its housing")
        if detector.own is not None and detector.own.housing is not None:
            check_housing(detector.own.housing)
    elif detector.shape not in (ROUND, SQUARE) or not detector.size_mm > 0.0:
        raise ValueError("A detector needs a part number, or a shape (round, square) and a size")
    if detector.numerical_aperture is not None:
        if detector.part is not None or detector.shape != ROUND:
            raise ValueError(
                "Only a round detector given by its size can have an NA, as a guide's end"
            )
        if not 0.0 < detector.numerical_aperture < 1.0:
            raise ValueError(
                f"In air a guide's NA is between 0 and 1, not {detector.numerical_aperture:g}"
            )
    known = sorted({entry.vendor for entry in load_catalog().values()})
    preferred = scene.preferred_supplier
    named = [*(scene.suppliers or ()), *([preferred] if preferred else [])]
    unknown = [supplier for supplier in named if supplier not in known]
    if unknown:
        raise ValueError(
            f"There is no supplier {unknown[0]!r} in the catalogue: {', '.join(known)}"
        )
    if preferred and scene.suppliers and preferred not in scene.suppliers:
        raise ValueError(f"The preferred supplier {preferred} is not among the suppliers")
    if not cube_choices(scene):
        raise ValueError("None of the cage cubes can take the light the way that is asked for")


def _check_numbers(scene: CollectionScene) -> None:
    """Refuse a value that is no number, or one that makes no sense (some come from JSON)."""
    names = [("detector", scene.detector.part_number)]
    names += [("cage cube", each.part) for each in scene.parts if isinstance(each, CageCube)]
    names += [("lens", each.part_number) for each in scene.parts if isinstance(each, LensSlot)]
    for what, part_number in names:
        if not isinstance(part_number, str) and (part_number is not None or what == "cage cube"):
            raise ValueError(f"The {what}'s part number must be a text, not {part_number!r}")
    for name, several in (("wavelengths", scene.wavelengths_nm), ("suppliers", scene.suppliers)):
        if several is None and name == "suppliers":
            continue  # everyone's
        if not isinstance(several, (tuple, list)):
            raise ValueError(f"The {name} must be a list, not {several!r}")
    positive: list[tuple[str, Any]] = [
        ("detector's size", scene.detector.size_mm),
        *(
            [("guide's NA", scene.detector.numerical_aperture)]
            if scene.detector.numerical_aperture is not None
            else []
        ),
        *(("wavelength", each) for each in scene.wavelengths_nm),
    ]
    source = scene.source
    if isinstance(source, GuideSource):
        positive += [
            ("guide's diameter", source.diameter_mm),
            ("guide's NA", source.numerical_aperture),
        ]
    else:
        positive.append(("width of the scanned field", source.field_width_mm))
        if source.to_first_lens_mm is not None:
            positive.append(("distance to the first lens", source.to_first_lens_mm))
    zero_too: list[tuple[str, Any]] = [
        ("clearance", scene.clearance_mm),
        ("space to keep free", scene.free_space_mm),
        ("room behind the objective", getattr(source, "room_mm", 0.0)),
        ("margin for the preferred supplier", scene.preference_margin_points),
    ]
    if scene.longest_mm is not None:
        positive.append(("longest length", scene.longest_mm))
    for part in scene.parts:
        if isinstance(part, LensSlot):
            for name, limits in (
                ("focal length", part.focal_length_range_mm),
                ("lens diameter", part.diameter_range_mm),
            ):
                if limits is None:
                    continue
                if not isinstance(limits, tuple) or len(limits) != 2:
                    raise ValueError(f"The range of the {name} needs two values, not {limits!r}")
                positive += [(name, each) for each in limits]
        elif isinstance(part, CageCube):
            zero_too.append(("gap behind a cube", part.gap_after_mm))
    for name, value in positive + zero_too:
        is_number = isinstance(value, Real) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value) or value < 0.0:
            raise ValueError(f"The {name} must be a number and not negative, not {value!r}")
    for name, value in positive:
        if value == 0.0:
            raise ValueError(f"The {name} must be more than 0")


def _check_slot(slot: LensSlot) -> None:
    for name, limits in (
        ("focal length", slot.focal_length_range_mm),
        ("lens diameter", slot.diameter_range_mm),
    ):
        if limits is not None and limits[0] > limits[1]:
            raise ValueError(f"The range of the {name} runs from {limits[0]:g} to {limits[1]:g} mm")


def _check_cube(cube: CageCube) -> None:
    if cube.way not in WAYS:
        raise ValueError(f"A cube's way is {REFLECTED} or {STRAIGHT}, not {cube.way!r}")
    turns = cube.insert in (cage_cubes.MIRROR, cage_cubes.DICHROIC_REFLECTS)
    if cube.insert not in cage_cubes.INSERTS or turns != (cube.way == REFLECTED):
        raise ValueError(f"A cube that holds {cube.insert!r} does not take the light {cube.way}")
    if cube.insert == cage_cubes.DICHROIC_PASSES:
        raise ValueError(
            "A dichroic that the light passes (a tilted plate) is not served yet: the light may "
            "be reflected by the cube's optic, or go straight through an empty cube"
        )
    if cube.part != ANY_CUBE:
        if cube.part not in part_numbers():
            raise ValueError(f"There is no cage cube {cube.part!r}: {', '.join(part_numbers())}")
        if not cage_cubes.usable_entry_faces(cube.part, cube.insert):
            raise ValueError(f"The light cannot go {cube.way} through a {cube.part}")


def cube_choices(scene: CollectionScene) -> list[CollectionScene]:
    """The scene with every ``ANY_CUBE`` named, once for each choice of cubes that fits: the
    light can take the asked way through each, and all are of one cage size, so that one lens
    tube joins them. With no ``ANY_CUBE`` that is the scene itself."""
    options: list[list[LensSlot | CageCube | GlassCube]] = []
    for part in scene.parts:
        if isinstance(part, CageCube) and part.part == ANY_CUBE:
            fitting = [
                name for name in part_numbers() if cage_cubes.usable_entry_faces(name, part.insert)
            ]
            options.append([replace(part, part=name) for name in fitting])
        else:
            options.append([part])
    choices = []
    for parts in itertools.product(*options):
        cages = {load_part(part.part).cage for part in parts if isinstance(part, CageCube)}
        if len(cages) <= 1:
            choices.append(replace(scene, parts=tuple(parts)))
    return choices


def placings(scene: CollectionScene) -> list[CollectionScene]:
    """The scene in every placing of its lens slots among its cubes, itself first; only itself
    unless it has ``any_placing``. The slots keep their order and so do the cubes, and a lens
    stands first and last: with one cube three lenses are 2 + 1 or 1 + 2 (before + behind)."""
    if not scene.any_placing:
        return [scene]
    slots = scene.slots
    others = [part for part in scene.parts if not isinstance(part, LensSlot)]
    found = [scene]
    for places in itertools.combinations(range(1, len(scene.parts) - 1), len(others)):
        left_slots, left_others = iter(slots), iter(others)
        parts = tuple(
            next(left_others) if place in places else next(left_slots)
            for place in range(len(scene.parts))
        )
        if parts != scene.parts:
            found.append(replace(scene, parts=parts))
    return found


def with_one_less(scene: CollectionScene) -> list[tuple[CollectionScene, int]]:
    """The scenes that become this one by one lens slot more, and which slot of this one that is.
    A scene comes once for each place the new slot may take in it. None for two slots."""
    if len(scene.slots) <= 2:
        return []
    found: list[tuple[CollectionScene, int]] = []
    slot = -1
    for place, part in enumerate(scene.parts):
        if not isinstance(part, LensSlot):
            continue
        slot += 1
        parts = scene.parts[:place] + scene.parts[place + 1 :]
        if isinstance(parts[0], LensSlot) and isinstance(parts[-1], LensSlot):
            found.append((replace(scene, parts=parts), slot))
    return found


def placing_text(scene: CollectionScene) -> str:
    """In what order the lenses and cubes of a scene stand, such as "2 lenses, DFM1/M, 1 lens"."""
    words = []
    for is_lens, group in itertools.groupby(scene.parts, lambda part: isinstance(part, LensSlot)):
        parts = list(group)
        if is_lens:
            words.append("1 lens" if len(parts) == 1 else f"{len(parts)} lenses")
        else:
            words += [part.part if isinstance(part, CageCube) else "glass cube" for part in parts]
    return ", ".join(words)


def stands_in_the_open(scene: CollectionScene, number: int) -> bool:
    """True for a lens slot (counted from 0) between an objective and the first cube, or behind an
    objective with no cube at all: no cage has to take the lens there."""
    return scene.from_objective and not any(scene.spacers[:number])


def focal_length_range_mm(scene: CollectionScene, number: int) -> tuple[float, float]:
    """The focal lengths tried in a slot (counted from 0): its own range, else the usual one, which
    goes further where the slot ``stands_in_the_open``."""
    own = scene.slots[number].focal_length_range_mm
    if own is not None:
        return own
    return OPEN_FOCAL_LENGTHS_MM if stands_in_the_open(scene, number) else DEFAULT_FOCAL_LENGTHS_MM


def lens_diameter_range_mm(scene: CollectionScene, number: int) -> tuple[float, float]:
    """The outer diameters tried in a slot (counted from 0): its own range, else what fits the cage
    of the scene's cubes (every ``ANY_CUBE`` named), else that of a 30 mm cage. A slot that
    ``stands_in_the_open`` takes lenses up to ``OPEN_LENS_MM``."""
    own = scene.slots[number].diameter_range_mm
    if own is not None:
        return own
    cages = [load_part(part.part).cage for part in scene.parts if isinstance(part, CageCube)]
    widest_mm = min((CAGE_LENS_MM[cage] for cage in cages), default=CAGE_LENS_MM["30 mm cage"])
    narrowest_mm = round(NARROWEST_SHARE * widest_mm, 1)
    if stands_in_the_open(scene, number):
        widest_mm = max(widest_mm, OPEN_LENS_MM)
    return narrowest_mm, widest_mm


def _steepest_slope(own: Detector | None) -> float:
    """The steepest slope that the user's own detector takes light at (0: any), by its NA and its angle."""
    if own is None:
        return 0.0
    slopes = []
    if own.acceptance_na is not None and own.acceptance_na < 1.0:
        slopes.append(own.acceptance_na / math.sqrt(1.0 - own.acceptance_na**2))
    if own.acceptance_half_angle_deg is not None and own.acceptance_half_angle_deg < 90.0:
        slopes.append(math.tan(math.radians(own.acceptance_half_angle_deg)))
    return min(slopes, default=0.0)


def detector_array(
    detector: DetectorChoice, wavelengths_nm: Sequence[float]
) -> tuple[np.ndarray, float]:
    """The detector as ``collection_trace.PathData.detector`` has it, and how far its active
    area lies behind the front of its housing (0 for one with no housing)."""
    part = detector.part
    window = window_data(part, wavelengths_nm)
    if part is None:
        half_mm = 0.5 * detector.size_mm
        sine = detector.numerical_aperture
        steepest = 0.0 if sine is None else sine / math.sqrt(1.0 - sine**2)
        sizes = [half_mm, half_mm, float(detector.shape == SQUARE), steepest]
        return np.array(sizes + window), 0.0
    steepest = _steepest_slope(detector.own)
    if part.diameter_mm is not None:
        sizes = [0.5 * part.diameter_mm, 0.5 * part.diameter_mm, 0.0, steepest]
    else:
        assert part.width_mm is not None and part.height_mm is not None
        sizes = [0.5 * part.width_mm, 0.5 * part.height_mm, 1.0, steepest]
    rims = []
    for opening in part.openings:
        for depth_mm in (opening.from_mm, opening.to_mm):
            rims += [part.active_depth_mm - depth_mm, 0.5 * opening.diameter_mm]
    return np.array(sizes + window + rims), part.active_depth_mm


def detector_samples(
    detector: np.ndarray, count: int = CEILING_SAMPLES, seed: int = 593
) -> tuple[np.ndarray, float]:
    """Rays leaving the detector backwards, even over its active area and in the sine of the
    angle, that get out through its housing: what it can take, turned round.

    Parameters
    ----------
    detector : numpy.ndarray
        ``detector_array``'s.
    count : int
        A power of two; those that the housing stops are left out of the answer.

    Returns
    -------
    (start, etendue) : the rays as ``collection_trace.Rays.start`` on the active area's plane,
    travelling to +z (the housing mirrored), which all count alike, and the size x NA they stand
    for together, in mm^2 (an area times the square of the NA; pi is left out, as in
    ``source_etendue_mm2``).
    """
    numbers = qmc.Sobol(4, seed=seed).random(count)
    half_x, half_y, is_rectangle = detector[0], detector[1], detector[2] > 0
    if is_rectangle:
        x, y = (2.0 * numbers[:, 0] - 1.0) * half_x, (2.0 * numbers[:, 1] - 1.0) * half_y
        area = 4.0 * half_x * half_y / math.pi
    else:
        radius, around = half_x * np.sqrt(numbers[:, 0]), 2.0 * math.pi * numbers[:, 1]
        x, y = radius * np.cos(around), radius * np.sin(around)
        area = half_x * half_y
    # The largest sine sampled is just below 1, as a ray along the detector's plane meets nothing, or
    # that of a light guide's NA
    steepest = float(detector[3])
    most = MOST_SINE_SQUARED if steepest == 0.0 else steepest**2 / (1.0 + steepest**2)
    sine = np.sqrt(numbers[:, 2] * most)
    turn = 2.0 * math.pi * numbers[:, 3]
    L, M = sine * np.cos(turn), sine * np.sin(turn)  # noqa: N806
    N = np.sqrt(1.0 - sine**2)  # noqa: N806
    gets_out = np.ones(count, dtype=bool)
    # In front of the window the ray is as if it came straight from a place a little beside
    thickness_mm, behind_mm, index = detector[WINDOW_AT:PASSES_AT]
    shift = thickness_mm * (N / np.sqrt(index**2 - sine**2) - 1.0)
    from_x, from_y = x + L / N * shift, y + M / N * shift
    for rim in range(RIMS_AT, len(detector), 2):
        is_behind = detector[rim] <= behind_mm
        rim_x = (x if is_behind else from_x) + L / N * detector[rim]
        rim_y = (y if is_behind else from_y) + M / N * detector[rim]
        gets_out &= np.hypot(rim_x, rim_y) <= detector[rim + 1]
    start = np.array([from_x, from_y, L, M, N])[:, gets_out]
    return start, most * area * float(gets_out.mean())


def source_etendue_mm2(source: GuideSource) -> float:
    """The guide's size x NA: its radius squared times its NA squared (pi left out twice)."""
    return (0.5 * source.diameter_mm * source.numerical_aperture) ** 2


def ceiling(scene: CollectionScene) -> float:
    """The largest share of the source's light that any lenses could put on the detector: the
    size x NA the detector takes through its housing, at any angle, over the guide's; at most 1.
    Of a phantom's light it is the share in the fullest part of that size x NA, counted from
    photons (``collection_phantom.most_light_in``), and so an estimate. Glass, coatings and the
    cubes are left out, so real designs stay below it."""
    detector, _depth = detector_array(scene.detector, scene.wavelengths_nm)
    _start, etendue = detector_samples(detector)
    if isinstance(scene.source, PhantomSource):
        return min(1.0, float(most_light_in(scene.source, etendue)))
    return min(1.0, etendue / source_etendue_mm2(scene.source))


def scene_to_plain(scene: CollectionScene) -> dict:
    """A scene as plain data, for JSON; each part says what ``kind`` it is."""
    plain = asdict(scene)
    kinds = {LensSlot: "lens", CageCube: "cage_cube", GlassCube: "glass_cube"}
    for each, part in zip(plain["parts"], scene.parts):
        each["kind"] = kinds[type(part)]
    if scene.from_objective:
        plain["source"]["kind"] = PHANTOM
    return plain


def _own_from_plain(plain: Any) -> Detector:
    """The user's own detector from plain data (``detector_parts.own_plain``'s, or written by hand).

    Raises
    ------
    ValueError
        Saying what it needs, if something is missing or is not what it should be.
    """
    if not isinstance(plain, dict):
        raise ValueError(f"A detector of your own needs named values ({{...}}), not {plain!r}")
    known = [each.name for each in fields(Detector)]
    unknown = sorted(str(name) for name in set(plain) - set(known))
    if unknown:
        raise ValueError(
            f"A detector of your own has no {', '.join(unknown)}; it has {', '.join(known)}"
        )
    for name in ("part_number", "label"):
        if not isinstance(plain.get(name) or "", str):
            raise ValueError(f"The {name} of a detector of your own must be a text, or left out")
    shape = plain.get("shape", DetectorShape.ROUND)
    if shape not in list(DetectorShape):
        raise ValueError(
            f"The shape of a detector of your own is {' or '.join(DetectorShape)}, not {shape!r}"
        )
    sizes = ["diameter_mm"] if shape == DetectorShape.ROUND else ["width_mm", "height_mm"]
    for size in (plain.get(name) for name in sizes):
        is_number = isinstance(size, Real) and not isinstance(size, bool)
        if not is_number or not 0.0 < float(size) < math.inf:  # type: ignore[arg-type]
            raise ValueError(
                f"A {shape} detector of your own needs {' and '.join(sizes)} in mm, more than 0"
            )
    housing = plain.get("housing")
    housing = None if housing is None else housing_from_plain(housing)
    return Detector(**{**plain, "shape": DetectorShape(shape), "housing": housing})


def scene_from_plain(plain: dict[str, Any]) -> CollectionScene:
    """A scene from plain data (``scene_to_plain``'s, or written by hand); what is left out
    takes its default.

    Raises
    ------
    ValueError
        For a name that is not known, with the names that are.
    """
    kinds = {"lens": LensSlot, "cage_cube": CageCube, "glass_cube": GlassCube}

    def made(kind: type, values: dict, what: str) -> Any:
        if not isinstance(values, dict):
            raise ValueError(f"{what} needs named values ({{...}}), not {values!r}")
        known = [each.name for each in fields(kind)]
        needed = [each.name for each in fields(kind) if each.default is MISSING]
        missing = [name for name in needed if name not in values]
        if missing:
            raise ValueError(f"{what} needs {' and '.join(missing)}")
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"{what} has no {', '.join(unknown)}; it has {', '.join(known)}")
        values = {
            name: tuple(value) if isinstance(value, list) else value
            for name, value in values.items()
        }
        return kind(**values)

    if not isinstance(plain, dict):
        raise ValueError(f"A scene needs named values ({{...}}), not {plain!r}")
    listed = plain.get("parts", ())
    if not isinstance(listed, (list, tuple)):
        raise ValueError(f"The parts must be a list, not {listed!r}")
    parts = []
    for each in listed:
        if not isinstance(each, dict):
            raise ValueError(f"A part needs named values ({{...}}), not {each!r}")
        each = dict(each)
        kind = each.pop("kind", None)
        if kind not in kinds:
            raise ValueError(f"A part's kind is one of {', '.join(kinds)}, not {kind!r}")
        parts.append(made(kinds[kind], each, f"A {kind}"))
    if "source" not in plain or "detector" not in plain:
        raise ValueError("A scene needs a source and a detector")
    detector = plain["detector"]
    if isinstance(detector, dict) and detector.get("own") is not None:
        detector = {**detector, "own": _own_from_plain(detector["own"])}
    rest = {
        name: value for name, value in plain.items() if name not in ("source", "parts", "detector")
    }
    source = plain["source"]
    kind = source.get("kind", GUIDE) if isinstance(source, dict) else GUIDE
    start = GUIDE_ERRORS if kind == GUIDE else BuildErrors()
    if "build_errors" in rest:
        made(BuildErrors, rest["build_errors"], "The build errors")  # refuses what is wrong
        start = replace(start, **rest["build_errors"])
    rest["build_errors"] = start
    if kind not in (GUIDE, PHANTOM):
        raise ValueError(f"A source's kind is {GUIDE} or {PHANTOM}, not {kind!r}")
    if isinstance(source, dict):
        source = {name: value for name, value in source.items() if name != "kind"}
    light = made(PhantomSource if kind == PHANTOM else GuideSource, source, "The source")
    if kind == PHANTOM:
        rest.setdefault("wavelengths_nm", (wavelength_nm(light),))
    return made(
        CollectionScene,
        {
            "source": light,
            "parts": tuple(parts),
            "detector": made(DetectorChoice, detector, "The detector"),
            **rest,
        },
        "A scene",
    )


def recipe_a(
    guide_diameter_mm: float = 3.0,
    numerical_aperture: float = 0.59,
    detector: str = "PMT5101/M",
    cubes: int = 1,
    lenses: int = 2,
    cube: str = ANY_CUBE,
    source: PhantomSource | None = None,
    **settings: Any,
) -> CollectionScene:
    """Recipe A of #593: a light guide onto a small detector through one or two cage cubes; or,
    with a ``source`` (``collection_phantom.phantom_source``), recipe B: the light of a tissue
    phantom behind an objective, in place of the guide's.

    The first cube turns the light by 90 degrees (a dichroic), a second one is empty and passed
    straight. With two lenses they stand before and behind the cubes. Three or four are tried in
    every placing among the cubes (``any_placing``; False for one placing only: a third stands
    between two cubes, or behind the first lens where there is one cube, and of four two stand
    before the cubes and two behind). ``settings`` are ``CollectionScene``'s others
    (``clearance_mm``, ``wavelengths_nm``, ``suppliers``, ``longest_mm``, ``free_space_mm``).
    """
    settings = {"any_placing": lenses > 2, **settings}
    if source is None:
        settings.setdefault("build_errors", GUIDE_ERRORS)
    else:
        settings.setdefault("wavelengths_nm", (wavelength_nm(source),))
    cube_parts = [CageCube(cube, REFLECTED), CageCube(cube, STRAIGHT)][:cubes]
    parts: list = [LensSlot()]
    if lenses == 3 and cubes == 2:
        parts += [cube_parts[0], LensSlot(), cube_parts[1]]
    elif lenses == 3:
        parts += [LensSlot(), *cube_parts]
    elif lenses > 3:
        parts += [LensSlot(), *cube_parts, *[LensSlot()] * (lenses - 3)]
    else:
        parts += cube_parts
    parts.append(LensSlot())
    return CollectionScene(
        source or GuideSource(guide_diameter_mm, numerical_aperture),
        tuple(parts),
        DetectorChoice(part_number=detector),
        **settings,
    )


def into_guide(
    source: PhantomSource,
    diameter_mm: float,
    numerical_aperture: float,
    images_back: bool = False,
    **settings: Any,
) -> CollectionScene:
    """The light of a tissue phantom behind an objective, into a light guide with no cube on the way
    (#616): by one lens, so that the light scans over the guide's face, or with ``images_back`` by
    two that image the objective's back onto it. ``settings`` are ``CollectionScene``'s others."""
    settings.setdefault("wavelengths_nm", (wavelength_nm(source),))
    return CollectionScene(
        source,
        (LensSlot(),) * (2 if images_back else 1),
        DetectorChoice(size_mm=diameter_mm, numerical_aperture=numerical_aperture),
        images_back=images_back,
        **settings,
    )
