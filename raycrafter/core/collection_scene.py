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
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
from scipy.stats import qmc

from raycrafter.core import cage_cubes
from raycrafter.core.detector_parts import find_part
from raycrafter.core.glass_path import AIR
from raycrafter.core.light_guide import check_settings
from raycrafter.optomech import load_part, part_numbers

ANY_CUBE = "any"  # in place of a cage cube's part number: whichever of them does best
REFLECTED = "reflected"  # the light is turned by 90 degrees in the cube
STRAIGHT = "straight"  # it goes straight through
WAYS = (REFLECTED, STRAIGHT)
ROUND, SQUARE = "round", "square"

DEFAULT_CLEARANCE_MM = 2.0
DEFAULT_FOCAL_LENGTHS_MM = (8.0, 80.0)
DEFAULT_MARGIN_POINTS = 5.0
MOST_LENS_SLOTS = 3
CEILING_SAMPLES = 2**16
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
    focal_length_range_mm : (float, float)
        Of the lenses tried.
    diameter_range_mm : (float, float) or None
        Their outer diameter; None for what fits the cage of the cubes in the scene.
    """

    part_number: str | None = None
    turned: bool | None = None
    focal_length_range_mm: tuple[float, float] = DEFAULT_FOCAL_LENGTHS_MM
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
    """

    part_number: str | None = None
    shape: str = ROUND
    size_mm: float = 5.0


@dataclass(frozen=True)
class Makers:
    """Whose lenses may be used.

    Attributes
    ----------
    allowed : tuple of str or None
        The makers' full names (``CatalogEntry.vendor``); None for all.
    preferred : str or None
        A maker whose lenses are taken unless a design with another's is better by more than
        ``margin_points``.
    margin_points : float
        In points of the share of light (5 means 0.05).
    """

    allowed: tuple[str, ...] | None = None
    preferred: str | None = None
    margin_points: float = DEFAULT_MARGIN_POINTS


@dataclass(frozen=True)
class CollectionScene:
    """A light collection task (see the module docstring).

    Attributes
    ----------
    source : GuideSource
    parts : tuple of LensSlot, CageCube or GlassCube
        In the order the light meets them.
    detector : DetectorChoice
    clearance_mm : float
        The least air between glass and the guide's end, a cube's face, the front of the
        detector's housing or another lens. It stands for the lens mounts, which are not known.
    wavelengths_nm : tuple of float
        The score is the mean over them.
    makers : Makers
    longest_mm : float or None
        The longest the design may be, from the guide's end to the detector's active area.
    """

    source: GuideSource
    parts: tuple[LensSlot | CageCube | GlassCube, ...]
    detector: DetectorChoice
    clearance_mm: float = DEFAULT_CLEARANCE_MM
    wavelengths_nm: tuple[float, ...] = (555.0,)
    makers: Makers = field(default_factory=Makers)
    longest_mm: float | None = None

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
    source = scene.source
    check_settings(source.diameter_mm, source.numerical_aperture)
    if source.medium != AIR:
        raise ValueError(f"The search works in air only, not with the guide in {source.medium}")
    if not scene.wavelengths_nm:
        raise ValueError("A search needs at least one wavelength")
    if scene.clearance_mm < 0.0:
        raise ValueError("The clearance cannot be negative")
    slots = scene.slots
    if not 2 <= len(slots) <= MOST_LENS_SLOTS:
        raise ValueError(
            f"A search needs two or three lens slots, not {len(slots)}: one lens cannot bring a "
            "guide's light to a small detector, and four are too many to search"
        )
    if not isinstance(scene.parts[0], LensSlot) or not isinstance(scene.parts[-1], LensSlot):
        raise ValueError(
            "The first and the last part must be lens slots: a cube next to the guide or the "
            "detector, with no lens between, is not served yet"
        )
    for part in scene.parts:
        if isinstance(part, GlassCube):
            raise ValueError("A cube of glass on the way is not served yet: only cage cubes are")
        if isinstance(part, CageCube):
            _check_cube(part)
        if isinstance(part, LensSlot) and part.focal_length_range_mm[0] <= 0.0:
            raise ValueError("Only lenses with a positive focal length are searched")
    detector = scene.detector
    if detector.part_number is not None:
        find_part(detector.part_number)  # ValueError for a name that is not known
    elif detector.shape not in (ROUND, SQUARE) or not detector.size_mm > 0.0:
        raise ValueError("A detector needs a part number, or a shape (round, square) and a size")
    makers = scene.makers
    if makers.preferred and makers.allowed and makers.preferred not in makers.allowed:
        raise ValueError(f"The preferred maker {makers.preferred} is not among those allowed")
    if scene.longest_mm is not None and scene.longest_mm <= 0.0:
        raise ValueError("The longest length must be positive")
    if not cube_choices(scene):
        raise ValueError("None of the cage cubes can take the light the way that is asked for")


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
    if cube.gap_after_mm < 0.0:
        raise ValueError("The gap behind a cube cannot be negative")


def cube_choices(scene: CollectionScene) -> list[CollectionScene]:
    """The scene with every ``ANY_CUBE`` named, once for each choice of cubes that fits: the
    light can take the asked way through each, and all are of one cage size, so that one lens
    tube joins them. With no ``ANY_CUBE`` that is the scene itself."""
    options = []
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


def lens_diameter_range_mm(scene: CollectionScene, slot: LensSlot) -> tuple[float, float]:
    """The outer diameters tried in a slot: its own range, else what fits the cage of the
    scene's cubes (every ``ANY_CUBE`` named), else that of a 30 mm cage."""
    if slot.diameter_range_mm is not None:
        return slot.diameter_range_mm
    cages = [load_part(part.part).cage for part in scene.parts if isinstance(part, CageCube)]
    widest_mm = min((CAGE_LENS_MM[cage] for cage in cages), default=CAGE_LENS_MM["30 mm cage"])
    return round(NARROWEST_SHARE * widest_mm, 1), widest_mm


def detector_array(detector: DetectorChoice) -> tuple[np.ndarray, float]:
    """The detector as ``collection_trace.PathData.detector`` has it, and how far its active
    area lies behind the front of its housing (0 for one with no housing)."""
    if detector.part_number is None:
        half_mm = 0.5 * detector.size_mm
        return np.array([half_mm, half_mm, float(detector.shape == SQUARE), 0.0]), 0.0
    part = find_part(detector.part_number)
    if part.diameter_mm is not None:
        sizes = [0.5 * part.diameter_mm, 0.5 * part.diameter_mm, 0.0, 0.0]
    else:
        assert part.width_mm is not None and part.height_mm is not None
        sizes = [0.5 * part.width_mm, 0.5 * part.height_mm, 1.0, 0.0]
    rims = []
    for opening in part.openings:
        for depth_mm in (opening.from_mm, opening.to_mm):
            rims += [part.active_depth_mm - depth_mm, 0.5 * opening.diameter_mm]
    return np.array(sizes + rims), part.active_depth_mm


def detector_samples(
    detector: np.ndarray, soft_mm: float = 0.0, count: int = CEILING_SAMPLES
) -> tuple[np.ndarray, np.ndarray, float]:
    """Rays leaving the detector backwards, even over its active area and in the sine of the
    angle, that get out through its housing: what it can take, turned round.

    Parameters
    ----------
    detector : numpy.ndarray
        ``detector_array``'s.
    soft_mm : float
        Counts the area with the ramp ``collection_trace`` puts at its edge.

    Returns
    -------
    (start, weight, etendue) : the rays as ``collection_trace.Rays.start`` on the active area's
    plane, travelling to +z (the housing mirrored), their weights, which add up to 1, and the
    size x NA they stand for together, in mm^2 (an area times the square of the NA; pi is left
    out, as in ``source_etendue_mm2``).
    """
    numbers = qmc.Sobol(4, seed=593).random(count)
    half_x, half_y, is_rectangle = detector[0] + soft_mm, detector[1] + soft_mm, detector[2] > 0
    x, y = (2.0 * numbers[:, 0] - 1.0) * half_x, (2.0 * numbers[:, 1] - 1.0) * half_y
    if is_rectangle:
        outside = np.maximum(np.abs(x) - detector[0], np.abs(y) - detector[1])
    else:
        outside = np.hypot(x, y) - detector[0]
    counts = np.clip(0.5 - outside / (2.0 * soft_mm), 0.0, 1.0) if soft_mm else outside <= 0.0
    sine = np.sqrt(numbers[:, 2] * 0.9999)
    turn = 2.0 * np.pi * numbers[:, 3]
    L, M = sine * np.cos(turn), sine * np.sin(turn)  # noqa: N806
    N = np.sqrt(1.0 - sine**2)  # noqa: N806
    weight = np.asarray(counts, dtype=float)
    for rim in range(4, len(detector), 2):
        rim_x, rim_y = x + L / N * detector[rim], y + M / N * detector[rim]
        weight = weight * (np.hypot(rim_x, rim_y) <= detector[rim + 1])
    # 0.9999: the largest sine sampled, squared
    etendue = 0.9999 * 4.0 * half_x * half_y * weight.mean() / math.pi
    kept = weight > 0.0
    start = np.array([x[kept], y[kept], L[kept], M[kept], N[kept]])
    return start, weight[kept] / weight[kept].sum(), etendue


def source_etendue_mm2(source: GuideSource) -> float:
    """The guide's size x NA: its radius squared times its NA squared (pi left out twice)."""
    return (0.5 * source.diameter_mm * source.numerical_aperture) ** 2


def ceiling(scene: CollectionScene) -> float:
    """The largest share of the guide's light that any lenses could put on the detector: the
    size x NA the detector takes through its housing, at any angle, over the guide's; at most 1.
    Glass, coatings and the cubes are left out, so real designs stay below it."""
    detector, _depth = detector_array(scene.detector)
    etendue = detector_samples(detector)[2]
    return min(1.0, etendue / source_etendue_mm2(scene.source))


def scene_to_plain(scene: CollectionScene) -> dict:
    """A scene as plain data, for JSON; each part says what ``kind`` it is."""
    plain = asdict(scene)
    kinds = {LensSlot: "lens", CageCube: "cage_cube", GlassCube: "glass_cube"}
    for each, part in zip(plain["parts"], scene.parts):
        each["kind"] = kinds[type(part)]
    return plain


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
        known = kind.__dataclass_fields__
        unknown = sorted(set(values) - set(known))
        if unknown:
            raise ValueError(f"{what} has no {', '.join(unknown)}; it has {', '.join(known)}")
        values = {
            name: tuple(value) if isinstance(value, list) else value
            for name, value in values.items()
        }
        return kind(**values)

    parts = []
    for each in plain.get("parts", ()):
        each = dict(each)
        kind = each.pop("kind", None)
        if kind not in kinds:
            raise ValueError(f"A part's kind is one of {', '.join(kinds)}, not {kind!r}")
        parts.append(made(kinds[kind], each, f"A {kind}"))
    if "source" not in plain or "detector" not in plain:
        raise ValueError("A scene needs a source and a detector")
    rest = {
        name: value
        for name, value in plain.items()
        if name not in ("source", "parts", "detector", "makers")
    }
    return made(
        CollectionScene,
        {
            "source": made(GuideSource, dict(plain["source"]), "The source"),
            "parts": tuple(parts),
            "detector": made(DetectorChoice, dict(plain["detector"]), "The detector"),
            "makers": made(Makers, dict(plain.get("makers") or {}), "The makers"),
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
    **settings: Any,
) -> CollectionScene:
    """Recipe A of #593: a light guide onto a small detector through one or two cage cubes.

    The first cube turns the light by 90 degrees (a dichroic), a second one is empty and passed
    straight. With two lenses they stand before and behind the cubes; a third stands between
    two cubes, or behind the first lens where there is one cube. ``settings`` are
    ``CollectionScene``'s others (``clearance_mm``, ``wavelengths_nm``, ``makers``, ``longest_mm``).
    """
    cube_parts = [CageCube(cube, REFLECTED), CageCube(cube, STRAIGHT)][:cubes]
    parts: list = [LensSlot()]
    if lenses == 3 and cubes == 2:
        parts += [cube_parts[0], LensSlot(), cube_parts[1]]
    elif lenses == 3:
        parts += [LensSlot(), *cube_parts]
    else:
        parts += cube_parts
    parts.append(LensSlot())
    return CollectionScene(
        GuideSource(guide_diameter_mm, numerical_aperture),
        tuple(parts),
        DetectorChoice(part_number=detector),
        **settings,
    )
