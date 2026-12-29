"""A light collection scene made ready for the fast trace (#593): the lenses that may stand in
each slot, the cubes' openings, the detector and the guide's rays, all as arrays
(``prepare``), and the score of a batch of designs with their gaps found (``evaluate``).

``Prepared`` is plain arrays and small records, and is never changed: several threads share it.
Every lens comes once for each way round (a *row*), as the shape table has it
(``lens_shapes``): one row per optical shape, with the part to buy that passes most.

**In a mount.** ``Prepared.lenses`` pass light only inside the clear aperture stated for each lens
(``clear_aperture.clear_diameter_in_mount``), on every face: a mount may cover the glass outside
it, and its quality is not guaranteed there. Everything that searches, bounds or ranks uses these.
``Prepared.whole_glass`` are the same lenses with light passing out to the edge, as on the bench;
it only tells what an opened design will show.

**Gaps and clearance.** Gaps run between vertices and faces (``collection_trace``). The least
gap keeps the scene's clearance between the glass, which may stand out beyond a vertex, and
what is next to it (``least_gaps``). Lens mounts are not known: the clearance stands for them.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.stats import qmc

from raycrafter.core import cage_cubes
from raycrafter.core.clear_aperture import USUAL_CLEAR_SHARE, clear_diameter_in_mount
from raycrafter.core.collection_phantom import PhantomSource, figure_rays, phantom_rays, width_mm
from raycrafter.core.collection_scene import (
    CageCube,
    CollectionScene,
    GuideSource,
    LensSlot,
    detector_array,
    focal_length_range_mm,
    lens_diameter_range_mm,
    placings,
    stands_in_the_open,
)
from raycrafter.core.collection_trace import (
    COSINE_STEPS,
    NO_LOSSES,
    OUTLINE_ANGLES,
    LensData,
    PathData,
    Rays,
    colours_in_turn,
    gap_moves,
    light_past,
    refine,
    scores,
)
from raycrafter.core.face_reflection import ASSUMED, VARIANTS, face_reflectance
from raycrafter.core.glass_path import AIR, dispersion_range_nm
from raycrafter.core.lens_shape_arrays import lens_faces, surface_arrays
from raycrafter.core.lens_shapes import (
    LensChoice,
    LensShape,
    lens_shape_table,
)
from raycrafter.core.state import PlacedCubeSection
from raycrafter.lenscatalog.catalog import UNCOATED, CatalogEntry
from raycrafter.lenscatalog.vendors import load_catalog

SCORING_RAYS, SCORING_SEED = 16384, 51  # of the figure given for a design
SEARCH_RAYS = 256  # for each design tried; a power of two
SEARCH_SEED = 7
LOOK_RAYS = 64  # for ``first_look``
RANKING_RAYS, RANKING_SEED = 4096, 12
MORE_PHOTONS = 2
SOFT_EDGE_MM = 0.3  # the ramp at the detector's edge while gaps are searched
FURTHEST_MM = 60.0  # how far beyond its least a gap is searched
FURTHEST_TO_DETECTOR_MM = 120.0
SAG_SAMPLES = 60
SMALLEST_COSINE = 1.0e-6
# The image sizes over the guide's size at which a pair's gaps are first tried, with the two gaps
# at the cubes this far beyond their least (mm)
START_MAGNIFICATIONS = (
    (-0.8, 0.0), (-1.2, 0.0), (-1.6, 0.0), (0.8, 0.0), (1.6, 0.0), (-1.2, 6.0),
    (-1.6, 6.0), (1.2, 6.0), (-1.2, 15.0), (-1.6, 15.0), (1.2, 15.0),
)  # fmt: skip
# The same behind an objective, as shares of the magnification that makes the light as wide as the
# detector; 0 brings the light of each angle together there
PHANTOM_STARTS = (
    (0.0, 0.0), (0.0, 6.0), (0.0, 15.0), (-0.6, 0.0), (-1.0, 0.0), (-1.5, 0.0), (0.6, 0.0),
    (1.0, 0.0), (-1.0, 6.0), (-1.0, 15.0), (1.0, 6.0), (1.0, 15.0),
)  # fmt: skip
IMAGE_STARTS_MM = (0.0, 6.0, 15.0, 30.0)  # see ``_images_of_the_back``
RANDOM_ROWS = 997  # sets of random starts that the pairs choose from (``pair_starts``)
CUBE_ROLL = "90"


@dataclass(frozen=True)
class LensRow:
    """One lens, one way round.

    Attributes
    ----------
    shape_number : int
        In ``lens_shapes.lens_shape_table()``.
    part_number, vendor : str
        The part to buy.
    turned : bool
        True if it stands turned round from how the catalogue has it.
    focal_length_mm, diameter_mm : float
    coating_note : str
        Why the part is taken as uncoated though it is coated; empty if it is not.
    glasses_without_absorption : tuple of str
        Its glasses that are taken as clear because their absorption is not known.
    clear_aperture_note : str
        What its clear aperture is taken as, if none is stated; empty if one is.
    """

    shape_number: int
    part_number: str
    vendor: str
    turned: bool
    focal_length_mm: float
    diameter_mm: float
    coating_note: str
    glasses_without_absorption: tuple[str, ...]
    clear_aperture_note: str


@dataclass(frozen=True, eq=False)
class Prepared:
    """A scene ready to be searched (see the module docstring); R rows, S slots.

    Attributes
    ----------
    scene : CollectionScene
        With every cube named.
    rows : tuple of LensRow
    lenses, path, rays
        For ``collection_trace``; the lenses pass light inside their clear apertures only.
    glass_semi_diameter_mm : (R, surfaces)
        How far out each surface passes light on the bench (``whole_glass``).
    ranking_rays : Rays
        Many more than ``rays``, and others: designs are ranked by them (``true_scores``).
    back_path : PathData
        The last spacer turned round, as light going back from the detector meets it.
    slot_rows : tuple of numpy.ndarray
        The rows that may stand in each slot.
    opposite : (R,) int
        The row of the same lens the other way round (itself for a symmetric one).
    front_mm, back_mm : (R,)
        How far the glass stands out in front of the first vertex and behind the last.
    length_mm : (R,)
        From the first vertex to the last.
    matrix : (R, 2, 2)
        The lens's first-order ray matrix, from its first vertex to its last.
    penalty : (R,)
        What a design with this lens loses in the ranking: the margin of a supplier who is not
        the preferred one, as a share.
    head_on, most_passed : (R,)
        What the lens passes of a ray along its axis, and the most it can pass of any ray (each
        face at the angle where it reflects least, no absorption); the mean and the largest
        over the wavelengths.
    detector_depth_mm : float
    left_out : tuple of dict
        For each slot, how many shapes were not tried, by reason.
    by_place : dict
        For a slot, and whether it ``stands_in_the_open``: its rows and what was left out. It has
        every place that a slot takes in one of the scene's placings.
    """

    scene: CollectionScene
    rows: tuple[LensRow, ...]
    lenses: LensData
    glass_semi_diameter_mm: np.ndarray
    path: PathData
    back_path: PathData
    rays: Rays
    ranking_rays: Rays
    slot_rows: tuple[np.ndarray, ...]
    opposite: np.ndarray
    front_mm: np.ndarray
    back_mm: np.ndarray
    length_mm: np.ndarray
    matrix: np.ndarray
    penalty: np.ndarray
    head_on: np.ndarray
    most_passed: np.ndarray
    detector_depth_mm: float
    left_out: tuple[dict[str, int], ...]
    by_place: dict[tuple[LensSlot, bool], tuple[np.ndarray, dict[str, int]]]

    @property
    def slot_count(self) -> int:
        return len(self.slot_rows)

    @property
    def whole_glass(self) -> LensData:
        """The lenses with light passing out to the edge of the glass, as on the bench."""
        return self.lenses._replace(semi_diameter_mm=self.glass_semi_diameter_mm)

    def length_of(self, chosen: np.ndarray, gaps: np.ndarray) -> np.ndarray:
        """Each design's length, from the guide's end to the detector's active area (mm)."""
        fixed_mm = self.length_mm[chosen].sum(axis=1) + self.path.spacer_length_mm.sum()
        return fixed_mm + np.asarray(gaps).sum(axis=1)

    def longest_gap_sum_mm(self, chosen: np.ndarray) -> np.ndarray:
        """The most each design's gaps may add up to, by the scene's longest length."""
        if self.scene.longest_mm is None:
            return np.full(len(chosen), np.inf)
        fixed_mm = self.length_mm[chosen].sum(axis=1) + self.path.spacer_length_mm.sum()
        return self.scene.longest_mm - fixed_mm


def guide_rays(source: GuideSource, wavelength_count: int, count: int, seed: int) -> Rays:
    """Rays from a guide's end: even over its core and in the sine of the angle within its NA
    (a scrambled Sobol set; ``count`` a power of two), the same number at each wavelength."""
    numbers = qmc.Sobol(4, seed=seed).random(count)
    radius_mm = 0.5 * source.diameter_mm * np.sqrt(numbers[:, 0])
    around = 2.0 * np.pi * numbers[:, 1]
    sine = source.numerical_aperture * np.sqrt(numbers[:, 2])
    turn = 2.0 * np.pi * numbers[:, 3]
    L, M = sine * np.cos(turn), sine * np.sin(turn)  # noqa: N806
    start = np.array(
        [radius_mm * np.cos(around), radius_mm * np.sin(around), L, M, np.sqrt(1.0 - sine**2)]
    )
    return Rays(start, np.full(count, 1.0 / count), colours_in_turn(count, wavelength_count))


def source_rays(
    source: GuideSource | PhantomSource, wavelength_count: int, count: int, seed: int
) -> Rays:
    """``count`` rays of the source: a guide's (``guide_rays``), or photons of a phantom behind its
    objective, ``MORE_PHOTONS`` times as many, as they are less even than a guide's rays."""
    if isinstance(source, PhantomSource):
        return phantom_rays(source, MORE_PHOTONS * count, seed)
    return guide_rays(source, wavelength_count, count, seed)


def scoring_rays(scene: CollectionScene) -> Rays:
    """The rays of the figure that is given for a design, which the search did not use."""
    if isinstance(scene.source, PhantomSource):
        return figure_rays(scene.source)
    return source_rays(scene.source, len(scene.wavelengths_nm), SCORING_RAYS, SCORING_SEED)


def prepare(scene: CollectionScene, ray_count: int = SEARCH_RAYS) -> Prepared:
    """Make a scene ready (``collection_scene.check_scene`` has passed it, and every cube is
    named: ``collection_scene.cube_choices``).

    Raises
    ------
    ValueError
        If a slot has no lens to try, or a kept lens cannot be traced.
    """
    wavelengths = list(scene.wavelengths_nm)
    table = lens_shape_table()
    shapes: list[LensShape] = []
    parts: list[CatalogEntry] = []
    turned: list[bool] = []
    rows: list[LensRow] = []
    penalties: list[float] = []
    row_of: dict[tuple, int] = {}
    by_place: dict[tuple[LensSlot, bool], tuple[np.ndarray, dict[str, int]]] = {}

    def row_for(shape_number: int, part: CatalogEntry, is_turned: bool, slot: _SlotLenses) -> int:
        # A lens the user keeps costs no margin, the same lens tried in another slot may
        penalty = slot.penalty_of(part)
        key = (shape_number, part.part_number, is_turned, penalty)
        if key not in row_of:
            shape = table.shapes[shape_number]
            row_of[key] = len(rows)
            shapes.append(shape)
            parts.append(part)
            turned.append(is_turned)
            penalties.append(penalty)
            rows.append(
                LensRow(
                    shape_number,
                    part.part_number,
                    part.vendor,
                    is_turned,
                    part.focal_length,
                    part.outer_diameter_mm,
                    _coating_note(part, wavelengths),
                    shape.glasses_without_absorption(wavelengths),
                    _clear_aperture_note(part),
                )
            )
        return row_of[key]

    places = [
        (placing, number) for placing in placings(scene) for number in range(len(scene.slots))
    ]
    for placing, number in places:
        slot = placing.slots[number]
        place = slot, stands_in_the_open(placing, number)
        if place in by_place:
            continue
        chosen = _SlotLenses(placing, slot, number)
        mine = []
        for shape_number, part in chosen.lenses:
            symmetric = table.shapes[shape_number].is_symmetric
            both = [
                row_for(shape_number, part, way, chosen) for way in (False, True)[: 2 - symmetric]
            ]
            wanted = both if slot.turned is None or symmetric else [both[int(slot.turned)]]
            mine += wanted
        by_place[place] = np.array(mine, dtype=np.int64), chosen.left_out

    try:
        arrays = surface_arrays(shapes, wavelengths, turned)
    except ValueError as error:
        raise ValueError(f"A lens of the scene cannot be searched: {error}") from None
    opposite = np.array(
        [
            row_of.get((row.shape_number, row.part_number, not row.turned, penalty), number)
            for number, (row, penalty) in enumerate(zip(rows, penalties))
        ]
    )
    lenses, head_on, most_passed = _lens_data(arrays, shapes, parts, turned, wavelengths)
    glass_mm = lenses.semi_diameter_mm
    clear_mm = 0.5 * np.array([clear_diameter_in_mount(part)[0] for part in parts])
    lenses = lenses._replace(semi_diameter_mm=np.minimum(glass_mm, clear_mm[:, None]))
    count = arrays.surface_count
    every = np.arange(len(rows))
    outer_mm = np.array([0.5 * shape.outer_diameter_mm for shape in shapes])
    front_sag = _sag_range(arrays, every, np.zeros_like(count), outer_mm)
    back_sag = _sag_range(arrays, every, count - 1, outer_mm)
    detector, depth_mm = detector_array(scene.detector, scene.wavelengths_nm)
    # A single lens has nothing behind it, which the trace takes as a spacer with no opening
    spacers = [_spacer_planes(cubes) for cubes in scene.spacers or ((),)]
    front_mm = np.maximum(0.0, -front_sag[0])
    slot_rows, left_out = _lenses_of(scene, by_place, front_mm)
    return Prepared(
        scene=scene,
        rows=tuple(rows),
        lenses=lenses,
        glass_semi_diameter_mm=glass_mm,
        path=_path_data(spacers, detector),
        back_path=_path_data([_turned_round(spacers[-1])], detector),
        rays=source_rays(scene.source, len(wavelengths), ray_count, SEARCH_SEED),
        ranking_rays=source_rays(scene.source, len(wavelengths), RANKING_RAYS, RANKING_SEED),
        slot_rows=slot_rows,
        opposite=opposite,
        front_mm=front_mm,
        back_mm=np.maximum(0.0, back_sag[1]),
        length_mm=arrays.position_mm[:, -1].copy(),
        matrix=_ray_matrices(lenses),
        penalty=np.array(penalties),
        head_on=head_on,
        most_passed=most_passed,
        detector_depth_mm=depth_mm,
        left_out=left_out,
        by_place=by_place,
    )


def _lenses_of(
    scene: CollectionScene, by_place: dict, front_mm: np.ndarray
) -> tuple[tuple[np.ndarray, ...], tuple[dict[str, int], ...]]:
    """What ``Prepared.by_place`` has for each slot of a scene: (the rows, what was left out). The
    first slot, at an exact distance, takes no lens whose rim would come too near the objective."""
    found = [
        by_place[slot, stands_in_the_open(scene, number)] for number, slot in enumerate(scene.slots)
    ]
    slot_rows = [rows for rows, _left_out in found]
    exact_mm = first_distance_mm(scene)
    if exact_mm is not None:
        fits = front_mm[slot_rows[0]] + scene.clearance_mm <= exact_mm
        if not fits.any():
            raise ValueError(
                f"No lens can stand {exact_mm:g} mm behind the objective and keep "
                f"{scene.clearance_mm:g} mm clear of it"
            )
        slot_rows[0] = slot_rows[0][fits]
    return tuple(slot_rows), tuple(left_out for _rows, left_out in found)


def placed(prepared: Prepared, scene: CollectionScene) -> Prepared:
    """The same lenses made ready for a scene that has the slots of ``prepared``'s, or some of
    them, in another order among its cubes (``collection_scene.placings``, ``with_one_less``)."""
    slot_rows, left_out = _lenses_of(scene, prepared.by_place, prepared.front_mm)
    spacers = [_spacer_planes(cubes) for cubes in scene.spacers]
    detector = prepared.path.detector
    return replace(
        prepared,
        scene=scene,
        path=_path_data(spacers, detector),
        back_path=_path_data([_turned_round(spacers[-1])], detector),
        slot_rows=slot_rows,
        left_out=left_out,
    )


class _SlotLenses:
    """The lenses that may stand in one slot: (shape number, part) of each."""

    def __init__(self, scene: CollectionScene, slot: LensSlot, number: int) -> None:
        self._scene = scene
        self._is_kept = slot.part_number is not None
        table = lens_shape_table()
        wavelengths = list(scene.wavelengths_nm)
        self.left_out: dict[str, int] = {}
        if slot.part_number is not None:
            try:
                part = load_catalog()[slot.part_number]
                self.lenses = [(table.number_of(part), part)]
            except KeyError:
                raise ValueError(f"There is no catalogue lens {slot.part_number!r}") from None
            _check_glasses(part, table.shapes[self.lenses[0][0]], wavelengths)
            return
        focal_mm = focal_length_range_mm(scene, number)
        diameters_mm = lens_diameter_range_mm(scene, number)
        allowed, preferred = scene.suppliers, scene.preferred_supplier

        def choose(vendors: Collection[str] | None) -> LensChoice:
            return table.choose(
                wavelengths,
                vendors=vendors,
                focal_length_ranges_mm=[focal_mm],
                diameter_range_mm=diameters_mm,
            )

        choice = choose(allowed)
        part_of = dict(zip(choice.shapes.tolist(), choice.parts))
        if preferred:  # its part of a shape that others sell too
            theirs = choose([preferred])
            part_of.update(zip(theirs.shapes.tolist(), theirs.parts))
        self.lenses = list(part_of.items())
        self.left_out = {reason: len(each) for reason, each in choice.left_out.items()}
        if not self.lenses:
            raise ValueError(
                f"No catalogue lens suits lens slot {number + 1}: focal length "
                f"{focal_mm[0]:g} to {focal_mm[1]:g} mm, "
                f"diameter {diameters_mm[0]:g} to {diameters_mm[1]:g} mm, made for "
                f"{' and '.join(f'{each:g}' for each in scene.wavelengths_nm)} nm"
                + (f", from {', '.join(allowed)}" if allowed else "")
            )

    def penalty_of(self, part: CatalogEntry) -> float:
        """The margin a design loses in the ranking for this part, as a share."""
        preferred = self._scene.preferred_supplier
        if self._is_kept or not preferred or part.vendor == preferred:
            return 0.0
        return self._scene.preference_margin_points / 100.0


def _coating_note(part: CatalogEntry, wavelengths_nm: list[float]) -> str:
    """Why a coated part is taken as uncoated at some of the wavelengths; empty if it is not."""
    without = [each for each in wavelengths_nm if part.coating_reflectance(each) is None]
    if part.coating == UNCOATED or not without:
        return ""
    if part.coating_range_nm is None:
        return "the coating's range is not known; taken as uncoated"
    where = ", ".join(f"{each:g}" for each in without)
    if part.suits_wavelengths(without):
        return f"what the coating reflects at {where} nm is not known; taken as uncoated there"
    return f"the coating is not made for {where} nm; taken as uncoated there"


def _clear_aperture_note(part: CatalogEntry) -> str:
    """What a lens's clear aperture is taken as, if none is stated; empty if one is."""
    clear_mm, is_stated = clear_diameter_in_mount(part)
    if is_stated:
        return ""
    share = f"{100 * USUAL_CLEAR_SHARE:.0f} %"
    return f"no clear aperture is stated; taken as {share} of its diameter ({clear_mm:.1f} mm)"


def _check_glasses(part: CatalogEntry, shape: LensShape, wavelengths_nm: list[float]) -> None:
    """ValueError if a kept lens has a glass with no refractive index at a wavelength."""
    for glass in shape.glasses:
        limits = None if glass == AIR else dispersion_range_nm(glass)
        for wavelength_nm in wavelengths_nm:
            if limits is not None and not limits[0] <= wavelength_nm <= limits[1]:
                raise ValueError(
                    f"{part.part_number} cannot be used at {wavelength_nm:g} nm: the refractive "
                    f"index of its glass ({glass}) is known from {limits[0]:g} to {limits[1]:g} nm"
                )


def _lens_data(
    arrays, shapes, parts, turned, wavelengths
) -> tuple[LensData, np.ndarray, np.ndarray]:
    """The lenses for the trace, with what each passes head-on and at most."""
    lens_count, surfaces = arrays.curvature_per_mm.shape
    colours = len(wavelengths)
    cosine = np.maximum(np.linspace(0.0, 1.0, COSINE_STEPS + 1), SMALLEST_COSINE)
    reflectance = np.zeros((lens_count, surfaces, colours, VARIANTS, COSINE_STEPS + 1))
    kept: dict[tuple, np.ndarray] = {}
    for lens, (shape, part, is_turned) in enumerate(zip(shapes, parts, turned)):
        for colour, wavelength_nm in enumerate(wavelengths):
            for number, face in enumerate(lens_faces(shape, part, wavelength_nm, is_turned)):
                key = (face.index_before, face.index_after, face.normal_reflectance, face.model,
                       face.film_index, face.film_thickness_nm, face.band_nm, wavelength_nm)  # fmt: skip
                if key not in kept:
                    sine_after = face.index_before / face.index_after * np.sqrt(1.0 - cosine**2)
                    with np.errstate(invalid="ignore"):
                        cosine_after = np.sqrt(1.0 - sine_after**2)
                        reflected = face_reflectance(face, cosine, cosine_after)
                    kept[key] = np.where(np.isfinite(reflected), reflected, 1.0)
                reflectance[lens, number, colour] = kept[key]

    index = np.ones((lens_count, surfaces + 1, colours))
    index[:, 1:] = arrays.index_after
    absorption = np.zeros((lens_count, surfaces + 1, colours))
    absorption[:, 1:] = arrays.absorption_per_mm
    thickness = np.zeros((lens_count, surfaces))
    thickness[:, :-1] = np.diff(arrays.position_mm, axis=1)
    terms = arrays.aspheric_terms
    used = np.where(terms != 0.0, np.arange(1, terms.shape[2] + 1), 0).max(axis=2)
    lenses = LensData(
        surface_count=arrays.surface_count.astype(np.int64),
        curvature_per_mm=arrays.curvature_per_mm,
        conic=arrays.conic,
        semi_diameter_mm=np.where(
            np.isfinite(arrays.semi_diameter_mm), arrays.semi_diameter_mm, 1e9
        ),
        aspheric_terms=np.ascontiguousarray(terms),
        term_count=used.astype(np.int64),
        thickness_mm=thickness,
        index=index,
        absorption_per_mm=absorption,
        reflectance=reflectance,
    )
    assumed = reflectance[:, :, :, ASSUMED]  # a padded surface reflects nothing
    in_glass = np.exp(-(absorption[:, 1:] * thickness[:, :, None]).sum(axis=1))
    head_on = (np.prod(1.0 - assumed[..., -1], axis=1) * in_glass).mean(axis=1)
    most_passed = np.prod(1.0 - assumed.min(axis=-1), axis=1).max(axis=1)
    return lenses, head_on, most_passed


def _sag_range(arrays, lens: np.ndarray, surface: np.ndarray, outer_mm: np.ndarray) -> np.ndarray:
    """The least and the greatest sag of one surface of each lens, out to the glass's edge."""
    height = np.linspace(0.0, 1.0, SAG_SAMPLES)[None, :] * outer_mm[:, None]
    c = arrays.curvature_per_mm[lens, surface][:, None]
    k = arrays.conic[lens, surface][:, None]
    h2 = height**2
    with np.errstate(invalid="ignore"):
        sag = c * h2 / (1.0 + np.sqrt(1.0 - (1.0 + k) * c * c * h2))
    power = h2.copy()
    for term in range(arrays.aspheric_terms.shape[2]):
        sag = sag + arrays.aspheric_terms[lens, surface, term][:, None] * power
        power = power * h2
    return np.array([np.nanmin(sag, axis=1), np.nanmax(sag, axis=1)])


def _ray_matrices(lenses: LensData) -> np.ndarray:
    """Each lens's first-order matrix for (height, angle), at the first wavelength."""
    matrices = np.zeros((len(lenses.surface_count), 2, 2))
    for lens, count in enumerate(lenses.surface_count):
        matrix = np.eye(2)
        for j in range(count):
            before, after = lenses.index[lens, j, 0], lenses.index[lens, j + 1, 0]
            power = (after - before) * lenses.curvature_per_mm[lens, j]
            matrix = np.array([[1.0, 0.0], [-power / after, before / after]]) @ matrix
            if j < count - 1:
                matrix = np.array([[1.0, lenses.thickness_mm[lens, j]], [0.0, 1.0]]) @ matrix
        matrices[lens] = matrix
    return matrices


def cube_inputs(cube: CageCube) -> dict:
    """The inputs of the cage cube instrument (``cage_cubes``) for a scene's cube."""
    return {
        "part": cube.part,
        "insert": cube.insert,
        "entry_face": cage_cubes.usable_entry_faces(cube.part, cube.insert)[0],
        "roll": CUBE_ROLL,
        "dichroic_thickness_mm": cage_cubes.DEFAULT_DICHROIC_THICKNESS_MM,
    }


def _spacer_planes(cubes: tuple[CageCube, ...]) -> tuple[np.ndarray, np.ndarray, float]:
    """The openings of the cubes between two lenses: (depths, outlines, length), the depths
    from the first cube's entry face. No cubes: no openings and no length."""
    angles = np.arange(OUTLINE_ANGLES) * 2.0 * np.pi / OUTLINE_ANGLES
    depths, outlines, front_mm, length_mm = [], [], 0.0, 0.0
    for cube in cubes:
        elements = cage_cubes.build(cube_inputs(cube))
        for element in elements:
            if not isinstance(element, PlacedCubeSection):
                continue
            for depth_mm, opening in cage_cubes.section_apertures(element):
                # The outline is given about the opening's own axes, which the cube's roll turns
                own = np.arctan2(
                    np.sin(angles) * opening.second[1] + np.cos(angles) * opening.second[0],
                    np.cos(angles) * opening.first[0] + np.sin(angles) * opening.first[1],
                )
                depths.append(front_mm + element.z + depth_mm)
                outlines.append(opening.radius_at(own))
        length_mm = front_mm + elements[-1].z + elements[-1].thickness
        front_mm = length_mm + cube.gap_after_mm
    return np.array(depths), np.array(outlines).reshape(len(depths), OUTLINE_ANGLES), length_mm


def _turned_round(
    spacer: tuple[np.ndarray, np.ndarray, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    depths, outlines, length_mm = spacer
    return (length_mm - depths)[::-1], outlines[::-1], length_mm


def _path_data(
    spacers: list[tuple[np.ndarray, np.ndarray, float]], detector: np.ndarray
) -> PathData:
    counts = [len(depths) for depths, _outlines, _length in spacers]
    return PathData(
        plane_depth_mm=np.concatenate([depths for depths, _outlines, _length in spacers]),
        plane_radius_mm=np.concatenate([outlines for _depths, outlines, _length in spacers]),
        first_plane=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        spacer_length_mm=np.array([length for _depths, _outlines, length in spacers]),
        detector=detector,
    )


def first_distance_mm(scene: CollectionScene) -> float | None:
    """The exact distance from the source to the first lens, if the scene sets one."""
    return scene.source.to_first_lens_mm if isinstance(scene.source, PhantomSource) else None


def first_reach_mm(scene: CollectionScene) -> float:
    """How far beyond its least the distance to the first lens is searched: 0 for an exact one."""
    return FURTHEST_MM if first_distance_mm(scene) is None else 0.0


def least_from_source_mm(prepared: Prepared, rows: np.ndarray) -> np.ndarray:
    """The least distance of each of these lenses from the source: the clearance, or the room that
    is kept free behind an objective; an exact distance, if the scene sets one."""
    exact_mm = first_distance_mm(prepared.scene)
    if exact_mm is not None:
        return np.full(len(rows), exact_mm)
    source, clear_mm = prepared.scene.source, prepared.scene.clearance_mm
    if isinstance(source, PhantomSource):
        clear_mm = max(clear_mm, source.room_mm)
    return prepared.front_mm[rows] + clear_mm


def least_gaps(prepared: Prepared, chosen: np.ndarray) -> np.ndarray:
    """The least gaps of each design (designs, 2 x slots) that keep the clearance everywhere, and
    the space that is to stay free.

    Two lenses with no cube between them have one gap, the first of their two; the second is 0.
    """
    scene = prepared.scene
    slots = prepared.slot_count
    least = np.zeros((len(chosen), 2 * slots))
    least[:, 0] = least_from_source_mm(prepared, chosen[:, 0])
    for spacer, cubes in enumerate(prepared.scene.spacers):
        behind = prepared.back_mm[chosen[:, spacer]] + scene.air_behind_mm(spacer)
        in_front = prepared.front_mm[chosen[:, spacer + 1]]
        if cubes:
            least[:, 2 * spacer + 1] = behind
            least[:, 2 * spacer + 2] = in_front + scene.air_in_front_mm(spacer)
        else:
            least[:, 2 * spacer + 1] = behind + in_front
    least[:, -1] = prepared.back_mm[chosen[:, -1]] + prepared.detector_depth_mm
    least[:, -1] += scene.air_to_detector_mm
    return least


def most_gaps(prepared: Prepared, least: np.ndarray) -> np.ndarray:
    """How far each gap is searched: ``FURTHEST_MM`` beyond its least, the source's
    ``first_reach_mm`` and the detector's ``FURTHEST_TO_DETECTOR_MM``; the unused second gap between
    two lenses with no cube stays 0."""
    most = least + FURTHEST_MM
    most[:, 0] = least[:, 0] + first_reach_mm(prepared.scene)
    most[:, -1] = least[:, -1] + FURTHEST_TO_DETECTOR_MM
    for spacer, cubes in enumerate(prepared.scene.spacers):
        if not cubes:
            most[:, 2 * spacer + 2] = 0.0
    return most


def within_length(gaps: np.ndarray, least: np.ndarray, longest_sum_mm: np.ndarray) -> np.ndarray:
    """Gaps (designs, starts, gaps) drawn in towards their least so far that they add up to no
    more than each design's longest sum; where even the least are too long, the least."""
    extra = np.maximum(gaps - least[:, None, :], 0.0)
    room = (longest_sum_mm - least.sum(axis=1))[:, None]
    wanted = extra.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(wanted > room, np.maximum(room, 0.0) / wanted, 1.0)
    return least[:, None, :] + extra * share[:, :, None]


def _magnifications(prepared: Prepared) -> tuple[tuple[float, float], ...]:
    """``START_MAGNIFICATIONS`` for a guide; for the wide light behind an objective those that bring
    it to about the detector's size, and 0."""
    source = prepared.scene.source
    if not isinstance(source, PhantomSource):
        return START_MAGNIFICATIONS
    fits = 2.0 * float(prepared.path.detector[:2].min()) / width_mm(source)
    return tuple((share * fits, apart_mm) for share, apart_mm in PHANTOM_STARTS)


def _images_of_the_back(
    prepared: Prepared, first: np.ndarray, second: np.ndarray, least: np.ndarray, most: np.ndarray
) -> list[np.ndarray]:
    """Starts for pairs whose first lens stands at an exact distance: the detector where the pair
    images the objective's back, with the lenses at each of ``IMAGE_STARTS_MM`` apart. The light of
    every angle meets there."""
    starts = []
    for apart_mm in IMAGE_STARTS_MM:
        start = least + 0.0
        start[:, 1] += apart_mm
        start[:, 2] += apart_mm if most[0, 2] > 0.0 else 0.0
        between = np.zeros((len(least), 2, 2))
        between[:, 0, 0] = between[:, 1, 1] = 1.0
        between[:, 0, 1] = start[:, 1] + prepared.path.spacer_length_mm[0] + start[:, 2]
        whole = second @ between @ first
        with np.errstate(all="ignore"):
            start[:, 3] = -(whole[:, 0, 0] * start[:, 0] + whole[:, 0, 1]) / (
                whole[:, 1, 0] * start[:, 0] + whole[:, 1, 1]
            )
        starts.append(start)
    return starts


def pair_starts(
    prepared: Prepared,
    chosen: np.ndarray,
    random_starts: int,
    seed: int,
    reach_mm: tuple[float, float, float, float] = (25.0, 25.0, 25.0, 40.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaps to start from for designs of two lenses: (starts (designs, starts, 4), least, most).

    To first order: the guide imaged on the detector at each of ``START_MAGNIFICATIONS`` (an
    objective's back at each of ``PHANTOM_STARTS``, and with the first lens at an exact distance the
    image of that back, wherever it forms), and the guide in the first lens's focus with
    the detector in the second's. Then random ones,
    each gap up to ``reach_mm`` above its least, more of them near the least.
    """
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    first, second = prepared.matrix[chosen[:, 0]], prepared.matrix[chosen[:, 1]]
    spacer_mm = prepared.path.spacer_length_mm[0]
    starts = []
    with np.errstate(all="ignore"):
        for magnification, apart_mm in _magnifications(prepared):
            both = 2.0 * apart_mm if most[0, 2] > 0.0 else apart_mm
            between = np.zeros((len(chosen), 2, 2))
            between[:, 0, 0] = between[:, 1, 1] = 1.0
            between[:, 0, 1] = least[:, 1] + spacer_mm + least[:, 2] + both
            whole = second @ between @ first
            power = whole[:, 1, 0]
            start = least + 0.0
            start[:, 1] += apart_mm
            start[:, 2] += apart_mm if most[0, 2] > 0.0 else 0.0
            # At 0 the light of each angle meets at the detector, wherever the first lens stands
            if magnification:
                start[:, 0] = (1.0 / magnification - whole[:, 1, 1]) / power
            start[:, 3] = (magnification - whole[:, 0, 0]) / power
            starts.append(start)
        apart = least[:, 1] + spacer_mm + least[:, 2]
        start = least + 0.0
        start[:, 0] = -(first[:, 0, 1] + apart * first[:, 1, 1]) / (
            first[:, 0, 0] + apart * first[:, 1, 0]
        )
        start[:, 3] = -(second[:, 0, 1] + apart * second[:, 0, 0]) / (
            second[:, 1, 1] + apart * second[:, 1, 0]
        )
        starts.append(start)
    if first_distance_mm(prepared.scene) is not None:
        starts += _images_of_the_back(prepared, first, second, least, most)
    random = np.random.default_rng(seed)
    # Each pair has random numbers of its own, which do not depend on the pairs that are with it: the
    # result may not depend on how many threads share the work
    own_row = (31 * chosen[:, 0] + chosen[:, 1]) % RANDOM_ROWS
    for _ in range(random_starts):
        share = random.random((RANDOM_ROWS, least.shape[1]))[own_row]
        reach = share ** np.array([1.5, 2.0, 2.0, 1.5]) * np.array(reach_mm)
        starts.append(least + reach)
    gaps = np.stack(starts, axis=1)
    gaps = np.where(np.isfinite(gaps), gaps, least[:, None, :])
    gaps = np.clip(gaps, least[:, None, :], most[:, None, :])
    return within_length(gaps, least, prepared.longest_gap_sum_mm(chosen)), least, most


def random_starts(
    prepared: Prepared, chosen: np.ndarray, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random gaps to start from, for any number of lenses: (starts, least, most)."""
    least = least_gaps(prepared, chosen)
    most = most_gaps(prepared, least)
    reach = np.full(least.shape[1], 15.0)
    reach[[0, -1]] = 12.0
    random = np.random.default_rng(seed)
    gaps = least[:, None, :] + random.random((len(chosen), count, least.shape[1])) ** 1.5 * reach
    gaps = np.clip(gaps, least[:, None, :], most[:, None, :])
    return within_length(gaps, least, prepared.longest_gap_sum_mm(chosen)), least, most


def _start_scores(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray, rays: Rays
) -> np.ndarray:
    """The score of each design at each of its starts: (designs, starts)."""
    designs, start_count, gap_count = gaps.shape
    everyone = np.repeat(chosen, start_count, axis=0)
    flat = gaps.reshape(-1, gap_count)
    light = scores(
        prepared.lenses, prepared.path, rays, everyone, flat, ASSUMED, SOFT_EDGE_MM
    )  # fmt: skip
    return light.reshape(designs, start_count)


def first_look(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """About the best score of each design at its starts (``pair_starts``), with nothing refined."""
    scene = prepared.scene
    rays = source_rays(scene.source, len(scene.wavelengths_nm), LOOK_RAYS, SEARCH_SEED)
    return _start_scores(prepared, chosen, gaps, rays).max(axis=1)


def evaluate(
    prepared: Prepared,
    chosen: np.ndarray,
    starts: tuple[np.ndarray, np.ndarray, np.ndarray],
    refined: int = 1,
    rays: Rays | None = None,
    **refining: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The score of each design with its gaps found: every start is scored, and the best
    ``refined`` of them are refined (``collection_trace.refine``, whose settings ``refining``
    are). Losses are taken at each ray's own angle, coatings as assumed.

    Returns
    -------
    (scores, gaps, trials) : for each design the best score found, its gaps, and how many
    designs were traced for it.
    """
    rays = prepared.rays if rays is None else rays
    gaps, least, most = starts
    designs, start_count, gap_count = gaps.shape
    slots = chosen.shape[1]
    first = _start_scores(prepared, chosen, gaps, rays)
    best = np.argsort(-first, axis=1)[:, :refined]
    kept = best.shape[1]
    again = np.repeat(chosen, kept, axis=0)
    from_gaps = np.take_along_axis(gaps, best[:, :, None], axis=1).reshape(-1, gap_count)
    settings: dict[str, Any] = {"variant": ASSUMED, "soft_mm": SOFT_EDGE_MM, **refining}
    score, found, trials = refine(
        prepared.lenses, prepared.path, rays, again, from_gaps,
        np.repeat(least, kept, axis=0), np.repeat(most, kept, axis=0), gap_moves(slots),
        longest_sum_mm=np.repeat(prepared.longest_gap_sum_mm(chosen), kept),
        **settings,
    )  # fmt: skip
    score = score.reshape(designs, kept)
    winner = score.argmax(axis=1)
    each = np.arange(designs)
    found = found.reshape(designs, kept, gap_count)[each, winner]
    return score[each, winner], found, trials.reshape(designs, kept).sum(axis=1) + start_count


def true_scores(prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """What designs are ranked by: the share of the light on the detector in a mount (only light
    inside the lenses' clear apertures counts), with the detector's true, sharp edge, for
    ``Prepared.ranking_rays``. The score that ``evaluate`` returns is 1 to 5 points too high, and
    more for one design than for another, as the gaps have been fitted to its few rays. A design
    that must be longer than the scene allows scores 0."""
    score = scores(prepared.lenses, prepared.path, prepared.ranking_rays, chosen, gaps, ASSUMED)
    score[is_too_long(prepared, chosen)] = 0.0
    return score


def share_into_first(
    prepared: Prepared, chosen: np.ndarray, gaps: np.ndarray, rays: Rays
) -> np.ndarray:
    """For each design, the share of these rays that get through the first lens inside its clear
    aperture, with no losses in glass and coatings."""
    nothing_behind = _path_data([_spacer_planes(())], prepared.path.detector)
    zeros = np.zeros(len(chosen))
    return light_past(
        prepared.lenses, nothing_behind, rays, 0, chosen[:, 0], gaps[:, 0], zeros, NO_LOSSES
    )


def is_too_long(prepared: Prepared, chosen: np.ndarray) -> np.ndarray:
    """True for the designs that cannot be as short as the scene asks, even with every gap at
    its least."""
    least_sum = least_gaps(prepared, chosen).sum(axis=1)
    return least_sum > prepared.longest_gap_sum_mm(chosen) + 1e-9


def describe_lens(row: LensRow) -> str:
    """A row in words: its part number, and whether it is turned round."""
    return row.part_number + (" (turned round)" if row.turned else "")
