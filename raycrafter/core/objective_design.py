"""Designing a refractor's objective from its aperture and focal ratio (#420).

The user gives the type (``OBJECTIVE_TYPES``: an achromat, an ED doublet apochromat or a triplet
apochromat), the clear aperture D and the focal ratio N. ``design_objective`` returns the glass
elements, air-spaced, for an object at infinity in visible light, with focal length f = N D.

Glass
-----
Each type has fixed glasses (``ObjectiveType.glasses``), chosen by their dispersion. Two glasses
of Abbe numbers V1 and V2 bring the C (656 nm) and F (486 nm) lines to one focus when their
powers are in the ratio -V1 / V2; the d line (588 nm) then still focuses

    f (P1 - P2) / (V1 - V2)

from them, P = (nF - nd) / (nF - nC) being each glass's partial dispersion: the secondary
spectrum.

- **Achromat**: N-BK7 and N-F2, the classic crown and flint. Their secondary spectrum is about
  f / 2000, as for any pair of ordinary glasses.
- **ED doublet apochromat**: S-FPL53, a fluorophosphate "ED" crown of low and abnormal
  dispersion, with N-KZFS2, a short flint whose partial dispersion nearly matches it: in thin
  lenses, a secondary spectrum of about f / 100000. Of the flints tried with S-FPL53 (N-ZK7,
  N-PSK3, N-LAK21, ...), it gave the smallest spots at f/4 to f/7, its weaker powers leaving
  less spherical aberration of the other colours (spherochromatism).
- **Triplet apochromat**: the same two glasses, the S-FPL53 power split between two elements
  either side of the N-KZFS2: weaker curves, so less of the higher-order aberrations that limit
  a fast doublet.

Design
------
The elements are air-spaced: each surface's curvature is free. From a thin-lens start (powers
that correct C and F, a crown near its best form), the curvatures and the distance from the last
surface to the image are solved by least squares (``_Merit``) so that

- the focal length at the d line is f (paraxial),
- the paraxial C and F foci coincide (the definition of an achromat),
- rays parallel to the axis, across the whole aperture at the C, d and F lines, meet the image
  as near the axis as they can (spherical aberration and its change with colour), and
- the coma of a beam 0.5 degrees off the axis is zero.

The solve starts from a stored solution of the same type and a near focal ratio
(``stored_start``, ``STARTS_FILE``), or from the thin-lens start outside their range: from there
it takes a few steps, where from the thin-lens start a triplet takes a second or so.

The merit traces real rays, in the meridional plane, through the spherical surfaces
(``_Merit.trace``); it is quicker than building an Optiland system for each step, and the tests check
the result by RayCrafter's own trace. The solve also finds the best focus of the three colours
together; the image is then put at the d line's best focus (least RMS spot), where the eye,
most sensitive near there, focuses a visual telescope. In an achromat it is half the
secondary spectrum from the focus of C and F.

Thickness
---------
The thicknesses follow from the curvatures, so they are worked out at each step of the solve: a
positive element is ``EDGE_THICKNESS_SHARE`` of D thick at its rim, a negative one
``CENTRE_THICKNESS_SHARE`` of D at its centre, and neighbouring elements come
``AIR_CLEARANCE_SHARE`` of D apart where they are closest (each with a floor in mm for small
objectives). The thicknesses are worked out at the clear aperture D. The first element is the
aperture stop, D across; those behind it are as wide as the beams need, which behind a negative
element can be a little more (``_Merit.semi_apertures_mm``).

A large fast objective is poor: its residual aberrations grow with D at a given N. It is
designed all the same, so that its colour and spherical aberration can be seen (Rob, #420).
This module has no Qt code.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from raycrafter.core import optic_builder
from raycrafter.core.materials import AIR
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import PlacedLens

# Fraunhofer's lines (nm): the colours an objective for the eye is corrected for.
F_LINE_NM = 486.1327
D_LINE_NM = 587.5618
C_LINE_NM = 656.2725
DESIGN_LINES_NM = (F_LINE_NM, D_LINE_NM, C_LINE_NM)

ACHROMAT = "achromat"
ED_DOUBLET = "ed_doublet"
TRIPLET = "triplet"

# The thicknesses as shares of the aperture D, with floors (mm) for small objectives. For a 4
# inch (101.6 mm) objective: positive elements 3 mm thick at the rim, negative ones 6 mm at the
# centre, 0.4 mm of air between elements where they are closest.
EDGE_THICKNESS_SHARE = 0.03
EDGE_THICKNESS_FLOOR_MM = 2.0
CENTRE_THICKNESS_SHARE = 0.06
CENTRE_THICKNESS_FLOOR_MM = 2.5
AIR_CLEARANCE_SHARE = 0.004
AIR_CLEARANCE_FLOOR_MM = 0.3

# The merit: rays on the axis in rings of equal area (so their mean square is the spot's), and
# a fan across the pupil in the meridional plane at COMA_FIELD_DEG for the coma.
_RING_COUNT = 8
_COMA_FIELD_DEG = 0.5
_COMA_FAN = (0.35, 0.7, 1.0)  # heights in the pupil, either side of the chief ray
# Weights: the focal length and the C-F focus are constraints; the coma counts three times a ray
# of the spot. The two constraints are in mm (focal length; focus shift as the blur it makes,
# shift / 2N), the rays in mm at the image. The solve runs first with the constraints weighted
# lightly, which is quick, then again from there with them weighted heavily, so that they hold
# to a micrometre or so: heavily weighted from the start, the solve takes ten times as long.
_SOLVE_CONSTRAINT_WEIGHT = 10.0
_FINAL_CONSTRAINT_WEIGHT = 1000.0
_SOLVE_TOLERANCE = 1e-10
_COMA_WEIGHT = 3.0
_FAILED_RESIDUAL = 10.0  # for a ray that misses a surface, or curves that cannot reach the rim
_MAX_CURVATURE_SHARE = 0.98  # |c| R: a surface steeper than this cannot be made
_MAX_SOLVE_STEPS = 4000
_MAX_FINAL_STEPS = 400
# Elements behind the first pass beams up to this angle off the axis whole: a field larger than
# the eyepieces' widest (2 inch, 46 mm) at f/4 to f/10 of any aperture.
_EDGE_FIELD_DEG = 1.0
_SEMI_APERTURE_STEP_MM = 0.1
_PROFILE_SAMPLES = 40  # heights at which the thicknesses across the aperture are looked at
_REPORT_RING_COUNT = 32  # rings of the RMS spot reported

# Solutions stored as starting points for the solve (``stored_start``), made by
# ``scripts/make_objective_starts.py``: for each type, at every half stop of focal ratio across
# the refractor's range, for a 6 inch objective (above the thickness floors).
STARTS_FILE = Path(__file__).parent / "objective_starts.json"
STARTS_DIAMETER_MM = 6 * 25.4
STARTS_FOCAL_RATIOS = tuple(4.0 + 0.5 * step for step in range(13))  # f/4 to f/10

# How near the solve must come to the focal length (as a share of f) and to a common C and F
# focus (as a share of the secondary spectrum's scale, f / 2000) for the design to be used.
_FOCAL_LENGTH_TOLERANCE = 1e-4
_COLOUR_TOLERANCE = 1e-6


@dataclass(frozen=True)
class ObjectiveType:
    """A kind of objective: its glasses, front to back, and its usual focal ratio.

    Attributes
    ----------
    name : str
        Its key, kept in files: never change it.
    label : str
        What the window calls it.
    glasses : tuple of str
        The glass of each element, front to back.
    positive : tuple of bool
        True for each element of positive power.
    shape_factors : tuple of float or None
        Each element's Coddington shape factor at the start of the solve; None for one whose
        front matches the back of the element in front of it, as in a Fraunhofer doublet.
    default_focal_ratio : float
        The focal ratio usually made: f/10 for an achromat, f/7 for an apochromat.
    """

    name: str
    label: str
    glasses: tuple[str, ...]
    positive: tuple[bool, ...]
    shape_factors: tuple[float | None, ...]
    default_focal_ratio: float


OBJECTIVE_TYPES: dict[str, ObjectiveType] = {
    objective.name: objective
    for objective in (
        ObjectiveType(ACHROMAT, "Achromat", ("N-BK7", "N-F2"), (True, False), (0.7, None), 10.0),
        ObjectiveType(
            ED_DOUBLET,
            "ED doublet apochromat",
            ("S-FPL53", "N-KZFS2"),
            (True, False),
            (0.7, None),
            7.0,
        ),
        ObjectiveType(
            TRIPLET,
            "Triplet apochromat",
            ("S-FPL53", "N-KZFS2", "S-FPL53"),
            (True, False, True),
            (0.7, None, 0.7),
            7.0,
        ),
    )
}


@dataclass(frozen=True)
class ObjectiveDesign:
    """A designed objective: its surfaces and what they give.

    Attributes
    ----------
    objective : ObjectiveType
        Its type.
    diameter_mm : float
        The clear aperture D, that of the first element.
    focal_ratio : float
        N, as asked for.
    radii_mm : tuple of float
        The radius of each surface, front to back, two per element (positive: centre of
        curvature behind the surface).
    thicknesses_mm : tuple of float
        The centre thickness of each element.
    air_gaps_mm : tuple of float
        The air between neighbouring elements, on the axis.
    focal_length_mm : float
        The paraxial focal length at the d line.
    back_focus_mm : float
        From the last surface to the image: the d line's best focus (least RMS spot).
    paraxial_back_focus_mm : dict of float to float
        From the last surface to the paraxial focus, by wavelength (nm): the C, d and F lines.
    rms_spot_um : float
        The RMS radius of the spot on the axis at the image, of the three lines together.
    semi_apertures_mm : tuple of float
        Each element's semi-aperture: D / 2 for the first, the aperture stop; those behind it
        are wide enough to pass the beams whole (``_Merit.semi_apertures_mm``).
    """

    objective: ObjectiveType
    diameter_mm: float
    focal_ratio: float
    radii_mm: tuple[float, ...]
    thicknesses_mm: tuple[float, ...]
    air_gaps_mm: tuple[float, ...]
    focal_length_mm: float
    back_focus_mm: float
    paraxial_back_focus_mm: dict[float, float]
    rms_spot_um: float
    semi_apertures_mm: tuple[float, ...]

    @property
    def secondary_spectrum_mm(self) -> float:
        """How far the d line's paraxial focus is from that of the C and F lines (mm): positive
        if it is behind it."""
        focus = self.paraxial_back_focus_mm
        return focus[D_LINE_NM] - 0.5 * (focus[C_LINE_NM] + focus[F_LINE_NM])

    @property
    def length_mm(self) -> float:
        """From the front surface to the back surface, on the axis."""
        return sum(self.thicknesses_mm) + sum(self.air_gaps_mm)

    def lenses(self, z: float = 0.0) -> list[PlacedLens]:
        """The elements as lenses, the front vertex of the first at ``z``. Each is named after
        its place and glass, e.g. "Objective 1, N-BK7"."""
        lenses = []
        front_z = z
        for number, glass in enumerate(self.objective.glasses):
            front = LensSurface(
                radius=self.radii_mm[2 * number],
                thickness_after=self.thicknesses_mm[number],
                material_after=glass,
            )
            back = LensSurface(
                radius=self.radii_mm[2 * number + 1], thickness_after=0.0, material_after=AIR
            )
            lenses.append(
                PlacedLens(
                    part_number=f"Objective {number + 1}, {glass}",
                    surfaces=[front, back],
                    semi_aperture=self.semi_apertures_mm[number],
                    z=front_z,
                    is_negative=not self.objective.positive[number],
                )
            )
            if number < len(self.air_gaps_mm):
                front_z += self.thicknesses_mm[number] + self.air_gaps_mm[number]
        return lenses


def objective_type(name: str) -> ObjectiveType:
    """The objective type called ``name`` (a key of ``OBJECTIVE_TYPES``).

    Raises
    ------
    ValueError
        If there is no such type.
    """
    if name not in OBJECTIVE_TYPES:
        known = ", ".join(OBJECTIVE_TYPES)
        raise ValueError(f"The objective must be one of {known}, not {name!r}")
    return OBJECTIVE_TYPES[name]


@functools.lru_cache(maxsize=64)
def design_objective(type_name: str, diameter_mm: float, focal_ratio: float) -> ObjectiveDesign:
    """Design the objective of this type, clear aperture and focal ratio, as the module
    docstring describes. Remembered for the last few inputs: the window asks again for the same
    design to draw it, place it and show its results.

    Raises
    ------
    ValueError
        If the type is unknown, a number is not positive, or no such objective was found.
    """
    objective = objective_type(type_name)
    if not (diameter_mm > 0.0 and focal_ratio > 0.0):
        raise ValueError("An objective needs a diameter and a focal ratio greater than 0")
    merit = _Merit(objective, diameter_mm, focal_ratio)
    start = stored_start(type_name, focal_ratio)
    unknowns = solve(merit, merit.start() if start is None else start)
    curvatures, back_focus_mm = merit.unpack(unknowns)
    if not merit.makeable(curvatures):
        raise ValueError(f"No {objective.label.lower()} of f/{focal_ratio:g} could be designed")
    thicknesses = merit.thicknesses(curvatures)
    paraxial = {
        wavelength_nm: merit.paraxial(curvatures, thicknesses, row)
        for wavelength_nm, row in zip(DESIGN_LINES_NM, merit.indices, strict=True)
    }
    focal_length_mm = paraxial[D_LINE_NM][0]
    colour_shift_mm = paraxial[C_LINE_NM][1] - paraxial[F_LINE_NM][1]
    focal_length_mm_wanted = diameter_mm * focal_ratio
    if (
        abs(focal_length_mm / focal_length_mm_wanted - 1.0) > _FOCAL_LENGTH_TOLERANCE
        or abs(colour_shift_mm) > _COLOUR_TOLERANCE * focal_length_mm_wanted
    ):
        raise ValueError(f"No {objective.label.lower()} of f/{focal_ratio:g} could be designed")

    report_rays = merit.radius_mm * np.sqrt(
        (np.arange(_REPORT_RING_COUNT) + 0.5) / _REPORT_RING_COUNT
    )
    y, z, slope, _ = merit.trace_to_last(curvatures, thicknesses, report_rays, 0.0)
    # The d line's best focus: where the RMS of y + (L - z) slope is least, a linear least
    # squares in L.
    d_row = DESIGN_LINES_NM.index(D_LINE_NM)
    offset = y[d_row] - z[d_row] * slope[d_row]
    back_focus_mm = float(-np.sum(offset * slope[d_row]) / np.sum(slope[d_row] ** 2))
    spot_mm = y + (back_focus_mm - z) * slope
    element_count = len(objective.glasses)
    return ObjectiveDesign(
        objective=objective,
        diameter_mm=diameter_mm,
        focal_ratio=focal_ratio,
        radii_mm=tuple(math.inf if c == 0.0 else 1.0 / c for c in curvatures),
        thicknesses_mm=tuple(float(t) for t in thicknesses[0::2]),
        air_gaps_mm=tuple(float(t) for t in thicknesses[1::2][: element_count - 1]),
        focal_length_mm=float(focal_length_mm),
        back_focus_mm=float(back_focus_mm),
        paraxial_back_focus_mm={
            wavelength_nm: float(focus[1]) for wavelength_nm, focus in paraxial.items()
        },
        rms_spot_um=1000.0 * float(np.sqrt(np.mean(spot_mm**2))),
        semi_apertures_mm=merit.semi_apertures_mm(curvatures, thicknesses),
    )


def solve(merit: _Merit, start: np.ndarray) -> np.ndarray:
    """The unknowns that make ``merit`` small, from ``start``: first with the constraints
    weighted lightly, then heavily (``_SOLVE_CONSTRAINT_WEIGHT``)."""
    unknowns = start
    for weight, steps in (
        (_SOLVE_CONSTRAINT_WEIGHT, _MAX_SOLVE_STEPS),
        (_FINAL_CONSTRAINT_WEIGHT, _MAX_FINAL_STEPS),
    ):
        merit.constraint_weight = weight
        unknowns = least_squares(
            merit.residuals,
            unknowns,
            method="lm",
            max_nfev=steps,
            xtol=_SOLVE_TOLERANCE,
            ftol=_SOLVE_TOLERANCE,
        ).x
    return unknowns


@functools.cache
def _stored_starts() -> dict[str, dict[float, list[float]]]:
    """``STARTS_FILE`` read: by type, the solved unknowns by focal ratio."""
    data = json.loads(STARTS_FILE.read_text(encoding="utf-8"))
    return {
        type_name: {float(ratio): unknowns for ratio, unknowns in by_ratio.items()}
        for type_name, by_ratio in data["starts"].items()
    }


def stored_start(type_name: str, focal_ratio: float) -> np.ndarray | None:
    """Where the solve starts for this type and focal ratio: the stored solutions
    (``STARTS_FILE``) of the focal ratios either side, interpolated linearly; None if there are
    none for the type, or the ratio is outside those stored.

    The unknowns are the curvatures times f and the back focus over f, so a solution at one
    aperture is very near that at any other of the same focal ratio: only the thickness floors
    (for apertures under about 3 inch) differ. From there the solve takes a few steps.
    """
    by_ratio = _stored_starts().get(type_name)
    if not by_ratio:
        return None
    ratios = sorted(by_ratio)
    if not ratios[0] <= focal_ratio <= ratios[-1]:
        return None
    above = next(ratio for ratio in ratios if ratio >= focal_ratio)
    below = max(ratio for ratio in ratios if ratio <= focal_ratio)
    if above == below:
        return np.array(by_ratio[above])
    share = (focal_ratio - below) / (above - below)
    return (1.0 - share) * np.array(by_ratio[below]) + share * np.array(by_ratio[above])


def make_stored_starts() -> dict:
    """The contents of ``STARTS_FILE``, solved afresh from the thin-lens starts at
    ``STARTS_DIAMETER_MM`` for each type and each of ``STARTS_FOCAL_RATIOS``. Run by
    ``scripts/make_objective_starts.py`` when a type, its glasses or the merit change."""
    starts: dict[str, dict[str, list[float]]] = {}
    for type_name, objective in OBJECTIVE_TYPES.items():
        starts[type_name] = {}
        for focal_ratio in STARTS_FOCAL_RATIOS:
            merit = _Merit(objective, STARTS_DIAMETER_MM, focal_ratio)
            unknowns = solve(merit, merit.start())
            starts[type_name][f"{focal_ratio:g}"] = [round(float(x), 12) for x in unknowns]
    return {"diameter_mm": STARTS_DIAMETER_MM, "starts": starts}


def _sag_mm(curvature: float, heights: np.ndarray) -> np.ndarray:
    """The sag of a spherical surface (mm) at these heights; it must reach them."""
    return curvature * heights**2 / (1.0 + np.sqrt(1.0 - (curvature * heights) ** 2))


class _Merit:
    """What the solve makes small, for one type, aperture and focal ratio.

    The unknowns are each surface's curvature times f, and the distance from the last surface
    to the image over f, so that all are of a size whatever the objective's scale.
    """

    def __init__(self, objective: ObjectiveType, diameter_mm: float, focal_ratio: float) -> None:
        self.objective = objective
        self.radius_mm = diameter_mm / 2.0
        self.focal_ratio = focal_ratio
        self.focal_length_mm = diameter_mm * focal_ratio
        # Indices by wavelength (rows, DESIGN_LINES_NM) and element (columns).
        self.indices = np.array(
            [
                [
                    float(optic_builder.glass(glass).n(wavelength_nm / 1000.0)[0])
                    for glass in objective.glasses
                ]
                for wavelength_nm in DESIGN_LINES_NM
            ]
        )
        self.edge_mm = max(EDGE_THICKNESS_FLOOR_MM, EDGE_THICKNESS_SHARE * diameter_mm)
        self.centre_mm = max(CENTRE_THICKNESS_FLOOR_MM, CENTRE_THICKNESS_SHARE * diameter_mm)
        self.clearance_mm = max(AIR_CLEARANCE_FLOOR_MM, AIR_CLEARANCE_SHARE * diameter_mm)
        self.profile_heights = np.linspace(0.0, self.radius_mm, _PROFILE_SAMPLES)
        self.ring_heights = self.radius_mm * np.sqrt((np.arange(_RING_COUNT) + 0.5) / _RING_COUNT)
        fan = np.array(_COMA_FAN)
        self.fan_heights = self.radius_mm * np.concatenate([-fan, [0.0], fan])
        self.constraint_weight = _SOLVE_CONSTRAINT_WEIGHT
        self.residual_count = 2 + len(DESIGN_LINES_NM) * _RING_COUNT + len(_COMA_FAN)

    def start(self) -> np.ndarray:
        """The thin-lens start: element powers that correct C and F, the positive power shared
        equally between the positive elements, each shaped by its ``shape_factors``."""
        d_row = self.indices[DESIGN_LINES_NM.index(D_LINE_NM)]
        f_row = self.indices[DESIGN_LINES_NM.index(F_LINE_NM)]
        c_row = self.indices[DESIGN_LINES_NM.index(C_LINE_NM)]
        abbe = (d_row - 1.0) / (f_row - c_row)
        positive = np.array(self.objective.positive)
        # Thin lenses in contact: sum of powers 1 / f, sum of power / V zero. The positive
        # elements share one glass's Abbe number, as the negative ones do.
        abbe_positive, abbe_negative = abbe[positive][0], abbe[~positive][0]
        power_positive = abbe_positive / (abbe_positive - abbe_negative) / positive.sum()
        power_negative = -abbe_negative / (abbe_positive - abbe_negative) / (~positive).sum()
        curvatures: list[float] = []
        for number, shape_factor in enumerate(self.objective.shape_factors):
            power = power_positive if positive[number] else power_negative
            curvature_difference = power / (d_row[number] - 1.0)  # c1 - c2, times f
            if shape_factor is None:
                front = curvatures[-1]
            else:
                front = curvature_difference * (shape_factor + 1.0) / 2.0
            curvatures += [front, front - curvature_difference]
        return np.array(curvatures + [1.0])

    def unpack(self, unknowns: np.ndarray) -> tuple[np.ndarray, float]:
        """The curvatures (1/mm) and the distance from the last surface to the image (mm)."""
        return unknowns[:-1] / self.focal_length_mm, float(unknowns[-1]) * self.focal_length_mm

    def semi_apertures_mm(
        self, curvatures: np.ndarray, thicknesses: np.ndarray
    ) -> tuple[float, ...]:
        """Each element's semi-aperture (mm): the first's is D / 2, the stop; each other's is
        wide enough for the rim rays of beams at up to ``_EDGE_FIELD_DEG`` to pass it, rounded
        up to ``_SEMI_APERTURE_STEP_MM``, and never less than D / 2. A negative element spreads
        the beam: behind it, in a triplet, the last element must be a little wider than the
        first."""
        rim = np.array([-self.radius_mm, self.radius_mm])
        largest = np.zeros(len(curvatures))
        for angle_deg in (0.0, _EDGE_FIELD_DEG):
            heights = self.trace_to_last(curvatures, thicknesses, rim, angle_deg)[3]
            largest = np.maximum(largest, heights)
        sizes = [self.radius_mm]
        for number in range(1, len(self.objective.glasses)):
            widest = max(largest[2 * number], largest[2 * number + 1])
            step = _SEMI_APERTURE_STEP_MM
            sizes.append(max(self.radius_mm, math.ceil(widest / step) * step))
        return tuple(sizes)

    def makeable(self, curvatures: np.ndarray) -> bool:
        """True if every surface reaches the rim, not too steeply."""
        return bool(np.all(np.abs(curvatures) * self.radius_mm < _MAX_CURVATURE_SHARE))

    def thicknesses(self, curvatures: np.ndarray) -> np.ndarray:
        """The distance after each surface but the last (mm): element, air, element, ...

        A positive element is ``edge_mm`` thick at the rim (and at least half ``centre_mm``
        anywhere), a negative one ``centre_mm`` at its thinnest; the air between two elements
        is ``clearance_mm`` where they are closest.
        """
        heights = self.profile_heights
        distances = []
        element_count = len(self.objective.glasses)
        for number in range(element_count):
            front, back = curvatures[2 * number], curvatures[2 * number + 1]
            # The glass's thickness across the aperture, less its centre thickness.
            profile = _sag_mm(back, heights) - _sag_mm(front, heights)
            if self.objective.positive[number]:
                thickness = max(self.edge_mm - profile[-1], 0.5 * self.centre_mm - profile.min())
            else:
                thickness = self.centre_mm - profile.min()
            distances.append(thickness)
            if number < element_count - 1:
                gap_profile = _sag_mm(curvatures[2 * number + 2], heights) - _sag_mm(back, heights)
                distances.append(self.clearance_mm - gap_profile.min())
        return np.array(distances)

    def _index_after(self, surface: int, row: np.ndarray) -> float | np.ndarray:
        """The index after a surface: the element's glass after a front, air after a back."""
        return row[surface // 2] if surface % 2 == 0 else 1.0

    def paraxial(
        self, curvatures: np.ndarray, thicknesses: np.ndarray, row: np.ndarray
    ) -> tuple[float, float]:
        """The focal length and the back focal length (mm) at the indices ``row``, by a
        paraxial y-nu trace of a ray parallel to the axis at height 1."""
        height, angle, index_before = 1.0, 0.0, 1.0  # angle is n u
        for surface, curvature in enumerate(curvatures):
            index_after = self._index_after(surface, row)
            angle -= height * curvature * (index_after - index_before)
            if surface < len(curvatures) - 1:
                height += thicknesses[surface] * angle / index_after
            index_before = index_after
        return -1.0 / angle, -height / angle

    def trace(
        self,
        curvatures: np.ndarray,
        thicknesses: np.ndarray,
        heights: np.ndarray,
        angle_deg: float,
        image_distance_mm: float,
    ) -> np.ndarray:
        """Where rays meet the image, ``image_distance_mm`` behind the last surface (mm from the
        axis), by wavelength (rows) and ray (columns); ``trace_to_last`` says which rays."""
        y, z, slope, _ = self.trace_to_last(curvatures, thicknesses, heights, angle_deg)
        return y + (image_distance_mm - z) * slope

    def trace_to_last(
        self,
        curvatures: np.ndarray,
        thicknesses: np.ndarray,
        heights: np.ndarray,
        angle_deg: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        """Rays leaving the last surface: their heights y (mm), their z from its vertex (mm)
        and their slopes dy/dz, by wavelength (rows) and ray (columns); and the largest height
        of any ray at each surface (mm).

        An exact trace in the meridional plane. The rays start at the front vertex's plane, at
        ``heights``, at ``angle_deg`` to the axis. NaN for a ray that misses a surface or is
        totally reflected.
        """
        largest_heights = []
        shape = (len(DESIGN_LINES_NM), len(heights))
        y = np.broadcast_to(heights, shape).astype(float)
        z = np.zeros(shape)  # from the current surface's vertex
        direction_y = np.full(shape, math.sin(math.radians(angle_deg)))
        direction_z = np.full(shape, math.cos(math.radians(angle_deg)))
        index_before = np.ones((len(DESIGN_LINES_NM), 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            for surface, curvature in enumerate(curvatures):
                # The sphere c (y^2 + z^2) - 2 z = 0 meets the ray at a distance s along it
                # where c s^2 - 2 b s + a = 0; the root nearer the vertex, in its stable form.
                a = curvature * (y * y + z * z) - 2.0 * z
                b = direction_z - curvature * (y * direction_y + z * direction_z)
                distance = a / (b + np.sqrt(b * b - curvature * a))
                y = y + distance * direction_y
                z = z + distance * direction_z
                largest_heights.append(float(np.nanmax(np.abs(y), initial=0.0)))
                normal_y, normal_z = -curvature * y, 1.0 - curvature * z  # unit, along +z
                # The element's glass after a front surface, air after a back one.
                if surface % 2 == 0:
                    index_after = self.indices[:, surface // 2 : surface // 2 + 1]
                else:
                    index_after = np.ones((len(DESIGN_LINES_NM), 1))
                ratio = index_before / index_after
                cos_in = direction_y * normal_y + direction_z * normal_z
                cos_out = np.sqrt(1.0 - ratio * ratio * (1.0 - cos_in * cos_in))
                factor = cos_out - ratio * cos_in
                direction_y = ratio * direction_y + factor * normal_y
                direction_z = ratio * direction_z + factor * normal_z
                index_before = index_after
                if surface < len(curvatures) - 1:
                    z = z - thicknesses[surface]
            return y, z, direction_y / direction_z, largest_heights

    def residuals(self, unknowns: np.ndarray) -> np.ndarray:
        """The errors the solve makes small (module docstring), in mm."""
        curvatures, image_distance_mm = self.unpack(unknowns)
        if not self.makeable(curvatures):
            return np.full(self.residual_count, _FAILED_RESIDUAL)
        thicknesses = self.thicknesses(curvatures)
        d_row, f_row, c_row = (
            self.indices[DESIGN_LINES_NM.index(line)] for line in (D_LINE_NM, F_LINE_NM, C_LINE_NM)
        )
        focal_length_mm = self.paraxial(curvatures, thicknesses, d_row)[0]
        colour_shift_mm = (
            self.paraxial(curvatures, thicknesses, c_row)[1]
            - self.paraxial(curvatures, thicknesses, f_row)[1]
        )
        constraints = self.constraint_weight * np.array(
            [focal_length_mm - self.focal_length_mm, colour_shift_mm / (2.0 * self.focal_ratio)]
        )
        spot = self.trace(curvatures, thicknesses, self.ring_heights, 0.0, image_distance_mm)
        fan = self.trace(
            curvatures, thicknesses, self.fan_heights, _COMA_FIELD_DEG, image_distance_mm
        )
        fan_d = fan[DESIGN_LINES_NM.index(D_LINE_NM)]
        count = len(_COMA_FAN)
        chief = fan_d[count]
        # Coma: the mean of the rays either side of the chief ray, less the chief ray. Defocus,
        # astigmatism and spherical aberration move the two sides oppositely and cancel.
        coma = 0.5 * (fan_d[:count] + fan_d[count + 1 :]) - chief
        residuals = np.concatenate([constraints, spot.ravel(), _COMA_WEIGHT * coma])
        return np.nan_to_num(residuals, nan=_FAILED_RESIDUAL)
