"""The Diesel2p two-photon mesoscope's lenses, from their published prescription.

The Diesel2p is a mesoscope with a field of 5 x 5 mm at NA 0.54 and two independent scan engines. Its
lenses are custom, and their design is published in

    Yu, C.-H., Stirman, J. N., Yu, Y., Hira, R. & Smith, S. L. Diesel2p mesoscope with dual
    independent scan engines for flexible capture of dynamics in distributed neural circuitry.
    Nature Communications 12, 6639 (2021), doi 10.1038/s41467-021-26736-4,

under the Creative Commons BY 4.0 licence. The tables are its Supplementary Figures 2 (the relay
between the two galvos), 3 (scan lens, beam splitter and tube lens) and 4 (objective and sample).
Its drawings show the first doublet of the relay and of the scan lens with a flat rim out to its full
23.5 mm.

**The numbers are those printed, none changed.** The tables are pictures in the paper, so each group was
checked by its paraxial properties at 910 nm (``tests/test_unit/test_diesel2p_design.py``):

=====================================  ==========  ============================================
Quantity (910 nm)                      Value       The paper
=====================================  ==========  ============================================
Relay between the galvos, M            -1.000      1:1 and afocal
Scan lens, focal length                60.94 mm    61 mm
Tube lens, focal length                242.50 mm   243 mm
Y galvo to the objective's pupil, M    -3.98       4x
Objective, focal length                30.43 mm    30 mm
Objective, focus behind its last lens  10.17 mm    10.18 mm (its gaps, coverslip and tissue)
Objective, front focal point           13.35 mm    pupil 13.53 mm behind the first vertex
=====================================  ==========  ============================================

The glasses are Ohara's (S-...) and Schott's: ``LF5`` is Schott's, and the paper's "BK7" is N-BK7. The
semi-diameters are the printed ones, a different one for each face where the paper has it so.

What is not in the paper is not here: the mounts, the edges of the glass beyond the semi-diameters, the
folds between the lenses, the dichroic between tube lens and objective, the size of the beam and the
deformable mirror. The first relay (resonant mirror to X galvo) is left out too: its scan lens is a
maker's black box. The paper's two scan paths have the same lenses from there on; this is its Pathway 1,
whose light is p-polarised and goes straight through the cube.

It has no Qt code.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from raycrafter.core import beam_splitter_cube, windows
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.lens_coating import FIXED_REFLECTANCE
from raycrafter.core.materials import AIR
from raycrafter.core.optic_builder import is_diverging
from raycrafter.core.prescription import LensSurface
from raycrafter.core.state import LensCoating, PlacedLens, new_element_id

SOURCE = "Yu et al. 2021, Nature Communications 12, 6639, Supp. Figs. 2 to 4"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
DESIGN_WAVELENGTH_NM = 910.0
NUMERICAL_APERTURE = 0.54
# "coated with broad band anti-reflective coating, Ravg <1.5% at 475nm-1100nm" (the paper's Methods): the
# most each face may reflect. The cube and the coverslip are not said to be coated.
FACE_REFLECTANCE_PERCENT = 1.5


class PrintedSurface(NamedTuple):
    """A row of the paper's tables: lengths in mm; ``glass`` is what is behind it, "" for air."""

    radius: float
    thickness: float
    glass: str
    semi_diameter: float


# Surfaces 16 to 34. The second half (from surface 26) is the first turned round.
RELAY_2 = (
    PrintedSurface(-28.758, 18.905, "S-PHM52", 13.0),
    PrintedSurface(-15.850, 11.727, "N-SF57", 15.0),
    PrintedSurface(-35.283, 0.25, "", 23.5),
    PrintedSurface(92.835, 14.141, "N-SF57", 30.0),
    PrintedSurface(36.302, 25.009, "S-LAH53", 30.0),
    PrintedSurface(-73.561, 39.995, "", 30.0),
    PrintedSurface(-29.129, 15.824, "N-SF57", 25.0),
    PrintedSurface(-36.881, 9.427, "N-BK7", 30.0),
    PrintedSurface(-46.980, 20.0, "", 30.0),  # 10 + 10 mm about surface 25, a compensator
    PrintedSurface(46.980, 9.427, "N-BK7", 30.0),
    PrintedSurface(36.881, 15.824, "N-SF57", 30.0),
    PrintedSurface(29.129, 39.995, "", 25.0),
    PrintedSurface(73.561, 25.009, "S-LAH53", 30.0),
    PrintedSurface(-36.302, 14.141, "N-SF57", 30.0),
    PrintedSurface(-92.835, 0.25, "", 30.0),
    PrintedSurface(35.283, 11.727, "N-SF57", 23.5),
    PrintedSurface(15.850, 18.905, "S-PHM52", 15.0),
    PrintedSurface(28.758, 0.0, "", 13.0),
)

# Surfaces 38 to 46: the paper's own rows, equal to 16 to 24.
SCAN_LENS = (
    PrintedSurface(-28.758, 18.905, "S-PHM52", 13.0),
    PrintedSurface(-15.850, 11.727, "N-SF57", 15.0),
    PrintedSurface(-35.283, 0.25, "", 23.5),
    PrintedSurface(92.835, 14.141, "N-SF57", 30.0),
    PrintedSurface(36.302, 25.009, "S-LAH53", 30.0),
    PrintedSurface(-73.561, 39.995, "", 30.0),
    PrintedSurface(-29.129, 15.824, "N-SF57", 25.0),
    PrintedSurface(-36.881, 9.427, "N-BK7", 30.0),
    PrintedSurface(-46.980, 0.0, "", 30.0),
)

# Surfaces 50 to 57.
TUBE_LENS = (
    PrintedSurface(-54.856, 19.753, "N-BK7", 42.5),
    PrintedSurface(-94.92, 0.25, "", 50.0),
    PrintedSurface(471.246, 25.0, "S-PHM52", 50.0),
    PrintedSurface(-117.056, 11.366, "LF5", 50.0),
    PrintedSurface(-134.483, 129.824, "", 50.0),
    PrintedSurface(119.545, 4.991, "LF5", 45.0),
    PrintedSurface(53.014, 24.765, "S-FPL51", 45.0),
    PrintedSurface(167.417, 0.0, "", 45.0),
)

# Surfaces 59 to 71.
OBJECTIVE = (
    PrintedSurface(-39.472, 14.678, "S-TIH6", 22.0),
    PrintedSurface(121.92, 11.247, "", 26.75),
    PrintedSurface(299.796, 15.845, "N-SK2", 35.75),
    PrintedSurface(-68.377, 29.202, "", 35.75),
    PrintedSurface(340.055, 25.0, "N-SK2", 45.0),
    PrintedSurface(-87.103, 1.379, "", 45.0),
    PrintedSurface(118.661, 25.0, "S-PHM52", 42.0),
    PrintedSurface(-65.237, 7.171, "S-TIH53", 42.0),
    PrintedSurface(352.311, 7.637, "", 42.0),  # a compensator
    PrintedSurface(47.688, 20.378, "S-PHM52", 35.6),
    PrintedSurface(102.060, 17.002, "", 30.2),
    PrintedSurface(37.297, 23.286, "S-TIH53", 21.1),
    PrintedSurface(30.348, 0.0, "", 10.0),
)

# The gaps between the groups (mm). A compensator is a gap the makers adjust on assembly.
GALVO_TO_RELAY_MM = 15.458 + 1.937  # surfaces 14 to 16; also 36 to 38, galvo to scan lens
RELAY_TO_GALVO_MM = 1.937 + 15.458  # surfaces 34 to 36, a compensator
SCAN_LENS_TO_CUBE_MM = 10.0 + 20.0  # surfaces 46 to 48, through the focus
CUBE_SIZE_MM = 75.0
CUBE_TO_TUBE_LENS_MM = 110.032  # a compensator
TUBE_LENS_TO_PUPIL_MM = 150.0  # a compensator
PUPIL_BEHIND_OBJECTIVE_FRONT_MM = 13.53
TUBE_LENS_TO_OBJECTIVE_MM = TUBE_LENS_TO_PUPIL_MM - PUPIL_BEHIND_OBJECTIVE_FRONT_MM
OBJECTIVE_TO_COVERSLIP_MM = 1.695 + 8.0  # surfaces 71 to 73; the 8 mm is the focus adjustment
COVERSLIP_MM = 0.15
TISSUE_MM = 0.5
TISSUE_MEDIUM = "SEAWATER"
# The paper gives the light's reach on the coverslip (2.906 mm), not a size: wide enough for any field.
COVERSLIP_DIAMETER_MM = 12.0


def _lenses(rows: tuple[PrintedSurface, ...], name: str) -> list[PlacedLens]:
    """The lenses of a table, the first vertex at z = 0: one for each run of glass, cemented pieces
    together, called ``name`` and their number."""
    lenses = [copy.deepcopy(lens) for lens in _made_lenses(rows, name)]
    for lens in lenses:
        lens.element_id = new_element_id()
    return lenses


@functools.cache
def _made_lenses(rows: tuple[PrintedSurface, ...], name: str) -> tuple[PlacedLens, ...]:
    """As ``_lenses``, made once: whether each lens diverges takes a few ms to work out."""
    lenses: list[PlacedLens] = []
    surfaces: list[LensSurface] = []
    z_mm = front_z_mm = 0.0
    for row in rows:
        surfaces.append(
            LensSurface(
                radius=row.radius,
                thickness_after=row.thickness if row.glass else 0.0,
                material_after=row.glass or AIR,
                semi_aperture_mm=row.semi_diameter,
            )
        )
        z_mm += row.thickness
        if not row.glass:
            number = len(lenses) + 1
            lens = PlacedLens(
                part_number=f"Diesel2p {name[0].lower()}{name[1:]} {number}",
                surfaces=surfaces,
                semi_aperture=max(surface.semi_aperture_mm or 0.0 for surface in surfaces),
                z=front_z_mm,
                label=f"{name} {number}",
                coating=LensCoating(
                    FIXED_REFLECTANCE, reflectance_percent=FACE_REFLECTANCE_PERCENT
                ),
            )
            lens.is_negative = is_diverging(lens)
            lenses.append(lens)
            surfaces, front_z_mm = [], z_mm
    return tuple(lenses)


def relay_2_elements() -> list[PlacedLens]:
    """The relay from the X galvo to the Y galvo: six doublets, the first vertex at z = 0."""
    return _lenses(RELAY_2, "Relay lens")


def scan_lens_elements() -> list[PlacedLens]:
    """The scan lens: three doublets, the first vertex at z = 0."""
    return _lenses(SCAN_LENS, "Scan lens")


def cube_element() -> PlacedLens:
    """The polarising cube that joins the two scan paths, its front at z = 0. The paper has no shares
    for its diagonal, so it has RayCrafter's usual ones."""
    cube = beam_splitter_cube.make_cube(CUBE_SIZE_MM, "N-BK7", kind="polarising")
    cube.label = "Polarising cube"
    return cube


def tube_lens_elements() -> list[PlacedLens]:
    """The tube lens: a singlet and two doublets, the first vertex at z = 0."""
    return _lenses(TUBE_LENS, "Tube lens")


def objective_elements() -> list[PlacedLens]:
    """The objective: six lenses, the fourth a doublet, the first vertex at z = 0."""
    return _lenses(OBJECTIVE, "Objective lens")


def coverslip_element() -> PlacedLens:
    """The coverslip, its front at z = 0."""
    coverslip = windows.make_window(COVERSLIP_DIAMETER_MM, COVERSLIP_MM, "N-BK7")
    coverslip.label = "Coverslip"
    return coverslip


# ------------------------------------------------------------------ paraxial properties


def _index(material: str, wavelength_nm: float) -> float:
    return 1.0 if material == AIR else float(refractive_index(material, wavelength_nm)[0])


def _matrix(surfaces: Sequence[LensSurface], wavelength_nm: float) -> np.ndarray:
    """The ray matrix, for (height, n x slope), from the first vertex to the last."""
    matrix = np.eye(2)
    index = 1.0
    for number, surface in enumerate(surfaces):
        next_index = _index(surface.material_after, wavelength_nm)
        curvature = 0.0 if math.isinf(surface.radius) else 1.0 / surface.radius
        matrix = np.array([[1.0, 0.0], [-(next_index - index) * curvature, 1.0]]) @ matrix
        index = next_index
        if number < len(surfaces) - 1:
            matrix = np.array([[1.0, surface.thickness_after / index], [0.0, 1.0]]) @ matrix
    return matrix


def gap_matrix(length_mm: float) -> np.ndarray:
    """The ray matrix, for (height, n x slope), of a length of air."""
    return np.array([[1.0, length_mm], [0.0, 1.0]])


def paraxial_matrix(
    lenses: Sequence[PlacedLens], wavelength_nm: float = DESIGN_WAVELENGTH_NM
) -> np.ndarray:
    """The ray matrix, for (height, n x slope), of lenses in air, from the first vertex of the first
    to the last vertex of the last: [[A, B], [C, D]], with C = -1 / focal length."""
    matrix = np.eye(2)
    for number, lens in enumerate(lenses):
        if number:
            matrix = gap_matrix(lens.z - lenses[number - 1].back_z) @ matrix
        matrix = _matrix(lens.surfaces_in_use(), wavelength_nm) @ matrix
    return matrix


@functools.cache
def objective_focal_length_mm(wavelength_nm: float = DESIGN_WAVELENGTH_NM) -> float:
    """The objective's focal length (mm)."""
    return -1.0 / float(paraxial_matrix(objective_elements(), wavelength_nm)[1, 0])


@functools.cache
def galvo_to_pupil_magnification(wavelength_nm: float = DESIGN_WAVELENGTH_NM) -> float:
    """How much larger the Y galvo is imaged on the objective's pupil by the scan and tube lenses;
    negative, as the image is upside down."""
    tube_lens = paraxial_matrix(tube_lens_elements(), wavelength_nm)
    scan_lens = paraxial_matrix(scan_lens_elements(), wavelength_nm)
    cube = paraxial_matrix([cube_element()], wavelength_nm)
    whole = (
        gap_matrix(TUBE_LENS_TO_PUPIL_MM)
        @ tube_lens
        @ gap_matrix(CUBE_TO_TUBE_LENS_MM)
        @ cube
        @ gap_matrix(SCAN_LENS_TO_CUBE_MM)
        @ scan_lens
        @ gap_matrix(GALVO_TO_RELAY_MM)
    )
    return float(whole[0, 0])
