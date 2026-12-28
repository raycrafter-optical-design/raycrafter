"""A microscope that focuses with a small moving mirror, as elements on the bench (#605).

The light goes in through a polarising cube and a quarter-wave plate to the *remote lens*, which
focuses it on a flat mirror. It comes back through the same lenses, leaves by the cube's side, and
goes on over the scanners, the scan lens and the tube lens to the objective. Moving the mirror by D
moves the focus in the sample, though nothing near the sample moves.

``RemoteFocusSystem`` says what such a microscope is made of, ``build`` makes its elements and
``nominal_shift_mm`` is the focus shift worked out from the focal lengths alone.

**Where things stand.** Each lens stands with its front focal point on the back focal point of the
one before, at the wavelength used. The scanners' middle is the pupil: the place that the objective's
back focal plane is an image of. With a telescope it is also an image of the remote lens's front
focal plane, so a beam keeps its width at the objective while the mirror moves. The light passes the
glass of the cube and the plate on its way, which puts the pupil further off by ``t (1 - 1 / n)``.

**The rule.** ``M n_m f_r = n_s f_s``: M is how many times wider the beam is at the objective than at
the remote lens, f_r and f_s are the focal lengths of the remote lens and the objective (the beam's
radius over the NA) and n_m and n_s are the refractive indices at the mirror and in the sample. Then
each ray makes the same angle at the mirror as in the sample, and the wavefront that moving the mirror
makes is the one the objective needs to focus deeper: no spherical aberration (Botcherby et al. 2007,
doi:10.1364/OL.32.002007).

**Signs.** D is positive towards the remote lens, and the shift is positive away from the objective,
deeper into the sample: the two go together.

This module has no Qt code.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from functools import lru_cache

from raycrafter.core import (
    assemblies,
    fold_mirrors,
    key_planes,
    lens_coating,
    media,
    placement,
    plossl,
    polarisation_plates,
    return_pass,
    scanner_parts,
    scanners,
)
from raycrafter.core.beam_splitter_cube import make_cube
from raycrafter.core.materials import AIR, WATER
from raycrafter.core.state import AnyElement, BeamField, OpticalState, PlacedLens, PlacedMirror
from raycrafter.lenscatalog import vendors
from raycrafter.lenscatalog.scanners import find_scanner

WAVELENGTH_NM = 920.0
OLYMPUS_20X = "OLYMPUS-XLUMPLFLN20XW-US6501603-EMB4"
OLYMPUS_20X_FOCAL_MM = 9.0  # 180 mm / 20
CUBE_MM = 25.4
CUBE_COATING = "Thorlabs B"
PLATE_DIAMETER_MM = 25.4
MIRROR_DIAMETER_MM = 12.7
GAP_MM = 3.0  # between the cube and the plate
PLATE_TO_LENS_MM = 5.0  # with no telescope
CUBE_TO_PUPIL_MM = 20.0  # from the cube's side to the middle of the scanners, with a telescope
LEAST_CUBE_TO_PUPIL_MM = 10.0
SCANNERS_APART_MM = 7.0
X_SCANNER, Y_SCANNER = "CRS 8 kHz", "QS7Y-AG"
SCAN_ANGLE_COUNT = 3
IDEAL_LENS_DIAMETER_MM = 75.0
# The objective's design (a patent's) does not say how it is coated: a usual coating is assumed.
OBJECTIVE_REFLECTANCE_PERCENT = 0.5
LEAST_MIRROR_GAP_MM = 0.05  # between the remote lens and the mirror


@dataclass(frozen=True)
class LensChoice:
    """One lens of the system: a catalogue part, two of them as a Plossl pair, or an ideal lens.

    Attributes
    ----------
    part_number : str
        The catalogue part, "" for an ideal lens.
    focal_length_mm : float
        The focal length: nominal for a part, exact for an ideal lens.
    as_pair : bool
        Two of the part, face to face; ``focal_length_mm`` is that of the pair.
    faces_focus : bool
        True for a part whose catalogued way round has parallel light leaving it (the objective from its
        patent): it is turned round to focus parallel light.

    An ideal lens obeys the sine condition both ways (``sine_lens.FourierLens``), so that two of them
    make a relay with no errors at all, whatever light goes through it.
    """

    part_number: str = ""
    focal_length_mm: float = 0.0
    as_pair: bool = False
    faces_focus: bool = False


OBJECTIVE = LensChoice(OLYMPUS_20X, OLYMPUS_20X_FOCAL_MM, faces_focus=True)


@dataclass(frozen=True)
class RemoteFocusSystem:
    """What a remote focusing microscope is made of.

    Attributes
    ----------
    remote_lens : LensChoice
        The lens in front of the moving mirror.
    telescope : tuple of LensChoice or None
        The lens near the scanners and the one near the remote lens; None for no telescope.
    remote_to_scanners_mm : float
        With no telescope: from the remote lens to the middle of the scanners, as in air.
    scan_lens, tube_lens : LensChoice
        Behind the scanners.
    mirror_medium : str
        What is between the remote lens and the mirror.
    telescope_error_mm : float
        How much too far apart the telescope's two lenses are.
    remote_lens_error_mm : float
        How far the remote lens, with its mirror, is from where it should be; positive away from
        the telescope.
    objective : LensChoice
        The lens in front of the sample.
    sample_medium : str
        What is between them.
    """

    remote_lens: LensChoice
    telescope: tuple[LensChoice, LensChoice] | None
    scan_lens: LensChoice
    tube_lens: LensChoice
    remote_to_scanners_mm: float = 0.0
    mirror_medium: str = AIR
    telescope_error_mm: float = 0.0
    remote_lens_error_mm: float = 0.0
    objective: LensChoice = OBJECTIVE
    sample_medium: str = WATER

    @property
    def magnification(self) -> float:
        """How many times wider the beam is at the objective than at the remote lens, mirror at the
        focus (M)."""
        between = 1.0
        if self.telescope is not None:
            near_scanners, near_remote = self.telescope
            between = near_scanners.focal_length_mm / near_remote.focal_length_mm
        return between * self.scan_magnification

    @property
    def scan_magnification(self) -> float:
        """How many times wider the beam is at the objective than at the scanners."""
        return self.tube_lens.focal_length_mm / self.scan_lens.focal_length_mm

    @property
    def mirror_index(self) -> float:
        """The refractive index at the mirror."""
        return media.medium_index(self.mirror_medium, WAVELENGTH_NM)

    @property
    def rule_ratio(self) -> float:
        """M n_m f_r / (n_s f_s): 1 where the rule is met (module docstring)."""
        remote_mm = self.mirror_index * self.remote_lens.focal_length_mm
        return self.magnification * remote_mm / self.objective_length_mm

    @property
    def objective_length_mm(self) -> float:
        """n_s f_s: the beam's radius at the objective over the sine of its angle in the sample."""
        return self.sample_index * self.objective.focal_length_mm

    @property
    def sample_index(self) -> float:
        """The refractive index of what the focus is in."""
        return media.medium_index(self.sample_medium, WAVELENGTH_NM)

    @property
    def mirror_position(self) -> int:
        """The moving mirror's place among the elements."""
        lenses = [self.remote_lens, *(self.telescope or ())]
        return 2 + sum(2 if lens.as_pair else 1 for lens in lenses)

    @property
    def pupil_offset_mm(self) -> float:
        """How far behind the image of the remote lens's front focal plane the scanners are
        (the paper's x_z): 0 with a telescope."""
        if self.telescope is not None:
            return 0.0
        return self.remote_to_scanners_mm - self.remote_lens.focal_length_mm


def nominal_shift_mm(system: RemoteFocusSystem, mirror_mm: float) -> float:
    """How far the focus moves in the sample (mm, + deeper) by the focal lengths alone, for thin beams
    and no placement errors.

    The mirror moved by D moves the image it makes by 2 D, so the light that comes back through the
    remote lens has the vergence ``V = 2 D / (n_m f_r^2)`` in its front focal plane; ``V / (1 + V x)``
    at the scanners, x further on; that over the square of the magnification at the objective, whose
    focus moves by ``n_s f_s^2`` times it. In a system without water and ``x = 0`` this is Eq. 1 or
    Eq. 2 of Rupprecht et al. 2016, and with ``x`` it is their Eq. 3.
    """
    vergence = 2.0 * mirror_mm / (system.mirror_index * system.remote_lens.focal_length_mm**2)
    if system.telescope is not None:
        near_scanners, near_remote = system.telescope
        vergence *= (near_remote.focal_length_mm / near_scanners.focal_length_mm) ** 2
    spread = 1.0 + vergence * system.pupil_offset_mm
    if spread <= 0.0:
        return -math.inf  # the light comes to a focus in front of the scanners
    at_objective = vergence / spread / system.scan_magnification**2
    return system.sample_index * system.objective.focal_length_mm**2 * at_objective


def mirror_for_shift_mm(system: RemoteFocusSystem, shift_mm: float) -> float:
    """The mirror position whose ``nominal_shift_mm`` is this."""
    at_objective = shift_mm / (system.sample_index * system.objective.focal_length_mm**2)
    at_scanners = at_objective * system.scan_magnification**2
    if at_scanners * system.pupil_offset_mm >= 1.0:
        return math.inf  # further than the focus can go, wherever the mirror is
    vergence = at_scanners / (1.0 - at_scanners * system.pupil_offset_mm)
    if system.telescope is not None:
        near_scanners, near_remote = system.telescope
        vergence *= (near_scanners.focal_length_mm / near_remote.focal_length_mm) ** 2
    return 0.5 * vergence * system.mirror_index * system.remote_lens.focal_length_mm**2


# ------------------------------------------------------------------------------- the lenses


@dataclass(frozen=True)
class _LensUnit:
    """A lens (or pair) with its front at z = 0, and its focal points from there (mm)."""

    elements: tuple[PlacedLens, ...]
    front_focus_mm: float
    back_focus_mm: float

    def at(self, front_z: float, label: str) -> list[PlacedLens]:
        """Copies of its elements with the front at ``front_z``."""
        placed = []
        for number, element in enumerate(self.elements, start=1):
            copied = copy.deepcopy(element)
            copied.z += front_z
            copied.label = label if len(self.elements) == 1 else f"{label} {number}"
            placed.append(copied)
        return placed


@lru_cache(maxsize=256)
def _lens_unit(choice: LensChoice, collimates: bool, medium: str) -> _LensUnit:
    """The lens on a bench of its own, the light parallel in front of it (behind it for one that
    ``collimates``), with ``medium`` behind it. Focal points at the wavelength used."""
    state = OpticalState(fields=[BeamField(diameter_mm=3.0, wavelength_nm=WAVELENGTH_NM)])
    if choice.part_number:
        elements, _name = placement.make_catalogue_elements(
            vendors.load_catalog().find(choice.part_number)
        )
        placement.insert_elements(state, elements)
        if choice.as_pair:
            plossl.make_plossl(state, 0)
        elif collimates != choice.faces_focus:
            assemblies.flip_lens(state, 0)
        for element in state.lenses:
            if lens_coating.coating_problem(element, vendors.load_catalog()) is None:
                element.coating = lens_coating.make_coating(
                    lens_coating.FIXED_REFLECTANCE,
                    reflectance_percent=OBJECTIVE_REFLECTANCE_PERCENT,
                )
    else:
        lens = placement.make_ideal_relay_lens(
            choice.focal_length_mm, 100.0, IDEAL_LENS_DIAMETER_MM
        )
        placement.insert_elements(state, [lens])
    media.set_gap_medium(state, len(state.elements) - 1, medium)
    front, back = key_planes.own_focal_planes(state, 0)
    front_z = state.elements[0].z
    lenses = []
    for element in state.elements:
        assert isinstance(element, PlacedLens)
        element.z -= front_z
        element.assembly_id, element.locked_to_next = None, False
        element.is_stop = element.is_back_aperture = False  # it was the only lens there
        lenses.append(element)
    return _LensUnit(tuple(lenses), front.z_mm - front_z, back.z_mm - front_z)


def mirror_room_mm(system: RemoteFocusSystem) -> float:
    """How far the mirror can go from the remote lens's focus towards it."""
    remote = _lens_unit(system.remote_lens, False, system.mirror_medium)
    return remote.back_focus_mm - remote.elements[-1].back_z - LEAST_MIRROR_GAP_MM


# -------------------------------------------------------------------------------- the bench


def _polarising_parts() -> tuple[PlacedLens, PlacedLens, float]:
    """The cube with its front at z = 0, the plate behind it, and how much further the pupil is for
    their glass (mm). The cube has the shares of a usual polarising one (95 % of the p light straight on,
    99.5 % of the s light out of its side), so a few percent of the light goes elsewhere."""
    cube = make_cube(
        CUBE_MM,
        coating=CUBE_COATING,
        kind="polarising",
        z=0.0,
    )
    plate = polarisation_plates.make_plate(
        "quarter_wave_plate",
        45.0,
        WAVELENGTH_NM,
        diameter_mm=PLATE_DIAMETER_MM,
        coating=CUBE_COATING,
        z=cube.back_z + GAP_MM,
    )
    cube.label, plate.label = "Polarising cube", "Quarter-wave plate"
    further_mm = 0.0
    for glass in (cube, plate):
        index = media.medium_index(glass.surfaces[0].material_after, WAVELENGTH_NM)
        further_mm += (glass.back_z - glass.z) * (1.0 - 1.0 / index)
    return cube, plate, further_mm


def _scanner(part_number: str, z: float, turn_deg: float, before: int, scan_deg: float):
    """One scanner at ``z``, at rest if ``scan_deg`` is 0."""
    (mirror,) = scanner_parts.make_scanner(
        find_scanner(part_number), z, rotation_deg=turn_deg, mirrors_before=before
    )
    mirror.scan = scanners.make_scan(
        {"max_angle_deg": scan_deg, "angle_count": SCAN_ANGLE_COUNT if scan_deg else 1},
        mirror.scan,
    )
    return mirror


def scan_angle_deg(system: RemoteFocusSystem, scan_um: float) -> float:
    """The optical angle of either scanner for the focus to be ``scan_um`` off the axis."""
    at_objective = 1e-3 * scan_um / system.objective.focal_length_mm
    return math.degrees(math.atan(at_objective * system.scan_magnification))


def build(
    system: RemoteFocusSystem, mirror_mm: float = 0.0, scan_um: float = 0.0
) -> tuple[list[AnyElement], float]:
    """The microscope's elements, the cube's front at z = 0, those the light meets on its way back
    included; and how far behind the objective its focus is with the mirror at rest (mm).

    Raises
    ------
    ValueError
        If the lenses do not fit, or the mirror would touch the remote lens.
    """
    cube, plate, further_mm = _polarising_parts()
    front: list[AnyElement] = [cube, plate]
    remote = _lens_unit(system.remote_lens, False, system.mirror_medium)
    if system.telescope is None:
        remote_z = plate.back_z + PLATE_TO_LENS_MM + system.remote_lens_error_mm
        in_air_mm = remote_z - system.remote_lens_error_mm + remote.front_focus_mm
        cube_to_pupil_mm = further_mm - in_air_mm + system.pupil_offset_mm
    else:
        near_scanners = _lens_unit(system.telescope[0], False, AIR)
        near_remote = _lens_unit(system.telescope[1], True, AIR)
        cube_to_pupil_mm = CUBE_TO_PUPIL_MM
        first_z = further_mm - cube_to_pupil_mm - near_scanners.front_focus_mm
        second_z = (
            first_z
            + near_scanners.back_focus_mm
            - near_remote.front_focus_mm
            + system.telescope_error_mm
        )
        # The remote lens keeps its distance from the lens beside it, whatever that one's error.
        remote_z = (
            second_z
            + near_remote.back_focus_mm
            - remote.front_focus_mm
            + system.remote_lens_error_mm
        )
        front += near_scanners.at(first_z, "Relay lens near the scanners")
        front += near_remote.at(second_z, "Relay lens near the remote lens")
    if cube_to_pupil_mm < LEAST_CUBE_TO_PUPIL_MM:
        raise ValueError("There is no room for the scanners behind the cube")
    front += remote.at(remote_z, "Remote lens")
    _check_order(front)
    room_mm = mirror_room_mm(system)
    if mirror_mm > room_mm:
        raise ValueError(
            f"The mirror would touch the remote lens: it can go {room_mm:.2f} mm towards it"
        )
    mirror = fold_mirrors.make_mirror(
        remote_z + remote.back_focus_mm - mirror_mm,
        incidence_deg=0.0,
        diameter_mm=MIRROR_DIAMETER_MM,
    )
    mirror.label = "Moving mirror"
    elements = _with_return_pass([*front, mirror], system.mirror_medium)

    # Behind the cube's side: the pupil, and what follows from it.
    scan_deg = scan_angle_deg(system, scan_um)
    pupil_z = elements[-1].back_z + cube_to_pupil_mm
    half_mm = 0.5 * SCANNERS_APART_MM
    x_scanner = _scanner(X_SCANNER, pupil_z - half_mm, 0.0, 2, scan_deg)
    y_scanner = _scanner(Y_SCANNER, pupil_z + half_mm, 90.0, 3, scan_deg)
    x_scanner.label, y_scanner.label = "X scanner", "Y scanner"
    elements += [x_scanner, y_scanner]
    focus_z = pupil_z
    for choice, collimates, medium, label in (
        (system.scan_lens, False, AIR, "Scan lens"),
        (system.tube_lens, True, AIR, "Tube lens"),
        (system.objective, False, system.sample_medium, "Objective"),
    ):
        unit = _lens_unit(choice, collimates, medium)
        front_z = focus_z - unit.front_focus_mm
        elements += unit.at(front_z, label)
        focus_z = front_z + unit.back_focus_mm
    elements[-1].medium_after = AIR  # the water behind it is put there with the image plane
    _check_order(elements)
    return elements, focus_z - elements[-1].back_z


def _with_return_pass(front: list[AnyElement], mirror_medium: str) -> list[AnyElement]:
    """The elements up to the mirror, and those the light meets again on its way back."""
    state = OpticalState(
        fields=[BeamField(diameter_mm=3.0, wavelength_nm=WAVELENGTH_NM)], elements=front
    )
    state.image_z = front[-1].z + 100.0
    front[-2].medium_after = mirror_medium
    return_pass.send_light_back(state, len(front) - 1, 0)
    return state.elements


def _check_order(elements: list[AnyElement]) -> None:
    """Refuse lenses that would stand in one another."""
    for before, behind in zip(elements, elements[1:]):
        if behind.z < before.back_z - 1e-9 and not (
            isinstance(before, PlacedMirror) or isinstance(behind, PlacedMirror)
        ):
            raise ValueError(f"The {behind.name} would overlap the {before.name}")
