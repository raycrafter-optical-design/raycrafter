"""The polarisation of the light along the central ray, and how much of it goes where (#592).

For one wavelength, ``compute_polarisation`` follows the state of the light from the source through
every wave plate, polariser, beam splitter cube and mirror, in the order it meets them, and says what
the state is behind each and what share of the light is left. ``transmission`` multiplies its total by
that share. Nothing is traced: only the central ray counts, taken to meet each part square on (a
mirror at its own angle), so spots, wavefront, PSF and MTF know nothing of it.

**How the light is described.** A Jones vector ``J = (Jx, Jy)`` for the field
``Re[J exp(i (k z - w t))]``. Unpolarised light is two such vectors, one along x and one along y, each
with half the light; they do not interfere. Every state here is therefore an array of two columns.

**The frame rule.** x and y are the axes of the *unfolded* path, the ones every angle of the bench is
given in. ``fold_path`` has where they are in space: behind a mirror with unit normal n the axes are the
mirror images ``(I - 2 n n^T)`` of those in front. The field an ideal mirror reflects is
``E' = -(I - 2 n n^T) E`` (at a perfect conductor the field along the face is cancelled, and the one
across it doubled). The two are the same reflection, so

    **a mirror leaves (Jx, Jy) as they are**, but for a sign that all the light shares,

whatever its angle: s stays s and p stays p. It follows that

- a return mirror (incidence 0) leaves x and y the same directions in space, and with folds between, each
  met again the other way, x and y are the same directions at a part on both passes
  (``return_pass``): a plate's axis is **the same number** for the light coming back;
- the axes are left-handed behind an odd number of mirrors, and circular light is then read the
  other way round: a mirror turns right-handed light into left-handed light.

A cube's diagonal is such a mirror for the light it turns, and glass for the light it does not.

**What each part does.**

- A wave plate delays the light along its slow axis by ``2 pi N`` (N = 1/2 or 1/4) at its design
  wavelength, and at another by that times design wavelength / wavelength: a zero-order plate, the change of
  its birefringence with wavelength left out. A maker's plate may say more: how many whole waves it has
  too (a multi-order plate), its crystal, whose birefringence is then followed, or the wavelengths
  over which an achromatic one keeps its N (outside them N is used all the same, with a warning).
- A polariser passes all the light along its axis and 1 / extinction ratio of that across it, its
  leak, and absorbs the rest. Its glass and coatings are counted as any window's.
- A cube's diagonal turns a share of p light (the field in the plane of the turn, along the side it
  turns to) and a share of s light (across it), and lets the rest straight on: it loses none, but for a
  maker's cube (``polarisation_parts``), whose shares need not add up to 1.
  A split turns the same share of both.

**What is not known.** A real mirror's or cube's coating delays s against p by an amount its maker rarely
gives. That matters only to light in which s and p keep step: linear light at an angle between
them, circular or elliptical light. So the measure is how much they do (``_s_p_coherence``), which is
0 for unpolarised light, s light and p light.

- A mirror and a split are taken to add no phase, as ideal ones, with a warning if a share of the
  light further on depends on it (else a note).
- Behind a polariser or a polarising cube there is a little of the other polarisation, its leak, with
  a phase that is as little known. The two are taken as
  **not in step** (``_out_of_step``). Whatever a later part passes of light with an unknown phase
  goes up and down with that phase as a cosine, so this gives the middle of what is possible, where
  any one phase would give a number that looks sure and is not.
- How far a share can be from the one given is worked out by trying many phases, one for each
  coating or polariser (``_possible_shares``), and shown beside it wherever it matters (``share_range``).

**Hand.** Right-handed circular light turns clockwise as seen looking back at the source. In
right-handed axes that is J = (1, -i) / sqrt(2). It has no Qt code.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterator
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core.beam_splitter_cube import SIDE_NAMES
from raycrafter.core.fold_path import folds_path
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.materials import CRYSTALS
from raycrafter.core.polarisation_parts import part_of
from raycrafter.core.polarisation_plates import axis_text, is_wave_plate
from raycrafter.core.state import (
    AnyElement,
    BeamSplitterCube,
    CubeKind,
    OpticalState,
    PlacedLens,
    PlacedMirror,
    PolarisationKind,
    PolarisationPlate,
    PolarisationPlateKind,
    SourcePolarisation,
    is_beam_splitter_cube,
    is_polarisation_plate,
)

# Light whose s and p keep step more than this at a coating of unknown phase is warned about: linear
# light about 3 degrees from s or p. (The most it can be is 0.5.)
COHERENCE_LIMIT = 0.05
# An ellipse thinner than this (short axis over long) is called linear, one rounder than 1 minus it
# circular; light polarised less than this is called unpolarised, more than 1 minus it fully so.
SHAPE_TOLERANCE = 0.02
NO_LIGHT = 1e-12  # a share of the light below this is none, and has no polarisation
IN_STEP = 1e-9  # s and p keep step at all, so that a coating's unknown phase is tried
PHASES_TRIED = 4096
SHARE_NAME = "Left by polarisation"  # what every window and report calls the share
KEPT_RESULTS = 64  # of ``compute_polarisation``: several wavelengths, with and without an objective
RANGE_SHOWN = 0.005  # a share that a coating's phase can move by more is shown with its range
RANGE_WARNED = 0.02  # and by more than this at the end of the design, warned about

AXIS_NOTE = (
    "Polarisation is followed along the central ray, taken to meet wave plates, polarisers and cubes "
    "square on; it changes no spot, wavefront or MTF"
)
WAVE_PLATE_NOTE = (
    "Wave plates are taken as zero-order: their retardance goes as design wavelength / wavelength"
)
MAKERS_PLATE_NOTE = (
    "{names}: the retardance at other wavelengths is worked out from the crystal and the number of "
    "whole waves, not measured"
)
ACHROMATIC_NOTE = "{names}: taken to keep its retardance exactly over the maker's wavelengths"
OUTSIDE_ACHROMATIC = (
    "{name} is made for {low:g} to {high:g} nm: its retardance at {wavelength:g} nm is not known, "
    "and is taken as unchanged"
)
OUTSIDE_MAKERS = (
    "{name} is made for {made_for}: how it shares light of {wavelength:g} nm is not known, and the "
    "maker's figures are used all the same"
)
CUBE_NOTE = "A beam splitter cube's diagonal is taken to lose nothing: what it does not let straight on it turns"
MAKERS_CUBE_NOTE = (
    "{names}: the maker's figures are limits or averages, taken as they are; light they do not "
    "account for is taken as lost"
)
MAKERS_SPLIT_NOTE = (
    "{names}: taken to share s and p light alike; the maker allows the two to differ by 10 points "
    "or more"
)
TILTED_PLATE_NOTE = "Tilted plates are taken to pass s and p alike, though they reflect s more"
LEAK_NOTE = (
    "{names}: the phase of the little light of the other polarisation it leaks is unknown, so it is "
    "taken as out of step with the rest, which gives the middle of what is possible"
)
# Of the light reaching a polarising cube where it is set to turn: with less s than this, the light
# is polarised the other way, and the note below says so
S_SHARE_MIN = 0.01
OTHER_WAY_NOTE = (
    "{cube} turns light at {turned:g} deg and lets light at {straight:g} deg straight through: "
    "turn the source or the plate"
)
TYPICAL_CUBE_NOTE = (
    "{names}: Tp 95% and Rs 99.5% are typical of a polarising cube, not a maker's values: put in "
    "those of yours"
)


@dataclass(frozen=True)
class PolarisationState:
    """The state of the light at one place, in the axes across the path there.

    Attributes
    ----------
    degree : float
        How much of it is polarised, 0 (unpolarised) to 1.
    angle_deg : float or None
        The direction of the polarised part's long axis, from +x towards +y, 0 up to 180. None
        where it has none (circular or unpolarised light, or no light).
    axis_ratio : float
        The short axis of its ellipse over the long one: 0 for linear, 1 for circular.
    hand : str
        "right" (clockwise, seen looking back at the source), "left", or "" for linear light.
    text : str
        All of it in a few words, e.g. "linear, 45 deg".
    """

    degree: float
    angle_deg: float | None
    axis_ratio: float
    hand: str
    text: str


@dataclass(frozen=True)
class PolarisationStep:
    """What one part does to the light, along the way the design follows.

    Attributes
    ----------
    element_index : int
    name : str
        The part's name on the bench.
    action : str
        What it does, e.g. "fast axis 45 deg", "turned to +y" or "mirror".
    is_return : bool
        True for a part met again on the way back.
    state : PolarisationState
        The light's state behind it.
    share : float
        Of the light that left the source, the share left behind it. Glass and coating losses are
        not in it (``transmission``).
    share_range : tuple of (float, float)
        The least and the most that share can be, whatever phase the coatings in front add
        (module docstring). Both are ``share`` where it does not depend on one.
    leaves : float or None
        Of a cube: the share that leaves the other way, for which the design has nothing.
    leaves_range : tuple of (float, float) or None
        As ``share_range``.
    leaves_to : str
        Where that is, e.g. "straight on" or "+y".
    leaves_state : PolarisationState or None
        And its state.
    absorbed : float
        The share a polariser absorbs, or a maker's cube loses.
    """

    element_index: int
    name: str
    action: str
    is_return: bool
    state: PolarisationState
    share: float
    share_range: tuple[float, float]
    leaves: float | None = None
    leaves_range: tuple[float, float] | None = None
    leaves_to: str = ""
    leaves_state: PolarisationState | None = None
    absorbed: float = 0.0


@dataclass
class PolarisationResult:
    """The light's polarisation along the design, at one wavelength.

    Attributes
    ----------
    wavelength_nm : float
    source : PolarisationState
        As it leaves the source.
    steps : list of PolarisationStep
        One for each wave plate, polariser, cube and mirror, in the order they are met.
    share : float
        Of the light that left the source, the share at the end of the design, glass and coating
        losses apart. With elements left out (``compute_polarisation``), what the others pass.
    share_range : tuple of (float, float)
        The least and the most it can be, whatever phase the coatings add (module docstring).
    warnings, notes : list of str
        Where a coating's unknown phase matters, and what is assumed.
    """

    wavelength_nm: float
    source: PolarisationState
    steps: list[PolarisationStep] = field(default_factory=list)
    share: float = 1.0
    share_range: tuple[float, float] = (1.0, 1.0)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def final(self) -> PolarisationState:
        """The state at the end of the design."""
        return self.steps[-1].state if self.steps else self.source


# ------------------------------------------------------------------------ the source


def make_source(kind: str, angle_deg: float | None = None) -> SourcePolarisation:
    """The source's polarisation: "unpolarised", "linear" (at ``angle_deg``, 90 if left out),
    "right_circular" or "left_circular".

    Raises
    ------
    ValueError
        If it is none of them, or an angle is given for light that has none.
    """
    try:
        wanted = PolarisationKind(kind.strip().casefold().replace(" ", "_"))
    except ValueError:
        raise ValueError(
            f"{kind!r} is not a polarisation RayCrafter knows: choose from "
            f"{', '.join(PolarisationKind)}"
        ) from None
    if wanted != PolarisationKind.LINEAR:
        if angle_deg is not None:
            raise ValueError("Only linear light has an angle of polarisation")
        return SourcePolarisation(wanted)
    if angle_deg is None:
        return SourcePolarisation(wanted)
    if not math.isfinite(angle_deg):
        raise ValueError("The angle of polarisation needs to be a finite number of degrees")
    return SourcePolarisation(wanted, float(angle_deg) % 180.0)


def set_source(state: OpticalState, kind: str, angle_deg: float | None = None) -> None:
    """Set the polarisation of every field's light (``make_source``)."""
    state.source_polarisation = make_source(kind, angle_deg)


def _source_jones(source: SourcePolarisation, right_handed_axes: bool) -> np.ndarray:
    """The light leaving the source: shape (2, 2), a column for each state that does not
    interfere with the other, together of power 1. ``right_handed_axes`` is False if an odd number
    of mirrors stands in front of the source, where circular light is written the other way round."""
    if source.kind == PolarisationKind.UNPOLARISED:
        return np.eye(2, dtype=complex) * math.sqrt(0.5)
    if source.kind == PolarisationKind.LINEAR:
        vector = np.array(_direction(source.angle_deg), dtype=complex)
    else:
        is_right = source.kind == PolarisationKind.RIGHT_CIRCULAR
        sign = -1.0 if is_right == right_handed_axes else 1.0
        vector = np.array([1.0, sign * 1j]) * math.sqrt(0.5)
    return np.column_stack([vector, np.zeros(2)])


# ------------------------------------------------------------------------- the parts


def _direction(angle_deg: float) -> np.ndarray:
    """The unit vector at an angle from +x towards +y; exact at the quarter turns."""
    quarter_turns = angle_deg / 90.0
    if quarter_turns == round(quarter_turns):
        return np.array([(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(quarter_turns) % 4])
    angle = math.radians(angle_deg)
    return np.array([math.cos(angle), math.sin(angle)])


def _along_and_across(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """The matrices that keep the part of a field along a direction, and the part across it."""
    direction = _direction(angle_deg)
    along = np.outer(direction, direction)
    return along, np.eye(2) - along


def retardance_waves(plate: PolarisationPlate, wavelength_nm: float | np.ndarray):
    """By how many waves a wave plate delays its slow axis at a wavelength (module docstring)."""
    at_design = 0.5 if plate.kind == PolarisationPlateKind.HALF_WAVE else 0.25
    if plate.achromatic_nm is not None:
        return at_design + 0.0 * wavelength_nm
    if plate.waves is not None:
        at_design = plate.waves
    waves = at_design * plate.design_wavelength_nm / wavelength_nm
    if plate.crystal:
        waves = waves * (
            _birefringence(plate.crystal, wavelength_nm)
            / _birefringence(plate.crystal, plate.design_wavelength_nm)
        )
    return waves


def _birefringence(crystal: str, wavelength_nm: float | np.ndarray):
    """The index of a crystal's extraordinary ray less that of its ordinary one."""
    ordinary, extraordinary = CRYSTALS[crystal]
    difference = refractive_index(extraordinary, wavelength_nm) - refractive_index(
        ordinary, wavelength_nm
    )
    return difference if np.ndim(wavelength_nm) else float(difference[0])


def _plate_matrices(plate: PolarisationPlate, wavelengths_nm: np.ndarray) -> np.ndarray:
    """What a wave plate or polariser does to a Jones vector: shape (wavelengths, 2, 2)."""
    along, across = _along_and_across(plate.axis_deg)
    if is_wave_plate(plate):
        delay = np.exp(2j * np.pi * retardance_waves(plate, wavelengths_nm))
    else:
        delay = np.full(wavelengths_nm.shape, math.sqrt(1.0 / plate.extinction_ratio), complex)
    return along + delay[:, None, None] * across


def turned_shares(cube: BeamSplitterCube) -> tuple[float, float]:
    """The shares of p light and of s light a cube's diagonal turns."""
    if cube.kind == CubeKind.SPLIT:
        return cube.turned_share, cube.turned_share
    rest = 1.0 - cube.p_transmitted
    return rest if cube.p_turned is None else cube.p_turned, cube.s_turned


def straight_shares(cube: BeamSplitterCube) -> tuple[float, float]:
    """The shares of p light and of s light it lets straight on: all it does not turn, unless it
    absorbs some."""
    if cube.kind == CubeKind.SPLIT:
        straight = cube.straight_share
        straight = 1.0 - cube.turned_share if straight is None else straight
        return straight, straight
    rest = 1.0 - cube.s_turned
    return cube.p_transmitted, rest if cube.s_transmitted is None else cube.s_transmitted


def _cube_matrices(cube: BeamSplitterCube) -> tuple[np.ndarray, np.ndarray]:
    """What a cube does to the light going the design's way, and to the light leaving the other."""
    p_light, s_light = _along_and_across(cube.turn_deg)
    turned, straight = (
        math.sqrt(p_share) * p_light + math.sqrt(s_share) * s_light
        for p_share, s_share in (turned_shares(cube), straight_shares(cube))
    )
    return (turned, straight) if cube.turns else (straight, turned)


def _delayed(light: np.ndarray, turn_deg: float, phases: np.ndarray) -> np.ndarray:
    """The light behind a coating that delays the field across ``turn_deg`` (s) by a phase, one for
    each of the first axis of ``light``."""
    along, across = _along_and_across(turn_deg)
    return (along + np.exp(1j * phases)[:, None, None] * across) @ light


def _out_of_step(light: np.ndarray, turn_deg: float) -> np.ndarray:
    """The light with its field along ``turn_deg`` and its field across it no longer in step: a
    column for each, of the power it had."""
    along = _direction(turn_deg)
    across = np.array([-along[1], along[0]])
    columns = [
        np.sqrt(np.sum(np.abs(axis @ light) ** 2, axis=-1))[..., None] * axis
        for axis in (along, across)
    ]
    return np.stack(columns, axis=-1).astype(complex)


# ------------------------------------------------------------------- reading the light


def _power(light: np.ndarray) -> np.ndarray:
    """The light's power, shape (wavelengths,)."""
    return np.sum(np.abs(light) ** 2, axis=(-2, -1))


def _s_p_coherence(light: np.ndarray, turn_deg: float) -> float:
    """How much the field along ``turn_deg`` and the field across it keep step: from 0 (only one of
    them, or no fixed phase between them) to 0.5 (all the light, shared equally)."""
    power = float(_power(light))
    if power < NO_LIGHT:
        return 0.0
    along = _direction(turn_deg)
    across = np.array([-along[1], along[0]])
    return float(abs(np.vdot(along @ light, across @ light))) / power


def describe(light: np.ndarray, right_handed_axes: bool = True) -> PolarisationState:
    """The state of the light, from its columns of Jones vectors (shape (2, n)).

    Worked out from its Stokes parameters, which add up over the columns.
    """
    power = float(_power(light))
    if power < NO_LIGHT:
        return PolarisationState(0.0, None, 0.0, "", "no light")
    x_field, y_field = light
    s1 = float(np.sum(np.abs(x_field) ** 2 - np.abs(y_field) ** 2)) / power
    cross = complex(np.sum(np.conj(x_field) * y_field)) / power
    s2, s3 = 2.0 * cross.real, 2.0 * cross.imag  # s3 > 0: J ~ (1, i)
    degree = min(math.sqrt(s1**2 + s2**2 + s3**2), 1.0)
    if degree < SHAPE_TOLERANCE:
        return PolarisationState(degree, None, 0.0, "", "unpolarised")
    axis_ratio = math.tan(0.5 * math.atan2(abs(s3), math.hypot(s1, s2)))
    # (1, i) turns from +x to +y as time goes on: anticlockwise for an eye the light comes to, if
    # the axes are right-handed
    hand = "left" if (s3 > 0.0) == right_handed_axes else "right"
    angle_deg: float | None = 0.5 * math.degrees(math.atan2(s2, s1)) % 180.0
    partly = "" if degree > 1.0 - SHAPE_TOLERANCE else f"{100.0 * degree:.0f}% polarised, "
    if axis_ratio < SHAPE_TOLERANCE:
        text, hand = f"{partly}linear, {_angle_text(angle_deg)}", ""
    elif axis_ratio > 1.0 - SHAPE_TOLERANCE:
        text, angle_deg = f"{partly}circular, {hand}-handed", None
    else:
        text = (
            f"{partly}elliptical, {hand}-handed, long axis {_angle_text(angle_deg)}, "
            f"axes 1 : {axis_ratio:.2f}"
        )
    return PolarisationState(degree, angle_deg, axis_ratio, hand, text)


def _angle_text(angle_deg: float | None) -> str:
    """An angle of polarisation to a tenth of a degree: 179.97 is 0, the same direction."""
    assert angle_deg is not None
    return f"{round(angle_deg, 1) % 180.0:g} deg"


# --------------------------------------------------------------------- along the design


def is_followed(state: OpticalState) -> bool:
    """True if the design has anything to do with polarisation: light that is polarised, a wave
    plate, a polariser or a beam splitter cube. Without one the light is left alone, and every
    result is what it would be without this module."""
    return state.source_polarisation.kind != PolarisationKind.UNPOLARISED or any(
        is_polarisation_plate(element) or is_beam_splitter_cube(element)
        for element in state.elements
    )


def _met(state: OpticalState) -> list[tuple[int, AnyElement]]:
    """The elements the light meets, with their indices: not those in front of the source."""
    return [
        (index, element)
        for index, element in enumerate(state.elements)
        if not _light_starts_behind(state, element)
    ]


def _light_starts_behind(state: OpticalState, element: AnyElement) -> bool:
    """``OpticalState.is_in_front_of_source``, but for a curved mirror right on the source plane, where
    the plane stands when such a mirror is the first element: it turns the beams, so they meet it."""
    on_the_plane = abs(element.z - state.source_z) <= 1e-9
    if isinstance(element, PlacedMirror) and element.is_curved and on_the_plane:
        return False
    return state.is_in_front_of_source(element)


def _axes_are_right_handed_at_source(state: OpticalState) -> bool:
    folds_in_front = sum(
        folds_path(element) for element in state.elements if _light_starts_behind(state, element)
    )
    return folds_in_front % 2 == 0


@dataclass
class _Passage:
    """The light in front of and behind one part, at several wavelengths or phases: arrays of
    shape (number, 2, columns). ``aside`` is what leaves a cube the other way."""

    index: int
    element: AnyElement
    before: np.ndarray
    behind: np.ndarray
    aside: np.ndarray | None = None


# What adds an unknown phase (a coating or a polariser): the part it is in (its first pass), and
# whether it turns the light
Coating = tuple[int, bool]


def _coating(state: OpticalState, index: int, element: AnyElement) -> Coating:
    """Which coating the light meets at a mirror or cube (a polariser counts as one). Going the same
    way through a cube, in and back, it meets the same one, and so the same phase."""
    from raycrafter.core.return_pass import part_index  # it comes to import this through the losses

    return part_index(state, index), folds_path(element)


def _passages(
    state: OpticalState,
    wavelengths_nm: np.ndarray,
    phases: dict[Coating, np.ndarray] | None = None,
) -> Iterator[_Passage]:
    """The light through every mirror, wave plate, polariser and cube, in the order it meets them.

    ``phases`` holds what a coating delays s by (rad), one for each of ``wavelengths_nm``. Without it
    a mirror and a split add none, and what a polariser or polarising cube leaks is out of step
    with the rest.
    """
    source = _source_jones(state.source_polarisation, _axes_are_right_handed_at_source(state))
    light = np.broadcast_to(source, (wavelengths_nm.size, 2, 2))
    for index, element in _met(state):
        passage = _Passage(index, element, light, light)
        if isinstance(element, PlacedMirror):
            turn_deg = element.turn_deg
        elif isinstance(element, PlacedLens) and element.cube is not None:
            turn_deg = element.cube.turn_deg
            along, aside = _cube_matrices(element.cube)
            passage.behind, passage.aside = along @ light, aside @ light
            if phases is None and element.cube.kind == CubeKind.POLARISING:
                passage.behind = _out_of_step(passage.behind, turn_deg)
                passage.aside = _out_of_step(passage.aside, turn_deg)
        elif isinstance(element, PlacedLens) and element.polarisation is not None:
            plate = element.polarisation
            turn_deg = plate.axis_deg  # its leak is the field across this
            passage.behind = _plate_matrices(plate, wavelengths_nm) @ light
            if phases is None and not is_wave_plate(plate):
                passage.behind = _out_of_step(passage.behind, turn_deg)
        else:
            continue
        delay = None if phases is None else phases.get(_coating(state, index, element))
        if delay is not None:
            passage.behind = _delayed(passage.behind, turn_deg, delay)
        light = passage.behind
        yield passage


def share_spectrum(
    state: OpticalState, wavelengths_nm: np.ndarray, leave_out: Collection[int] = ()
) -> np.ndarray:
    """``PolarisationResult.share`` at each of many wavelengths (nm)."""
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    share = np.ones(wavelengths_nm.shape)
    for passage in _passages(state, wavelengths_nm):
        share = _share_behind(share, passage, leave_out)
    return share


def share_at(
    state: OpticalState, wavelength_nm: float, element_index: int | None, behind: bool = False
) -> float:
    """The share of the light that polarisers and beam splitter cubes leave at a plane (0 to 1).

    Parameters
    ----------
    state : OpticalState
        The bench.
    wavelength_nm : float
        The light's wavelength.
    element_index : int or None
        The element the plane is a surface of, or None for the end of the design.
    behind : bool
        The light behind that element, not in front of it.
    """
    share = 1.0
    for step in compute_polarisation(state, wavelength_nm).steps:
        if element_index is not None and (
            step.element_index > element_index
            or (step.element_index == element_index and not behind)
        ):
            break
        share = step.share
    return share


def jones_at_the_end(state: OpticalState, wavelength_nm: float) -> np.ndarray:
    """The light at the end of the design, as a Jones vector in each of two columns that do not
    interfere (module docstring), together of power 1: shape (2, 2). As the source's where the
    design leaves no light."""
    light = _source_jones(state.source_polarisation, _axes_are_right_handed_at_source(state))
    for passage in _passages(state, np.array([wavelength_nm])):
        light = passage.behind[0]
    power = float(_power(light))
    return light / math.sqrt(power) if power > NO_LIGHT else np.eye(2) * math.sqrt(0.5)


def _share_behind(share: np.ndarray, passage: _Passage, leave_out: Collection[int]) -> np.ndarray:
    """The share of the light left behind a part, from the share in front of it. What a part that
    is left out loses is not counted. 0 where there is no light."""
    if passage.index in leave_out or isinstance(passage.element, PlacedMirror):
        return share
    power = _power(passage.before)
    passed = _power(passage.behind) / np.maximum(power, NO_LIGHT)
    return share * np.where(power > NO_LIGHT, passed, 0.0)


def _possible_shares(
    state: OpticalState,
    wavelength_nm: float,
    coatings: Collection[Coating],
    leave_out: Collection[int],
) -> tuple[list[tuple[np.ndarray, np.ndarray | None]], np.ndarray]:
    """The shares behind each part (and leaving a cube there), and the one at the end, for many sets
    of phases of ``coatings``, chosen at random but the same every time."""
    generator = np.random.default_rng(592)
    phases = {each: generator.uniform(0.0, 2.0 * np.pi, PHASES_TRIED) for each in coatings}
    share = np.ones(PHASES_TRIED)
    behind = []
    for passage in _passages(state, np.full(PHASES_TRIED, wavelength_nm), phases):
        share = _share_behind(share, passage, leave_out)
        aside = None if passage.aside is None else _power(passage.aside)
        behind.append((_power(passage.behind), aside))
    return behind, share


def _range(share: float, possible: np.ndarray) -> tuple[float, float]:
    return min(share, float(possible.min())), max(share, float(possible.max()))


def what_polarisation_needs(state: OpticalState) -> tuple:
    """All that ``compute_polarisation`` depends on but the wavelength, to tell whether it has
    changed: the source's light, and what each part is and does to it. Places along z are not in it."""
    parts: list[tuple] = []
    for index, element in enumerate(state.elements):
        does: object = None
        if isinstance(element, PlacedMirror):
            does = (element.incidence_deg, element.turn_deg)
        elif isinstance(element, PlacedLens):
            does = element.polarisation or element.cube or (element.is_tilted or None)
        if does is not None:
            parts.append((index, element.name, _light_starts_behind(state, element), does))
    returned = _return_indices(state)
    return (
        state.source_polarisation,
        _axes_are_right_handed_at_source(state),
        returned.start,
        returned.stop,
        len(state.elements),
        tuple(parts),
    )


_kept: OrderedDict[tuple, PolarisationResult] = OrderedDict()
_kept_lock = threading.Lock()


def compute_polarisation(
    state: OpticalState, wavelength_nm: float | None = None, leave_out: Collection[int] = ()
) -> PolarisationResult:
    """Follow the light's polarisation along the design at one wavelength (``_followed``).

    The last results are kept, as the window asks for the same one in several places at every
    step of a plate being turned, and at every step of a drag, which does not change it: do
    not alter what is returned.

    Parameters
    ----------
    state : OpticalState
        The bench.
    wavelength_nm : float, optional
        By default the selected field's.
    leave_out : collection of int, optional
        Elements whose losses are not in ``PolarisationResult.share`` (``transmission``). They
        still change the light, and are listed.
    """
    wavelength_nm = state.selected_field.wavelength_nm if wavelength_nm is None else wavelength_nm
    key = (what_polarisation_needs(state), float(wavelength_nm), frozenset(leave_out))
    with _kept_lock:
        if key in _kept:
            _kept.move_to_end(key)
            return _kept[key]
    result = _followed(state, wavelength_nm, leave_out)
    with _kept_lock:
        _kept[key] = result
        while len(_kept) > KEPT_RESULTS:
            _kept.popitem(last=False)
    return result


def _followed(
    state: OpticalState, wavelength_nm: float, leave_out: Collection[int]
) -> PolarisationResult:
    """``compute_polarisation``, worked out."""
    right_handed = _axes_are_right_handed_at_source(state)
    source = _source_jones(state.source_polarisation, right_handed)
    result = PolarisationResult(wavelength_nm, describe(source, right_handed))
    returned = _return_indices(state)
    leaky: list[str] = []
    mixed: dict[int, str] = {}  # what to say of light that is neither s nor p, by step
    other_way: list[str] = []  # the notes of cubes the light is polarised the wrong way for
    cube_count = sum(map(is_beam_splitter_cube, state.elements)) - sum(
        is_beam_splitter_cube(state.elements[index]) for index in returned
    )
    unknown: dict[Coating, str] = {}  # the coatings whose phase the light behind them has, by name
    share = np.ones(1)
    for passage in _passages(state, np.array([wavelength_nm])):
        index, element = passage.index, passage.element
        before, behind = passage.before[0], passage.behind[0]
        name = f"{element.name}, on the way back" if index in returned else element.name
        arriving = describe(before, right_handed)
        share = _share_behind(share, passage, leave_out)
        step = PolarisationStep(
            element_index=index,
            name=element.name,
            action="mirror",
            is_return=index in returned,
            state=arriving,
            share=float(_power(behind)),
            share_range=(0.0, 0.0),  # set at the end
        )
        if isinstance(element, PlacedMirror):
            right_handed = not right_handed
            if _delays_s(element):
                if text := _mixed_text(before, arriving, element.turn_deg, f"{name} turns"):
                    mixed[len(result.steps)] = text
                if _s_p_coherence(before, element.turn_deg) > IN_STEP:
                    unknown[_coating(state, index, element)] = element.name
        elif isinstance(element, PlacedLens) and element.polarisation is not None:
            plate = element.polarisation
            action = axis_text(plate)
            if not is_wave_plate(plate):
                _warn_outside_makers(result, element, wavelength_nm)
            if is_wave_plate(plate):
                action += f", {retardance_waves(plate, wavelength_nm):.4g} waves"
                made_for = plate.achromatic_nm
                if made_for is not None and not made_for[0] <= wavelength_nm <= made_for[1]:
                    result.warnings.append(
                        OUTSIDE_ACHROMATIC.format(
                            name=element.name,
                            low=made_for[0],
                            high=made_for[1],
                            wavelength=wavelength_nm,
                        )
                    )
            absorbed = max(float(_power(before) - _power(behind)), 0.0)
            step = replace(step, action=action, absorbed=absorbed)
            if not is_wave_plate(plate):
                passed = _plate_matrices(plate, np.array([wavelength_nm]))[0] @ before
                in_step = _s_p_coherence(passed, plate.axis_deg)
                if in_step > IN_STEP:
                    unknown[_coating(state, index, element)] = element.name
                if 2.0 * in_step > RANGE_SHOWN:
                    leaky.append(element.name)
        elif isinstance(element, PlacedLens) and element.cube is not None:
            cube = element.cube
            assert passage.aside is not None  # as at every cube
            _warn_outside_makers(result, element, wavelength_nm)
            side = SIDE_NAMES[cube.turn_deg]
            step = replace(
                step,
                action=f"turned to {side}" if cube.turns else "straight on",
                absorbed=max(
                    float(_power(before) - _power(behind) - _power(passage.aside[0])), 0.0
                ),
                leaves=float(_power(passage.aside[0])),
                leaves_to="straight on" if cube.turns else side,
                # Turned light is reflected once, the other light not at all
                leaves_state=describe(
                    passage.aside[0], right_handed if cube.turns else not right_handed
                ),
            )
            if cube.turns:
                right_handed = not right_handed
            if cube.turns and cube.kind == CubeKind.POLARISING and _has_no_s(before, cube):
                which = "This cube" if cube_count == 1 else element.name
                other_way.append(_other_way_note(which, cube))
            in_step = _s_p_coherence(_cube_matrices(cube)[0] @ before, cube.turn_deg)
            if in_step > IN_STEP:
                unknown[_coating(state, index, element)] = element.name
            if cube.kind == CubeKind.SPLIT:
                if text := _mixed_text(before, arriving, cube.turn_deg, f"{name} splits"):
                    mixed[len(result.steps)] = text
            elif 2.0 * in_step > RANGE_SHOWN:  # the most a later part can make of it
                leaky.append(element.name)
        result.steps.append(replace(step, state=describe(behind, right_handed)))
    result.share = float(share[0])
    _find_ranges(state, result, unknown, leave_out)
    # A warning only where a share further on depends on that phase; else it changes nothing here
    # but the words for the polarisation behind it, and is a note
    warned = [text for number, text in mixed.items() if _matters_behind(result, number)]
    harmless = [text for text in mixed.values() if text not in warned]
    result.warnings[:0] = warned
    result.notes = list(dict.fromkeys(other_way)) + harmless + _notes(state, leaky)
    return result


def _find_ranges(
    state: OpticalState,
    result: PolarisationResult,
    unknown: dict[Coating, str],
    leave_out: Collection[int],
) -> None:
    """Fill in how far the shares can be from those given, and warn if the last can be far."""
    result.share_range = (result.share, result.share)
    result.steps = [
        replace(
            step,
            share_range=(step.share, step.share),
            leaves_range=None if step.leaves is None else (step.leaves, step.leaves),
        )
        for step in result.steps
    ]
    if not unknown:
        return
    coatings = _coatings_from_first_of(state, unknown)
    behind, at_the_end = _possible_shares(state, result.wavelength_nm, coatings, leave_out)
    result.share_range = _range(result.share, at_the_end)
    result.steps = [
        replace(
            step,
            share_range=_range(step.share, share),
            leaves_range=None
            if step.leaves is None or aside is None
            else _range(step.leaves, aside),
        )
        for step, (share, aside) in zip(result.steps, behind, strict=True)
    ]
    low, high = result.share_range
    if high - low > RANGE_WARNED:
        names = ", ".join(dict.fromkeys(unknown.values()))
        result.warnings.append(
            f"At {result.wavelength_nm:g} nm the light left at the end is uncertain, "
            f"about {share_percent(low)} to {share_percent(high)}: it depends on the phase that "
            f"{names} adds between two directions of polarisation, which is unknown"
        )


def _delays_s(mirror: PlacedMirror) -> bool:
    """True for a mirror that the light meets at an angle: head-on, on a flat or a curved one, no
    direction across the light differs from another, so there is no s and p to delay."""
    return mirror.incidence_deg != 0.0


def _coatings_from_first_of(state: OpticalState, unknown: Collection[Coating]) -> list[Coating]:
    """The first of these coatings and every one behind it. Light out of step behind the first stands
    for light in step by an unknown amount, to which the phase of any later one can matter."""
    coatings: list[Coating] = []
    for index, element in _met(state):
        if isinstance(element, PlacedMirror):
            adds_phase = _delays_s(element)
        else:
            plate = element.polarisation if isinstance(element, PlacedLens) else None
            adds_phase = is_beam_splitter_cube(element) or (
                plate is not None and not is_wave_plate(plate)
            )
        coating = _coating(state, index, element)
        if adds_phase and (coatings or coating in unknown) and coating not in coatings:
            coatings.append(coating)
    return coatings


def compute_all_wavelengths(state: OpticalState) -> list[PolarisationResult]:
    """``compute_polarisation`` at each wavelength of the fields, the selected field's first."""
    wavelengths_nm = [state.selected_field.wavelength_nm]
    wavelengths_nm += sorted(light.wavelength_nm for light in state.fields)
    return [compute_polarisation(state, each) for each in dict.fromkeys(wavelengths_nm)]


def polarisation_warnings(state: OpticalState) -> list[str]:
    """The warnings of every wavelength, each once; none for a design with nothing polarised."""
    if not is_followed(state):
        return []
    results = compute_all_wavelengths(state)
    return list(dict.fromkeys(warning for each in results for warning in each.warnings))


def _return_indices(state: OpticalState) -> range:
    """The indices of the elements met again on the way back (none without a return pass)."""
    from raycrafter.core.return_pass import layout  # it comes to import this through the losses

    places = layout(state)
    return range(0) if places is None else range(places.mirror + 1, places.last + 1)


def _mixed_text(
    light: np.ndarray, arriving: PolarisationState, turn_deg: float, what_happens: str
) -> str:
    """What to say of light at a coating of unknown phase that is neither s, p nor unpolarised;
    "" for other light."""
    if _s_p_coherence(light, turn_deg) <= COHERENCE_LIMIT:
        return ""
    return (
        f"{what_happens} light that is neither s nor p ({arriving.text}). The phase its "
        "coating adds is unknown and taken as none, so the polarisation behind it may differ"
    )


def _matters_behind(result: PolarisationResult, number: int) -> bool:
    """True if a share behind step ``number`` can be another than the one given, by the phase of a
    coating."""
    limits = [result.share_range]
    for step in result.steps[number + 1 :]:
        limits += [step.share_range] + ([step.leaves_range] if step.leaves_range else [])
    return any(high - low > RANGE_SHOWN for low, high in limits)


def _has_no_s(light: np.ndarray, cube: BeamSplitterCube) -> bool:
    """True if there is light, and hardly any of it is s at this cube (``S_SHARE_MIN``): the light
    its diagonal turns. Not the share it turns, which counts the p it leaks (5% with a Tp of 95%)."""
    power = float(_power(light))
    s_light = _along_and_across(cube.turn_deg)[1] @ light
    return power > NO_LIGHT and float(_power(s_light)) < S_SHARE_MIN * power


def _other_way_note(which: str, cube: BeamSplitterCube) -> str:
    """Which angle of linear light a polarising cube turns (s: across the side it turns to), and
    which it lets straight through (p: along it)."""
    straight = cube.turn_deg % 180.0
    return OTHER_WAY_NOTE.format(cube=which, turned=(straight + 90.0) % 180.0, straight=straight)


def _notes(state: OpticalState, leaky: list[str]) -> list[str]:
    """What is assumed about the parts this design has."""
    notes = [AXIS_NOTE]
    waves = [
        (lens.name, lens.polarisation)
        for lens in state.lenses
        if lens.polarisation is not None and is_wave_plate(lens.polarisation)
    ]
    if any(not plate.crystal and plate.achromatic_nm is None for _, plate in waves):
        notes.append(WAVE_PLATE_NOTE)
    for note, names in (
        (MAKERS_PLATE_NOTE, [name for name, plate in waves if plate.crystal]),
        (ACHROMATIC_NOTE, [name for name, plate in waves if plate.achromatic_nm is not None]),
    ):
        if names:
            notes.append(note.format(names=", ".join(dict.fromkeys(names))))
    cubes = [(lens.name, lens.cube) for lens in state.lenses if lens.cube is not None]
    if any(not cube.has_makers_shares for _, cube in cubes):
        notes.append(CUBE_NOTE)
    if makers := [name for name, cube in cubes if cube.has_makers_shares]:
        notes.append(MAKERS_CUBE_NOTE.format(names=", ".join(dict.fromkeys(makers))))
    if splits := [name for name, cube in cubes if cube.straight_share is not None]:
        notes.append(MAKERS_SPLIT_NOTE.format(names=", ".join(dict.fromkeys(splits))))
    if leaky:
        notes.append(LEAK_NOTE.format(names=", ".join(dict.fromkeys(leaky))))
    typical = [element.name for element in state.elements if _has_typical_shares(element)]
    if typical:
        notes.append(TYPICAL_CUBE_NOTE.format(names=", ".join(dict.fromkeys(typical))))
    if any(isinstance(element, PlacedLens) and element.is_tilted for element in state.elements):
        notes.append(TILTED_PLATE_NOTE)
    return notes


def _warn_outside_makers(
    result: PolarisationResult, lens: PlacedLens, wavelength_nm: float
) -> None:
    """Warn, once, if a catalogue polariser or cube is met by light it is not made for."""
    part = part_of(lens)
    if part is None or part.suits(wavelength_nm):
        return
    low, high = part.wavelengths_nm
    warning = OUTSIDE_MAKERS.format(
        name=lens.name,
        made_for=f"{low:g} nm" if low == high else f"{low:g} to {high:g} nm",
        wavelength=wavelength_nm,
    )
    if warning not in result.warnings:
        result.warnings.append(warning)


def _has_typical_shares(element: AnyElement) -> bool:
    """True for a polarising cube with the shares a new one has."""
    cube = element.cube if isinstance(element, PlacedLens) else None
    return (
        cube is not None
        and not cube.has_makers_shares  # else its maker's
        and cube.kind == CubeKind.POLARISING
        and (cube.p_transmitted, cube.s_turned)
        == (BeamSplitterCube.p_transmitted, BeamSplitterCube.s_turned)
    )


# ----------------------------------------------------------------------------- in words


def percent_of(share: float) -> float:
    """A share of the light in percent, without the last digits' noise: the same share worked out
    two ways is then rounded the same way for display (47.75 is 47.749999999999996 one way)."""
    return round(100.0 * share, 9)


def share_percent(share: float) -> str:
    """A share of the light in percent. A share too small to see is not called zero."""
    if NO_LIGHT < share < 5e-4:
        return "< 0.05%"
    return f"{percent_of(share):.1f}%"


def share_words(share: float, limits: tuple[float, float]) -> str:
    """A share in percent, with the least and most it can be where they are apart, e.g.
    "25.0% (21.7 to 28.2%)"."""
    low, high = limits
    if high - low <= RANGE_SHOWN:
        return share_percent(share)
    return f"{share_percent(share)} ({percent_of(low):.1f} to {percent_of(high):.1f}%)"


def step_name(step: PolarisationStep) -> str:
    """The part a step stands for, as tables list it."""
    return f"Back: {step.name}" if step.is_return else step.name


def leaving_text(step: PolarisationStep) -> str:
    """What leaves a cube the other way, e.g. "2.5% to +y"; "" for any other part."""
    if step.leaves is None or step.leaves_range is None:
        return ""
    where = step.leaves_to if step.leaves_to == "straight on" else f"to {step.leaves_to}"
    return f"{share_words(step.leaves, step.leaves_range)} {where}"
