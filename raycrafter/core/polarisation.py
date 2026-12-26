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
  its birefringence with wavelength left out.
- A polariser passes all the light along its axis and 1 / extinction ratio of that across it (as the
  square roots, in step), and absorbs the rest. Its glass and coatings are counted as any window's.
- A cube's diagonal turns a share of p light (the field in the plane of the turn, along the side it
  turns to) and a share of s light (across it), and lets the rest straight on: it loses none.
  A split turns the same share of both.

**What is not known, and warned about.** A real mirror's or cube's coating delays s against p by an amount
its maker rarely gives; it is taken as none. That matters only to light in which s and p keep
step: linear light at an angle between them, circular or elliptical light. So the measure is how much
they do (``_s_p_coherence``), which is 0 for unpolarised light, s light and p light.

**Hand.** Right-handed circular light turns clockwise as seen looking back at the source. In
right-handed axes that is J = (1, -i) / sqrt(2). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field

import numpy as np

from raycrafter.core.beam_splitter_cube import SIDE_NAMES
from raycrafter.core.fold_path import folds_path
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

AXIS_NOTE = (
    "Polarisation is followed along the central ray, taken to meet wave plates, polarisers and cubes "
    "square on; it changes no spot, wavefront or MTF"
)
WAVE_PLATE_NOTE = (
    "Wave plates are taken as zero-order: their retardance goes as design wavelength / wavelength"
)
CUBE_NOTE = "A beam splitter cube's diagonal is taken to lose nothing: what it does not let straight on it turns"
TILTED_PLATE_NOTE = "Tilted plates are taken to pass s and p alike, though they reflect s more"
LEAK_NOTE = (
    "{names}: the little light of the other polarisation it leaks is taken to be in step with "
    "the rest, as its coating's phase is unknown: the state shown behind it depends on that, and "
    "so, a little, does what later wave plates, polarisers and cubes pass"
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
    leaves : float or None
        Of a cube: the share that leaves the other way, for which the design has nothing.
    leaves_to : str
        Where that is, e.g. "straight on" or "+y".
    leaves_state : PolarisationState or None
        And its state.
    absorbed : float
        The share a polariser absorbs.
    """

    element_index: int
    name: str
    action: str
    is_return: bool
    state: PolarisationState
    share: float
    leaves: float | None = None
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
    warnings, notes : list of str
        Where a coating's unknown phase matters, and what is assumed.
    """

    wavelength_nm: float
    source: PolarisationState
    steps: list[PolarisationStep] = field(default_factory=list)
    share: float = 1.0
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
    return at_design * plate.design_wavelength_nm / wavelength_nm


def _plate_matrices(plate: PolarisationPlate, wavelengths_nm: np.ndarray) -> np.ndarray:
    """What a wave plate or polariser does to a Jones vector: shape (wavelengths, 2, 2)."""
    along, across = _along_and_across(plate.axis_deg)
    if is_wave_plate(plate):
        delay = np.exp(2j * np.pi * retardance_waves(plate, wavelengths_nm))
    else:
        delay = np.full(wavelengths_nm.shape, math.sqrt(1.0 / plate.extinction_ratio), complex)
    return along + delay[:, None, None] * across


def turned_shares(cube: BeamSplitterCube) -> tuple[float, float]:
    """The shares of p light and of s light a cube's diagonal turns; the rest goes straight on."""
    if cube.kind == CubeKind.SPLIT:
        return cube.turned_share, cube.turned_share
    return 1.0 - cube.p_transmitted, cube.s_turned


def _cube_matrices(cube: BeamSplitterCube) -> tuple[np.ndarray, np.ndarray]:
    """What a cube does to the light going the design's way, and to the light leaving the other."""
    p_light, s_light = _along_and_across(cube.turn_deg)
    p_share, s_share = turned_shares(cube)
    turned = math.sqrt(p_share) * p_light + math.sqrt(s_share) * s_light
    straight = math.sqrt(1.0 - p_share) * p_light + math.sqrt(1.0 - s_share) * s_light
    return (turned, straight) if cube.turns else (straight, turned)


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
    partly = "" if degree > 1.0 - SHAPE_TOLERANCE else f"{100.0 * degree:.0f}% "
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
        if not state.is_in_front_of_source(element)
    ]


def _axes_are_right_handed_at_source(state: OpticalState) -> bool:
    folds_in_front = sum(
        folds_path(element) for element in state.elements if state.is_in_front_of_source(element)
    )
    return folds_in_front % 2 == 0


def share_spectrum(
    state: OpticalState, wavelengths_nm: np.ndarray, leave_out: Collection[int] = ()
) -> np.ndarray:
    """``PolarisationResult.share`` at each of many wavelengths (nm)."""
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    source = _source_jones(state.source_polarisation, _axes_are_right_handed_at_source(state))
    light = np.broadcast_to(source, (wavelengths_nm.size, 2, 2))
    share = np.ones(wavelengths_nm.shape)
    for index, element in _met(state):
        if not isinstance(element, PlacedLens):
            continue
        if element.polarisation is not None:
            passed = _plate_matrices(element.polarisation, wavelengths_nm) @ light
        elif element.cube is not None:
            passed = _cube_matrices(element.cube)[0] @ light
        else:
            continue
        if index not in leave_out:
            share = share * _passed_share(light, passed)
        light = passed
    return share


def _passed_share(before: np.ndarray, behind: np.ndarray) -> np.ndarray:
    """The share of the light in front of a part that is left behind it; 0 where there is none."""
    power = _power(before)
    return np.where(power > NO_LIGHT, _power(behind) / np.maximum(power, NO_LIGHT), 0.0)


def compute_polarisation(
    state: OpticalState, wavelength_nm: float | None = None, leave_out: Collection[int] = ()
) -> PolarisationResult:
    """Follow the light's polarisation along the design at one wavelength.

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
    right_handed = _axes_are_right_handed_at_source(state)
    light = _source_jones(state.source_polarisation, right_handed)
    result = PolarisationResult(wavelength_nm, describe(light, right_handed))
    result.share = float(share_spectrum(state, np.array([wavelength_nm]), leave_out)[0])
    returned = _return_indices(state)
    leaky: list[str] = []
    for index, element in _met(state):
        name = f"{element.name}, on the way back" if index in returned else element.name
        arriving = describe(light, right_handed)
        leaves = leaves_state = None
        leaves_to, absorbed = "", 0.0
        before = light
        if isinstance(element, PlacedMirror):
            right_handed = not right_handed
            action = "mirror"
            if not element.is_normal_incidence:
                _warn_if_mixed(result, light, arriving, element.turn_deg, f"{name} turns")
        elif isinstance(element, PlacedLens) and element.polarisation is not None:
            plate = element.polarisation
            light = _plate_matrices(plate, np.array([wavelength_nm]))[0] @ light
            action = axis_text(plate)
            if is_wave_plate(plate):
                action += f", {retardance_waves(plate, wavelength_nm):.3g} waves"
            absorbed = max(float(_power(before) - _power(light)), 0.0)
        elif isinstance(element, PlacedLens) and element.cube is not None:
            cube = element.cube
            along, aside = _cube_matrices(cube)
            light, other = along @ before, aside @ before
            side = SIDE_NAMES[cube.turn_deg]
            action = f"turned to {side}" if cube.turns else "straight on"
            leaves, leaves_to = float(_power(other)), "straight on" if cube.turns else side
            # Turned light is reflected once, the other light not at all
            leaves_state = describe(other, right_handed if cube.turns else not right_handed)
            if cube.turns:
                right_handed = not right_handed
            if cube.kind == CubeKind.SPLIT:
                _warn_if_mixed(result, before, arriving, cube.turn_deg, f"{name} splits")
            elif _s_p_coherence(light, cube.turn_deg) > COHERENCE_LIMIT:
                leaky.append(name)
        else:
            continue
        result.steps.append(
            PolarisationStep(
                element_index=index,
                name=element.name,
                action=action,
                is_return=index in returned,
                state=describe(light, right_handed),
                share=float(_power(light)),
                leaves=leaves,
                leaves_to=leaves_to,
                leaves_state=leaves_state,
                absorbed=absorbed,
            )
        )
    result.notes = _notes(state, leaky)
    return result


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


def _warn_if_mixed(
    result: PolarisationResult,
    light: np.ndarray,
    arriving: PolarisationState,
    turn_deg: float,
    what_happens: str,
) -> None:
    """Warn if the light at a coating of unknown phase is neither s, p nor unpolarised."""
    if _s_p_coherence(light, turn_deg) > COHERENCE_LIMIT:
        result.warnings.append(
            f"{what_happens} light that is neither s nor p ({arriving.text}). The phase its "
            "coating adds is unknown and taken as none, so the polarisation behind it, and the "
            "shares at polarising parts there, may differ"
        )


def _notes(state: OpticalState, leaky: list[str]) -> list[str]:
    """What is assumed about the parts this design has."""
    notes = [AXIS_NOTE]
    plates = [lens.polarisation for lens in state.lenses if lens.polarisation is not None]
    if any(is_wave_plate(plate) for plate in plates):
        notes.append(WAVE_PLATE_NOTE)
    if any(is_beam_splitter_cube(element) for element in state.elements):
        notes.append(CUBE_NOTE)
    if leaky:
        notes.append(LEAK_NOTE.format(names=", ".join(dict.fromkeys(leaky))))
    if any(isinstance(element, PlacedLens) and element.is_tilted for element in state.elements):
        notes.append(TILTED_PLATE_NOTE)
    return notes


def step_name(step: PolarisationStep) -> str:
    """The part a step stands for, as tables list it."""
    return f"Back: {step.name}" if step.is_return else step.name


def leaving_text(step: PolarisationStep) -> str:
    """What leaves a cube the other way, e.g. "2.5% to +y"; "" for any other part."""
    if step.leaves is None:
        return ""
    where = step.leaves_to if step.leaves_to == "straight on" else f"to {step.leaves_to}"
    return f"{100.0 * step.leaves:.1f}% {where}"
