"""An independent calculation of the light's polarisation along a bench as it stands in space (#592).

Nothing here is unfolded and nothing of ``raycrafter.core`` is used. A bench is a list of parts. Each has its
directions in space (a plate's axis, a mirror's or diagonal's normal) worked out **once**, as the
light first comes to it; when the light comes back it meets those same directions. The field is a
vector of three numbers, and every part a 3 x 3 matrix made from them and from the light's direction:

- an ideal mirror with normal n reflects ``-(I - 2 n n^T) E`` (a perfect conductor);
- a wave plate delays the field across its fast axis;
- a polariser weakens the field across its axis, and that leak's phase is not known, as at a cube;
- a cube's diagonal passes or reflects the field in the plane of incidence (p) and across it (s) by
  the square roots of their shares, a reflection as an ideal mirror's. Its coating's phase is not
  known, so behind it p and s are states of their own, which do not interfere. Given ``phases``, they
  stay in step but for those.

Whether light is right-handed is read from the field at two moments, not from a sign convention.
``random_parts`` makes a bench and ``build`` puts it on a RayCrafter bench.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from raycrafter.control.tools import DesignTools
from tests.return_pass_benches import tools_for_empty_bench

DESIGN_NM = 600.0
SIDES_DEG = (0.0, 90.0, 180.0, 270.0)


@dataclass
class Part:
    """A plate, a fold mirror or a cube: what the user gives, and its directions in space."""

    kind: str  # "half_wave_plate", "quarter_wave_plate", "linear_polariser", "fold" or "cube"
    angle_deg: float  # of the axis, the turn, or the side the turned light leaves by
    incidence_deg: float = 45.0
    extinction_ratio: float = 1000.0
    turns: bool = False
    turns_back: bool = False
    p_transmitted: float = 1.0
    s_turned: float = 1.0
    phases: tuple[float, float] | None = (
        None  # of s against p: passed (a polariser too), turned (a fold too)
    )
    # Worked out when the light first comes to it
    direction: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class Light:
    """The light at one place in space: its direction, its field (3 numbers for each state that does
    not interfere with the others) and the axes angles are given in there."""

    along: np.ndarray
    fields: np.ndarray  # (3, states)
    x: np.ndarray
    y: np.ndarray

    @property
    def power(self) -> float:
        return float(np.sum(np.abs(self.fields) ** 2))

    def at_angle(self, angle_deg: float) -> np.ndarray:
        """The direction in space at an angle from x towards y."""
        angle = math.radians(angle_deg)
        return math.cos(angle) * self.x + math.sin(angle) * self.y


@dataclass
class Outcome:
    """What an independent run found: the light left behind each part, and what left at the cubes."""

    shares: list[float] = field(default_factory=list)
    leaving: list[Light] = field(default_factory=list)
    light: Light | None = None


def source_light(kind: str, angle_deg: float = 90.0) -> Light:
    """The light of the source, travelling along +z, of power 1."""
    x, y, z = np.eye(3)
    light = Light(z, np.zeros((3, 2), complex), x, y)
    if kind == "unpolarised":  # any two directions at right angles do
        light.fields[:, 0] = light.at_angle(17.0) / math.sqrt(2.0)
        light.fields[:, 1] = light.at_angle(107.0) / math.sqrt(2.0)
    elif kind == "linear":
        light.fields[:, 0] = light.at_angle(angle_deg)
    else:
        # exp(-i w t): the y field is a quarter of a period behind or ahead of the x field
        light.fields[:, 0] = (x + 1j * y) / math.sqrt(2.0)
        if hand(light) != kind.split("_")[0]:
            light.fields[:, 0] = (x - 1j * y) / math.sqrt(2.0)
    return light


def hand(light: Light) -> str:
    """Which way the field turns, seen by an eye the light comes to: clockwise is "right"."""
    turning = 0.0
    for column in light.fields.T:
        now, a_little_later = column.real, (column * np.exp(-0.01j)).real
        turning += float(np.dot(np.cross(now, a_little_later), light.along))
    # Turning from now to later about the direction towards the eye is anticlockwise for the eye
    return "left" if turning > 0.0 else "right"


def _mirror(normal: np.ndarray) -> np.ndarray:
    return np.eye(3) - 2.0 * np.outer(normal, normal)


def reflected(light: Light, normal: np.ndarray, fields: np.ndarray | None = None) -> Light:
    """The light behind an ideal mirror. Its axes are the mirror images of those in front."""
    turn = _mirror(normal)
    arriving = light.fields if fields is None else fields
    return Light(turn @ light.along, -turn @ arriving, turn @ light.x, turn @ light.y)


def _set_up(part: Part, light: Light) -> None:
    """Find the part's direction in space, from the light that first comes to it."""
    towards = light.at_angle(part.angle_deg)
    if part.kind == "fold":
        incidence = math.radians(part.incidence_deg)
        part.direction = math.sin(incidence) * towards - math.cos(incidence) * light.along
    elif part.kind == "cube":
        # The diagonal turns the light going in to that side, or else the light coming back
        incoming = light.along if part.turns else -light.along
        part.direction = (towards - incoming) / math.sqrt(2.0)
    else:
        part.direction = towards


def _through(part: Part, light: Light, wavelength_nm: float, coming_back: bool) -> tuple:
    """The light behind a part, and the light that leaves it the other way (None but at a cube)."""
    if part.kind in ("fold", "cube"):
        across = np.cross(light.along, part.direction)
        across /= np.linalg.norm(across)
        s_part = np.outer(across, across)
        p_part = np.eye(3) - s_part - np.outer(light.along, light.along)
    if part.kind == "fold":
        delay = 1.0 if part.phases is None else np.exp(1j * part.phases[1])
        return reflected(light, part.direction, (p_part + delay * s_part) @ light.fields), None
    if part.kind == "cube":

        def shared(p_share: float, s_share: float, way: int) -> np.ndarray:
            p_field = math.sqrt(p_share) * p_part @ light.fields
            s_field = math.sqrt(s_share) * s_part @ light.fields
            if part.phases is None:
                return np.hstack([p_field, s_field])
            return p_field + np.exp(1j * part.phases[way]) * s_field

        passed = shared(part.p_transmitted, 1.0 - part.s_turned, 0)
        turned = shared(1.0 - part.p_transmitted, part.s_turned, 1)
        aside = reflected(light, part.direction, turned)
        straight = Light(light.along, passed, light.x, light.y)
        is_turned = part.turns_back if coming_back else part.turns
        return (aside, straight) if is_turned else (straight, aside)
    axis = np.outer(part.direction, part.direction)
    if part.kind == "linear_polariser":
        other = math.sqrt(1.0 / part.extinction_ratio)
    else:
        waves = 0.5 if part.kind == "half_wave_plate" else 0.25
        # The slow part arrives later: cos(w t - phase)
        other = np.exp(2j * math.pi * waves * DESIGN_NM / wavelength_nm)
    across_axis = other * (np.eye(3) - axis)
    if part.kind == "linear_polariser":
        if part.phases is None:
            passed = np.hstack([axis @ light.fields, across_axis @ light.fields])
            return Light(light.along, passed, light.x, light.y), None
        across_axis = np.exp(1j * part.phases[0]) * across_axis
    matrix = axis + across_axis
    return Light(light.along, matrix @ light.fields, light.x, light.y), None


def followed(
    light: Light, once: list[Part], twice: list[Part], behind: list[Part], wavelength_nm: float
) -> Outcome:
    """The light through ``once`` and ``twice``, to a mirror that sends it straight back, through
    ``twice`` again and on through ``behind``. Without ``twice`` there is no such mirror."""
    outcome = Outcome()

    def go_through(part: Part, coming_back: bool = False) -> None:
        nonlocal light
        light, other = _through(part, light, wavelength_nm, coming_back)
        outcome.shares.append(light.power)
        if other is not None:
            outcome.leaving.append(other)

    for part in once + twice:
        _set_up(part, light)
        go_through(part)
    if twice:
        light = reflected(light, -light.along)
        outcome.shares.append(light.power)
        for part in reversed(twice):
            go_through(part, coming_back=True)
    for part in behind:
        _set_up(part, light)
        go_through(part)
    outcome.light = light
    return outcome


# ---------------------------------------------------------------- the same on a RayCrafter bench


def _add(tools: DesignTools, part: Part) -> None:
    if part.kind == "fold":
        tools.add_mirror(incidence_deg=part.incidence_deg, turn_deg=part.angle_deg)
    elif part.kind == "cube":
        tools.add_beam_splitter_cube(
            side_deg=part.angle_deg,
            turns=part.turns,
            turns_back=part.turns_back,
            p_transmitted=part.p_transmitted,
            s_turned=part.s_turned,
        )
    else:
        tools.add_polarisation_plate(
            part.kind,
            axis_deg=part.angle_deg,
            design_wavelength_nm=DESIGN_NM,
            extinction_ratio=part.extinction_ratio,
        )


def build(
    once: list[Part], twice: list[Part], behind: list[Part], wavelength_nm: float
) -> DesignTools:
    """The bench of ``followed``, in RayCrafter."""
    tools = tools_for_empty_bench()
    tools.set_field(0, wavelength_nm=wavelength_nm, diameter_mm=2.0)
    for part in once + twice:
        _add(tools, part)
    if twice:
        mirror = len(once) + len(twice)
        tools.add_mirror(incidence_deg=0.0)
        tools.send_light_back(mirror, len(once))
    for part in behind:
        _add(tools, part)
    return tools


def _random_part(source: random.Random, may_part: bool = False) -> Part:
    kind = source.choice(
        [
            "half_wave_plate",
            "quarter_wave_plate",
            "linear_polariser",
            "fold",
            "fold",
            "cube",
            "cube",
        ]
    )
    angle_deg = source.uniform(0.0, 180.0)
    if kind == "fold":
        angle_deg = source.choice([*SIDES_DEG, source.uniform(0.0, 360.0)])
    if kind != "cube":
        incidence_deg = source.uniform(5.0, 80.0)
        return Part(kind, angle_deg, incidence_deg, source.choice([3.0, 50.0, 1000.0]))
    turns = source.random() < 0.5
    turns_back = source.random() < 0.5 if may_part else turns
    shares = source.uniform(0.5, 1.0), source.uniform(0.5, 1.0)
    return Part("cube", source.choice(SIDES_DEG), 45.0, 1000.0, turns, turns_back, *shares)


def random_parts(source: random.Random) -> tuple[list[Part], list[Part], list[Part]]:
    """The parts met once, twice and behind: folds in and out of the plane, plates at any angle, and
    cubes of every side. A cube that parts the light can only be the first one met twice."""
    once = [_random_part(source) for _ in range(source.randint(0, 3))]
    twice = [_random_part(source, may_part=True)] if source.random() < 0.8 else []
    if twice:
        twice += [_random_part(source) for _ in range(source.randint(0, 4))]
    behind = [_random_part(source) for _ in range(source.randint(0, 2))]
    return once, twice, behind
