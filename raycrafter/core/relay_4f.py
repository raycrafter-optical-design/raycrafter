"""The 4f relay instrument (#377): two ideal lenses, f1 + f2 apart.

The first lens images a plane f1 in front of it to infinity, and the second brings that image
to a plane f2 behind it, so the relay images the front plane onto the back one, upside down
and magnified by M = -f2/f1, 2 (f1 + f2) from it. Collimated light leaves collimated, its
width scaled by f2/f1 and its angles by -f1/f2: the same pair is a Keplerian beam expander or
telescope. The plane between the lenses, f1 behind the first, is the Fourier plane.

The lenses are ideal thin lenses (``placement.make_paraxial_lens``) of one clear diameter, so
the relay has no aberrations; it is the first instrument, the one that proves the framework
(``raycrafter.core.instruments``). Its kind is ``KIND``. This module has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.placement import make_paraxial_lens
from raycrafter.core.state import AnyElement, InstrumentInput

SHORTEST_FOCAL_LENGTH_MM = 1.0
LONGEST_FOCAL_LENGTH_MM = 10000.0
SMALLEST_DIAMETER_MM = 0.1
LARGEST_DIAMETER_MM = 1000.0


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The two lenses: the first at z = 0, the second f1 + f2 behind it."""
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    diameter_mm = float(inputs["diameter_mm"])
    return [
        make_paraxial_lens(first_mm, z=0.0, diameter_mm=diameter_mm),
        make_paraxial_lens(second_mm, z=first_mm + second_mm, diameter_mm=diameter_mm),
    ]


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Its magnification and its length from the front focal plane to the back one."""
    first_mm, second_mm = float(inputs["f1_mm"]), float(inputs["f2_mm"])
    return [
        InstrumentResult("magnification", "M", -second_mm / first_mm),
        InstrumentResult("length_mm", "length", 2.0 * (first_mm + second_mm), "mm"),
    ]


def _focal_length(name: str, label: str, default_mm: float, which: str) -> InputSpec:
    """The input for one lens's focal length."""
    return InputSpec(
        name,
        label,
        default_mm,
        "mm",
        SHORTEST_FOCAL_LENGTH_MM,
        LONGEST_FOCAL_LENGTH_MM,
        description=f"Focal length of the {which} lens",
    )


KIND = InstrumentKind(
    name="relay_4f",
    title="4f relay",
    description=(
        "Two ideal lenses f1 + f2 apart. It images the plane f1 in front of the first lens onto "
        "the plane f2 behind the second, magnified -f2/f1; collimated light leaves collimated, "
        "f2/f1 as wide (a Keplerian beam expander)."
    ),
    inputs=(
        _focal_length("f1_mm", "f1", 100.0, "first"),
        _focal_length("f2_mm", "f2", 100.0, "second"),
        InputSpec(
            "diameter_mm",
            "⌀",
            25.4,
            "mm",
            SMALLEST_DIAMETER_MM,
            LARGEST_DIAMETER_MM,
            description="Clear diameter of both lenses",
        ),
    ),
    build=build,
    results=results,
)
