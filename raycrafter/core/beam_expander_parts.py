"""Beam expanders bought as one part, with their focus ring (#628): the first is Thorlabs' GBE02-B.

The maker gives such an expander as a Zemax file of two black boxes, an input group that spreads
the light and an output group that makes it parallel. Each has a surrogate of its own
(``lenscatalog.whitebox``), so the air between them can change as the focus ring changes it. The two
are never listed as lenses: they are placed together, as this live instrument
(``raycrafter.core.instruments``), in one housing (``core.box_shells``).

``focus_mm`` is how far the ring has moved the input group away from the output group, from where
the maker's file has it at its first design wavelength. In the real part the housing stands still
and the input group moves inside it. Here, as for any instrument, the front stays and the output
group moves; the light cannot tell the difference, as it is parallel in front of the expander.

Checked against Zemax's rays through the maker's whole file, at both of its focus settings
(evaluation repository, ``designs/blackbox/GBE02-B``). This module has no Qt code.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.placement import make_lens
from raycrafter.core.state import AnyElement, InstrumentInput
from raycrafter.lenscatalog import whitebox

KIND_NAME = "beam_expander"
# Not the ring's real travel, which the maker's files do not give: enough to make light parallel
# over the whole fitted range (-0.08 to +0.18 mm for the GBE02-B), and to defocus it a little.
LARGEST_FOCUS_MM = 0.5
# "Parallel" is judged by the ray this far from the axis, 0.7 of the radius of the 8.5 mm beam in the
# maker's file, which balances the middle of the beam against its edge: it gives the maker's own two
# settings to 0.001 mm (a ray at the axis is 0.01 mm off).
ZONE_MM = 3.0


@dataclass(frozen=True)
class ExpanderPart:
    """What the maker's file says of an expander beside its two groups.

    Attributes
    ----------
    gap_mm : float
        The air from the input group's output plane to the front of the output group, at the
        maker's setting for ``design_nm``.
    design_nm : float
        The wavelength (nm) that setting is for: ``focus_mm`` is 0 there.
    """

    gap_mm: float
    design_nm: float


PARTS = {"GBE02-B": ExpanderPart(gap_mm=27.94138791203, design_nm=780.0)}


def group_names(part: str) -> tuple[str, str]:
    """The part numbers of an expander's input and output groups among the black boxes."""
    return whitebox.expander_groups(f"Thorlabs {part}")


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The two groups, the front of the first at z = 0."""
    part = str(inputs["part"])
    front, back = (make_lens(whitebox.group_entry(name), 0.0) for name in group_names(part))
    back.z = front.back_z + PARTS[part].gap_mm + float(inputs["focus_mm"])
    return [front, back]


@functools.lru_cache(maxsize=256)
def _collimated(part: str, wavelength_nm: float) -> tuple[float, float]:
    """The focus setting (mm) at which a beam of this wavelength leaves parallel, and how many
    times wider it then is, by a ray at ``ZONE_MM``."""
    front, back = (whitebox.surrogate(name) for name in group_names(part))
    wavelength_um = wavelength_nm / 1000.0
    ray = np.array([[0.0, ZONE_MM, 0.0, 0.0]])
    ((_x, height, _l, slope),) = front.at(wavelength_um).transfer(ray)[0]
    per_mm = slope / np.sqrt(1.0 - slope**2)  # how much higher the ray is, each mm further on

    def behind(gap_mm: float) -> np.ndarray:
        arriving = height + (gap_mm - back.lens_front_z_mm) * per_mm
        return back.at(wavelength_um).transfer(np.array([[0.0, arriving, 0.0, slope]]))[0][0]

    # The secant method: the slope behind is all but linear in the gap
    gap_mm, other_mm = PARTS[part].gap_mm, PARTS[part].gap_mm + 0.1
    for _ in range(4):
        there, other = behind(gap_mm)[3], behind(other_mm)[3]
        if there == other:
            break
        gap_mm, other_mm = gap_mm - there * (other_mm - gap_mm) / (other - there), gap_mm
    return float(gap_mm - PARTS[part].gap_mm), float(behind(gap_mm)[1] / ZONE_MM)


def collimating_focus_mm(part: str, wavelength_nm: float) -> float:
    """The focus setting (mm) at which a beam of this wavelength leaves parallel."""
    return _collimated(part, wavelength_nm)[0]


def magnification(part: str, wavelength_nm: float) -> float:
    """How many times wider a beam of this wavelength leaves, focused to leave parallel."""
    return _collimated(part, wavelength_nm)[1]


@functools.lru_cache(maxsize=16)
def _collimated_wavelengths(part: str) -> tuple[np.ndarray, np.ndarray]:
    """The focus setting (mm), and the wavelength (nm) that it makes parallel, over the fit."""
    low_um, high_um = whitebox.surrogate(group_names(part)[0]).wavelength_range_um
    wavelengths_nm = np.linspace(1000.0 * low_um, 1000.0 * high_um, 47)[1:-1]  # inside the range
    settings_mm = np.array([collimating_focus_mm(part, float(nm)) for nm in wavelengths_nm])
    return settings_mm, wavelengths_nm


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Its magnification, and which wavelength the focus setting makes parallel."""
    part, focus_mm = str(inputs["part"]), float(inputs["focus_mm"])
    found = [InstrumentResult("magnification", "M", magnification(part, PARTS[part].design_nm))]
    settings_mm, wavelengths_nm = _collimated_wavelengths(part)
    if settings_mm[0] <= focus_mm <= settings_mm[-1]:
        nm = float(np.interp(focus_mm, settings_mm, wavelengths_nm))
        found.append(
            InstrumentResult(
                "collimated_wavelength_nm", "parallel at", nm, "nm", f"parallel at {nm:.0f} nm"
            )
        )
    return found


def nominal_magnification(part: str) -> int:
    """The magnification the maker sells it by: the number in its name (GBE02-B is 2x)."""
    return int(part.partition("-")[0].removeprefix("GBE"))


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """What it is in a few words, e.g. "2x beam expander, parallel at 780 nm"."""
    parallel = [result.text() for result in results(inputs) if result.display]
    return ", ".join([f"{nominal_magnification(str(inputs['part']))}x beam expander", *parallel])


def wavelength_range_nm(part: str) -> tuple[float, float]:
    """The shortest and longest wavelength (nm) that both its groups are fitted for."""
    ranges_um = [whitebox.surrogate(name).wavelength_range_um for name in group_names(part)]
    return 1000.0 * max(low for low, _ in ranges_um), 1000.0 * min(high for _, high in ranges_um)


def part_label(part: str) -> str:
    """A line for a list of expanders, e.g. "GBE02-B  2x  620\u20131070 nm"."""
    low_nm, high_nm = wavelength_range_nm(part)
    return f"{part}  {nominal_magnification(part)}x  {low_nm:.0f}\u2013{high_nm:.0f} nm"


KIND = InstrumentKind(
    name=KIND_NAME,
    title="Beam expander",
    description=(
        "A beam expander bought as one part, in its housing, with its focus ring: two groups of "
        "lenses fitted to the maker's Zemax file. Parallel light goes in at the narrow end."
    ),
    inputs=(
        InputSpec(
            "part",
            "Part",
            next(iter(PARTS)),
            choices=tuple(PARTS),
            description="Thorlabs' part number",
        ),
        InputSpec(
            "focus_mm",
            "Focus",
            0.0,
            "mm",
            -LARGEST_FOCUS_MM,
            LARGEST_FOCUS_MM,
            decimals=3,
            description=(
                "How far the focus ring has moved the input lens away from the output lens, from "
                "the maker's setting (0). More for longer wavelengths. The limits are not the "
                "ring's real travel, which the maker does not state in the files used"
            ),
        ),
    ),
    build=build,
    results=results,
    assembly_name=lambda inputs: str(inputs["part"]),
    summary=summary,
    in_instruments_menu=False,  # a part, like a lens: it has a tool of its own
    single_part=True,
    bar_inputs=("focus_mm",),
)
