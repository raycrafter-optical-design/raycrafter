"""Beam expanders bought as one part, with their focus ring (#628): Thorlabs' GBE series, 2x to 20x,
each with three coatings.

The maker gives such an expander as a Zemax file of two black boxes, an input group that spreads
the light and an output group that makes it parallel. Each has a surrogate of its own
(``lenscatalog.whitebox``), so the air between them can change as the focus ring changes it. The two
are never listed as lenses: they are placed together, as this live instrument
(``raycrafter.core.instruments``), in one housing (``core.box_shells``). To the user it is a part.

``focus_mm`` is how far the ring has moved the input group away from the output group, from where
the maker's file has it for ``ExpanderPart.design_nm``. In the real part the housing stands still
and the input group moves inside it. Here, as for any instrument, the front stays and the output
group moves; the light cannot tell the difference, as it is parallel in front of the expander.

Checked against Zemax's rays through the maker's whole files, at each of their focus settings
(evaluation repository, ``designs/blackbox/GBE*``). This module has no Qt code.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.placement import make_lens
from raycrafter.core.state import AnyElement, InstrumentInput
from raycrafter.lenscatalog import whitebox

KIND_NAME = "beam_expander"
VENDOR = "Thorlabs"
# The diameter (mm) of the beam in the maker's file, by magnification
BEAM_MM = {"GBE02": 8.5, "GBE03": 9.0, "GBE05": 5.0, "GBE10": 3.0, "GBE15": 2.5, "GBE20": 2.0}
# "Parallel" is judged by the ray at this share of that beam's radius, which balances the middle of the
# beam against its edge: it gives the maker's own settings to about 0.01 mm.
ZONE = 0.7
# The wavelengths (nm) each coating's expanders are fitted for: the coating's range and a little more
RANGES_NM = {"A": (390.0, 670.0), "B": (620.0, 1070.0), "C": (1020.0, 1680.0)}
LARGEST_DIOPTRES = 4.0  # the light the focus copes with: from or to a point 250 mm away (Rob)
NEARLY_PARALLEL_MM = 0.003  # a setting this near one that makes a wavelength parallel counts as it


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
    focus_limits_mm : tuple of float
        The smallest and largest ``focus_mm``. Not the ring's real travel, which the maker's files do
        not give: enough to make light parallel over the whole fitted range that converges or diverges
        by up to ``LARGEST_DIOPTRES`` at the front, and 0.2 mm more.
    """

    gap_mm: float
    design_nm: float
    focus_limits_mm: tuple[float, float]


PARTS = {
    "GBE02-A": ExpanderPart(27.82507908343, 543.0, (-5.4, 4.2)),
    "GBE02-B": ExpanderPart(27.94138791203, 780.0, (-5.5, 4.4)),
    "GBE02-C": ExpanderPart(28.10466415705, 1064.0, (-5.6, 4.8)),
    "GBE03-A": ExpanderPart(58.64377506070, 543.0, (-5.3, 4.2)),
    "GBE03-B": ExpanderPart(58.83771154763, 780.0, (-5.5, 4.5)),
    "GBE03-C": ExpanderPart(59.16259075420, 1064.0, (-5.6, 5.3)),
    "GBE05-A": ExpanderPart(59.12006150355, 543.0, (-1.5, 1.5)),
    "GBE05-B": ExpanderPart(59.33089025189, 780.0, (-1.6, 1.7)),
    "GBE05-C": ExpanderPart(59.66893474716, 1064.0, (-1.6, 2.4)),
    "GBE10-A": ExpanderPart(108.97774221170, 543.0, (-1.0, 1.2)),
    "GBE10-B": ExpanderPart(109.39925989510, 780.0, (-1.2, 1.5)),
    "GBE10-C": ExpanderPart(110.00734633400, 1064.0, (-1.0, 2.7)),
    "GBE15-A": ExpanderPart(173.67611223640, 543.0, (-1.0, 1.3)),
    "GBE15-B": ExpanderPart(174.35983662170, 780.0, (-1.4, 1.9)),
    "GBE15-C": ExpanderPart(175.32829347650, 1064.0, (-1.1, 3.7)),
    "GBE20-A": ExpanderPart(239.73764389780, 543.0, (-1.0, 1.4)),
    "GBE20-B": ExpanderPart(240.71728731080, 780.0, (-1.6, 2.3)),
    "GBE20-C": ExpanderPart(242.05618803670, 1064.0, (-1.2, 4.8)),
}


def group_names(part: str) -> tuple[str, str]:
    """The part numbers of an expander's input and output groups among the black boxes."""
    return whitebox.expander_groups(f"{VENDOR} {part}")


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The two groups, the front of the first at z = 0. Raises ``ValueError`` for a focus outside the
    part's limits."""
    part = str(inputs["part"])
    low_mm, high_mm = PARTS[part].focus_limits_mm
    if not low_mm <= float(inputs["focus_mm"]) <= high_mm:
        raise ValueError(
            f"Focus must be from {low_mm:g} to {high_mm:g} mm for the {part}, "
            f"not {float(inputs['focus_mm']):g}"
        )
    front, back = (make_lens(whitebox.group_entry(name), 0.0) for name in group_names(part))
    back.z = front.back_z + PARTS[part].gap_mm + float(inputs["focus_mm"])
    return [front, back]


@functools.lru_cache(maxsize=256)
def _collimated(
    part: str, wavelength_nm: float, convergence_per_mm: float = 0.0
) -> tuple[float, float]:
    """The focus setting (mm) at which a beam of this wavelength leaves parallel, and how many
    times wider it then is, by a ray at ``ZONE`` of the maker's beam. ``convergence_per_mm``: of the
    beam at the expander's front (1 / the distance to its focus)."""
    front, back = (whitebox.surrogate(name) for name in group_names(part))
    wavelength_um = wavelength_nm / 1000.0
    zone_mm = 0.5 * ZONE * BEAM_MM[part[:5]]
    # The ray's slope and where it crosses the fit's input plane, in front of the lens
    tangent = -convergence_per_mm * zone_mm
    entering_mm = zone_mm - front.lens_front_z_mm * tangent
    ray = np.array([[0.0, entering_mm, 0.0, tangent / np.hypot(1.0, tangent)]])
    ((_x, height, _l, slope),) = front.at(wavelength_um).transfer(ray)[0]
    per_mm = slope / np.sqrt(1.0 - slope**2)  # how much higher the ray is, each mm further on

    def behind(gap_mm: float) -> np.ndarray:
        arriving = height + (gap_mm - back.lens_front_z_mm) * per_mm
        return back.at(wavelength_um).transfer(np.array([[0.0, arriving, 0.0, slope]]))[0][0]

    # The secant method: the slope behind is all but linear in the gap
    gap_mm, other_mm = PARTS[part].gap_mm, PARTS[part].gap_mm + 0.1
    for _ in range(8):
        there, other = behind(gap_mm)[3], behind(other_mm)[3]
        if there == other or abs(gap_mm - other_mm) < 1e-9:
            break
        gap_mm, other_mm = gap_mm - there * (other_mm - gap_mm) / (other - there), gap_mm
    return float(gap_mm - PARTS[part].gap_mm), float(behind(gap_mm)[1] / zone_mm)


def collimating_focus_mm(part: str, wavelength_nm: float, convergence_per_mm: float = 0.0) -> float:
    """The focus setting (mm) at which a beam of this wavelength leaves parallel, whether or not the
    part's limits allow it. ``convergence_per_mm``: 1 / the distance (mm) from the expander's front to
    where the beam would focus; negative if it diverges, 0 if it is parallel."""
    return _collimated(part, wavelength_nm, convergence_per_mm)[0]


def magnification(part: str, wavelength_nm: float) -> float:
    """How many times wider a parallel beam of this wavelength leaves, focused to leave parallel."""
    return _collimated(part, wavelength_nm)[1]


@functools.lru_cache(maxsize=16)
def _collimated_wavelengths(part: str) -> tuple[np.ndarray, np.ndarray]:
    """The focus setting (mm), and the wavelength (nm) that it makes parallel, over the fit."""
    low_um, high_um = whitebox.surrogate(group_names(part)[0]).wavelength_range_um
    wavelengths_nm = np.linspace(1000.0 * low_um, 1000.0 * high_um, 47)[1:-1]  # inside the range
    settings_mm = np.array([collimating_focus_mm(part, float(nm)) for nm in wavelengths_nm])
    return settings_mm, wavelengths_nm


def parallel_wavelengths_nm(part: str, focus_mm: float) -> list[float]:
    """The wavelengths (nm) that leave parallel at a focus setting: none, one, or two where the lenses
    bring two colours together (the A coatings, which are focused in the middle of their range)."""
    settings_mm, wavelengths_nm = _collimated_wavelengths(part)
    off_mm = settings_mm - focus_mm
    found = [
        float(np.interp(0.0, *zip(*sorted(zip(off_mm[i : i + 2], wavelengths_nm[i : i + 2])))))
        for i in range(len(off_mm) - 1)
        if (off_mm[i] < 0.0) != (off_mm[i + 1] < 0.0)
    ]
    nearest = int(np.argmin(np.abs(off_mm)))
    if not found and abs(off_mm[nearest]) < NEARLY_PARALLEL_MM:
        return [float(wavelengths_nm[nearest])]
    return found


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Its magnification, and at which wavelengths parallel light leaves it parallel."""
    part = str(inputs["part"])
    found = [InstrumentResult("magnification", "M", magnification(part, PARTS[part].design_nm))]
    parallel_nm = parallel_wavelengths_nm(part, float(inputs["focus_mm"]))
    if parallel_nm:
        text = " and ".join(f"{nm:.0f}" for nm in parallel_nm)
        found.append(
            InstrumentResult(
                "collimated_wavelength_nm",
                "parallel at",
                parallel_nm[0],
                "nm",
                f"focused for parallel light at {text} nm",
            )
        )
    return found


def collimated_inputs(
    inputs: Mapping[str, InstrumentInput], wavelength_nm: float, convergence_per_mm: float = 0.0
) -> tuple[dict[str, InstrumentInput], str]:
    """The inputs with the focus that makes a beam leave parallel (``collimating_focus_mm``), to the
    0.001 mm that the window shows, or the nearest limit; and why it is at a limit, or ""."""
    part = str(inputs["part"])
    needed_mm = collimating_focus_mm(part, wavelength_nm, convergence_per_mm)
    low_mm, high_mm = PARTS[part].focus_limits_mm
    focus_mm = round(min(max(needed_mm, low_mm), high_mm), 3) + 0.0  # + 0.0: never "-0.000"
    problem = ""
    if not low_mm - 0.0005 <= needed_mm <= high_mm + 0.0005:
        limit = "smallest" if needed_mm < low_mm else "largest"
        problem = (
            f"{part}: this beam would need a focus of {needed_mm:.2f} mm to leave parallel; it is at "
            f"its {limit}, {focus_mm:g} mm"
        )
    return {**inputs, "focus_mm": focus_mm}, problem


def input_limits(inputs: Mapping[str, InstrumentInput]) -> dict[str, tuple[float, float]]:
    """The focus limits of the part chosen."""
    return {"focus_mm": PARTS[str(inputs["part"])].focus_limits_mm}


def nominal_magnification(part: str) -> int:
    """The magnification the maker sells it by: the number in its name (GBE02-B is 2x)."""
    return int(part.partition("-")[0].removeprefix("GBE"))


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """What it is in a few words, e.g. "2x beam expander, focused for parallel light at 780 nm"."""
    parallel = [result.text() for result in results(inputs) if result.display]
    return ", ".join([f"{nominal_magnification(str(inputs['part']))}x beam expander", *parallel])


def parts_for(wavelengths_nm: Iterable[float]) -> list[str]:
    """The expanders whose coating's fitted range has all these wavelengths (nm)."""
    wavelengths_nm = list(wavelengths_nm)
    return [
        part
        for part in PARTS
        if all(RANGES_NM[part[-1]][0] <= nm <= RANGES_NM[part[-1]][1] for nm in wavelengths_nm)
    ]


def part_label(part: str) -> str:
    """A line for a list of expanders, e.g. "GBE02-B  2x  620\u20131070 nm"."""
    low_nm, high_nm = RANGES_NM[part[-1]]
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
            min(part.focus_limits_mm[0] for part in PARTS.values()),
            max(part.focus_limits_mm[1] for part in PARTS.values()),
            decimals=3,
            description=(
                "How far the focus ring has moved the input lens away from the output lens, from "
                "the maker's setting (0). The limits, which depend on the part, are not the ring's "
                "real travel, which the maker does not state in the files used"
            ),
        ),
    ),
    build=build,
    results=results,
    assembly_name=lambda inputs: str(inputs["part"]),
    summary=summary,
    in_instruments_menu=False,  # a part, like a lens: it has a tool of its own
    single_part=True,
    is_sealed=True,
    focus_gap_input="focus_mm",
    bar_inputs=("focus_mm",),
    input_limits=input_limits,
    collimated_inputs=collimated_inputs,
)
