"""A custom electrically tunable lens (ETL): a generic liquid lens whose focal length is set on the
bench.

A clear liquid is held between a flat window and an elastic membrane. A current pushes liquid
against the membrane, which bulges (a converging lens) or is drawn in (a diverging one). A cover
window protects the membrane:

    cover window | air | membrane, liquid | back window

This is no maker's lens. The user gives what a datasheet states (the range of powers, the clear
diameter, the liquid) and the inside, for which there are plain defaults, and saves it as a user
part. What is on the bench is a live instrument (``raycrafter.core.instruments``) of two elements,
the cover window and the liquid lens, that the user sees as one part.

**Power.** The membrane is the only curved surface, a sphere of radius R between air and a liquid of
index n, so the power is exactly (n - 1) / R and the focal length R / (n - 1), from the membrane's
vertex. It is that at ``wavelength_nm``. The current sets the membrane's shape, not the power, so at
another wavelength the power differs, by the liquid's dispersion.

**What moves.** The rim of the membrane is fixed, at the edge of the clear diameter, and its vertex
moves by the sag. The windows stay, so the part's length never changes and nothing else on the bench
moves.

**It lies flat.** The lens is taken to stand with its axis vertical, as these are mounted: with the
axis horizontal the liquid sags under its own weight, which adds coma.

**Not modelled:** the membrane's thickness and its departure from a sphere, drift with temperature,
and what the liquid and the membrane absorb.

This module has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.materials import WINDOW_MATERIALS
from raycrafter.core.model_glass import model_glass_index
from raycrafter.core.prescription import LensSurface, model_glass_name
from raycrafter.core.state import AnyElement, InstrumentInput, PlacedLens

KIND_NAME = "tunable_lens"
COVER_NAME, LIQUID_NAME = "ETL cover window", "ETL liquid lens"
MEMBRANE_FIRST, MEMBRANE_LAST = "membrane_first", "membrane_last"
LARGEST_POWER_DPT = 200.0
# The membrane may not come nearer a window than this (mm), at either end of the range
CLEARANCE_MM = 0.05
# A membrane steeper than this at its rim (its radius, in half clear diameters) is no real one
SMALLEST_RADIUS_IN_SEMI_APERTURES = 1.25
# A power this far (in proportion) past a limit is the limit, rounded: 333 mm for 3 dioptres
ROUNDING_SHARE = 0.002


def _number(inputs: Mapping[str, InstrumentInput], name: str) -> float:
    return float(inputs[name])


def liquid_index(inputs: Mapping[str, InstrumentInput]) -> float:
    """The liquid's index at the wavelength that the powers are stated for."""
    return float(
        model_glass_index(
            _number(inputs, "liquid_index"),
            _number(inputs, "liquid_abbe"),
            0.0,
            _number(inputs, "wavelength_nm") / 1000.0,
        )
    )


def membrane_curvature_per_mm(inputs: Mapping[str, InstrumentInput], power_dpt: float) -> float:
    """The curvature (1/mm) that gives a power; positive where the membrane bulges out."""
    return power_dpt / 1000.0 / (liquid_index(inputs) - 1.0)


def membrane_sag_mm(inputs: Mapping[str, InstrumentInput], power_dpt: float) -> float:
    """How far (mm) the membrane's vertex stands out from its fixed rim; negative if drawn in."""
    curvature = membrane_curvature_per_mm(inputs, power_dpt)
    semi_aperture_mm = 0.5 * _number(inputs, "diameter_mm")
    under_root = 1.0 - (curvature * semi_aperture_mm) ** 2
    return curvature * semi_aperture_mm**2 / (1.0 + math.sqrt(under_root))


def focal_length_mm(power_dpt: float) -> float:
    """The focal length (mm) of a power in dioptres; infinite for none."""
    return math.inf if power_dpt == 0.0 else 1000.0 / power_dpt


def power_for_focal_length(focal_mm: float, inputs: Mapping[str, InstrumentInput]) -> float:
    """The power (dioptres) of a focal length (mm; 0 or infinity: none). One that is past a limit of
    the lens's range only by rounding (333 mm for a limit of 3 dioptres) is that limit."""
    if focal_mm == 0.0 or math.isinf(focal_mm):
        return 0.0
    power_dpt = 1000.0 / focal_mm
    low_dpt, high_dpt = _number(inputs, "min_power_dpt"), _number(inputs, "max_power_dpt")
    limit_dpt = min(max(power_dpt, low_dpt), high_dpt)
    return limit_dpt if abs(power_dpt - limit_dpt) <= ROUNDING_SHARE * abs(limit_dpt) else power_dpt


def _refuse_impossible(inputs: Mapping[str, InstrumentInput]) -> None:
    """Refuse a lens that cannot be made over the whole of its range, or a power outside it."""
    low_dpt, high_dpt = _number(inputs, "min_power_dpt"), _number(inputs, "max_power_dpt")
    if not low_dpt < high_dpt:
        raise ValueError("The largest power must be above the smallest")
    semi_aperture_mm = 0.5 * _number(inputs, "diameter_mm")
    for power_dpt in (low_dpt, high_dpt):
        curvature = abs(membrane_curvature_per_mm(inputs, power_dpt))
        if curvature * semi_aperture_mm * SMALLEST_RADIUS_IN_SEMI_APERTURES > 1.0:
            raise ValueError(
                f"The membrane would be too steep at {power_dpt:g} dpt: use a smaller diameter, "
                "less power or a liquid of higher index"
            )
    outward_mm = membrane_sag_mm(inputs, high_dpt)
    if outward_mm > _number(inputs, "air_mm") - CLEARANCE_MM:
        raise ValueError(
            f"The membrane would touch the cover window at {high_dpt:g} dpt: it needs an air gap of "
            f"{outward_mm + CLEARANCE_MM:.2f} mm or more"
        )
    inward_mm = -membrane_sag_mm(inputs, low_dpt)
    if inward_mm > _number(inputs, "liquid_mm") - CLEARANCE_MM:
        raise ValueError(
            f"The membrane would touch the back window at {low_dpt:g} dpt: it needs "
            f"{inward_mm + CLEARANCE_MM:.2f} mm of liquid or more"
        )
    if not low_dpt <= _number(inputs, "power_dpt") <= high_dpt:
        power_dpt = _number(inputs, "power_dpt")
        through_flat = " through no power" if low_dpt < 0.0 < high_dpt else ""
        raise ValueError(
            f"The power must be from {low_dpt:g} to {high_dpt:g} dpt "
            f"({focal_length_text(low_dpt)}{through_flat} to {focal_length_text(high_dpt)}), "
            f"not {power_dpt:g} dpt ({focal_length_text(power_dpt)})"
        )


def build(inputs: Mapping[str, InstrumentInput]) -> list[AnyElement]:
    """The cover window and the liquid lens, in the order the light meets them, the front at z = 0.

    Raises
    ------
    ValueError
        If the power is outside the range, or the lens could not be made over all of it: the
        membrane would touch a window or be too steep.
    """
    _refuse_impossible(inputs)
    power_dpt = _number(inputs, "power_dpt")
    window_mm, glass = _number(inputs, "window_mm"), str(inputs["window_glass"])
    liquid = model_glass_name(_number(inputs, "liquid_index"), _number(inputs, "liquid_abbe"))
    sag_mm = membrane_sag_mm(inputs, power_dpt)
    curvature = membrane_curvature_per_mm(inputs, power_dpt)
    radius_mm = math.inf if curvature == 0.0 else 1.0 / curvature
    liquid_mm = _number(inputs, "liquid_mm") + sag_mm  # on the axis
    air_mm = _number(inputs, "air_mm") - sag_mm

    if inputs["facing"] == MEMBRANE_FIRST:
        liquid_surfaces = [
            LensSurface(radius_mm, liquid_mm, liquid),
            LensSurface(math.inf, window_mm, glass),
            LensSurface(math.inf, 0.0, "air"),
        ]
        cover_z, liquid_z = 0.0, window_mm + air_mm
    else:
        liquid_surfaces = [
            LensSurface(math.inf, window_mm, glass),
            LensSurface(math.inf, liquid_mm, liquid),
            LensSurface(-radius_mm, 0.0, "air"),
        ]
        cover_z, liquid_z = window_mm + liquid_mm + air_mm, 0.0
    semi_aperture_mm = 0.5 * _number(inputs, "diameter_mm")
    cover = PlacedLens(
        part_number=COVER_NAME,
        surfaces=[LensSurface(math.inf, window_mm, glass), LensSurface(math.inf, 0.0, "air")],
        semi_aperture=semi_aperture_mm,
        z=cover_z,
    )
    liquid_lens = PlacedLens(
        part_number=LIQUID_NAME,
        surfaces=liquid_surfaces,
        semi_aperture=semi_aperture_mm,
        z=liquid_z,
        is_negative=power_dpt < 0.0,
    )
    return [cover, liquid_lens] if cover_z < liquid_z else [liquid_lens, cover]


def length_mm(inputs: Mapping[str, InstrumentInput]) -> float:
    """From the outside of one window to the outside of the other (mm), at every power."""
    return 2.0 * _number(inputs, "window_mm") + sum(
        _number(inputs, name) for name in ("air_mm", "liquid_mm")
    )


def focal_length_text(power_dpt: float) -> str:
    """The focal length of a power in words, e.g. "f = 200 mm", or "no power"."""
    return "no power" if power_dpt == 0.0 else f"f = {focal_length_mm(power_dpt):.4g} mm"


def results(inputs: Mapping[str, InstrumentInput]) -> list[InstrumentResult]:
    """Its focal length and the membrane's radius (each left out where there is no power), and the
    membrane's sag."""
    power_dpt = _number(inputs, "power_dpt")
    found = [InstrumentResult("membrane_sag_mm", "sag", membrane_sag_mm(inputs, power_dpt), "mm")]
    if power_dpt != 0.0:
        radius_mm = 1.0 / membrane_curvature_per_mm(inputs, power_dpt)
        found = [
            InstrumentResult("focal_length_mm", "f", focal_length_mm(power_dpt), "mm"),
            InstrumentResult("membrane_radius_mm", "membrane R", radius_mm, "mm"),
            *found,
        ]
    return found


def range_text(inputs: Mapping[str, InstrumentInput]) -> str:
    """The range of powers, e.g. "-2 to 3 dpt"."""
    low_dpt, high_dpt = _number(inputs, "min_power_dpt"), _number(inputs, "max_power_dpt")
    return f"{low_dpt:g} to {high_dpt:g} dpt"


def part_name(inputs: Mapping[str, InstrumentInput]) -> str:
    """A name that says what the lens is, e.g. "ETL Ø16 -2 to 3 dpt"."""
    return f"ETL Ø{_number(inputs, 'diameter_mm'):g} {range_text(inputs)}"


def summary(inputs: Mapping[str, InstrumentInput]) -> str:
    """What it is set to in a few words, e.g. "tunable lens, 5 dpt, f = 200 mm".

    Raises
    ------
    ValueError
        If the lens cannot be made (as ``build``): the "Inputs…" dialog says why as they change.
    """
    _refuse_impossible(inputs)
    power_dpt = _number(inputs, "power_dpt")
    if power_dpt == 0.0:
        return "tunable lens, no power"
    return f"tunable lens, {power_dpt:.4g} dpt, {focal_length_text(power_dpt)}"


def input_limits(inputs: Mapping[str, InstrumentInput]) -> dict[str, tuple[float, float]]:
    """The range of powers of this lens, to the decimals that a box shows, rounded inwards so that
    both ends are allowed."""
    steps = 10 ** KIND.input_spec("power_dpt").decimals
    low = math.ceil(round(_number(inputs, "min_power_dpt") * steps, 6)) / steps
    high = math.floor(round(_number(inputs, "max_power_dpt") * steps, 6)) / steps
    return {"power_dpt": (low, high)}


def new_part_inputs(settings: Mapping[str, object]) -> dict[str, InstrumentInput]:
    """The inputs of a new part: ``settings``, the defaults for the others, and, unless a power is
    given, the power nearest none that the range allows. The limits of the range are rounded to the
    decimals that the window shows, so that its boxes can reach them.

    Raises
    ------
    ValueError
        If an input is unknown or not allowed. (``build`` refuses a lens that cannot be made.)
    """
    inputs = KIND.checked_inputs(settings)
    for name in ("min_power_dpt", "max_power_dpt"):
        limit_dpt = _number(inputs, name)
        inputs[name] = round(limit_dpt, KIND.input_spec(name).decimals)
        if inputs["power_dpt"] == limit_dpt:
            inputs["power_dpt"] = inputs[name]
    if "power_dpt" not in settings:
        low_dpt, high_dpt = _number(inputs, "min_power_dpt"), _number(inputs, "max_power_dpt")
        inputs["power_dpt"] = min(max(0.0, low_dpt), high_dpt)
    return inputs


KIND = InstrumentKind(
    name=KIND_NAME,
    title="Tunable lens",
    description=(
        "An electrically tunable lens (ETL): a liquid behind an elastic membrane, between two "
        "windows. A generic one, not a maker's: give it the range and size you want."
    ),
    inputs=(
        InputSpec(
            "power_dpt",
            "Power",
            0.0,
            "dpt",
            -LARGEST_POWER_DPT,
            LARGEST_POWER_DPT,
            decimals=3,
            description="Focal power now",
        ),
        InputSpec(
            "min_power_dpt",
            "Smallest power",
            -2.0,
            "dpt",
            -LARGEST_POWER_DPT,
            LARGEST_POWER_DPT,
            decimals=2,
            description="Lowest power of the tuning range (negative: diverging)",
        ),
        InputSpec(
            "max_power_dpt",
            "Largest power",
            3.0,
            "dpt",
            -LARGEST_POWER_DPT,
            LARGEST_POWER_DPT,
            decimals=2,
            description="Highest power of the tuning range",
        ),
        InputSpec("diameter_mm", "Ø", 16.0, "mm", 0.5, 100.0, description="Clear diameter"),
        InputSpec(
            "wavelength_nm",
            "Stated at",
            587.6,
            "nm",
            300.0,
            2500.0,
            description="Wavelength the powers are meant at",
        ),
        InputSpec(
            "liquid_index",
            "Liquid n_d",
            1.3,
            "",
            1.2,
            2.0,
            decimals=4,
            description="Refractive index of the liquid at 587.6 nm",
        ),
        InputSpec(
            "liquid_abbe",
            "Liquid V_d",
            100.0,
            "",
            15.0,
            150.0,
            description="Abbe number of the liquid",
        ),
        InputSpec(
            "liquid_mm",
            "Liquid",
            4.0,
            "mm",
            0.1,
            100.0,
            decimals=2,
            description="Thickness of the liquid with the membrane flat",
        ),
        InputSpec(
            "air_mm",
            "Air gap",
            2.0,
            "mm",
            0.1,
            100.0,
            decimals=2,
            description="From the cover window to the membrane when flat",
        ),
        InputSpec(
            "window_mm",
            "Windows",
            0.5,
            "mm",
            0.05,
            20.0,
            decimals=2,
            description="Thickness of each window",
        ),
        InputSpec(
            "window_glass",
            "Window glass",
            "N-BK7",
            choices=tuple(material.name for material in WINDOW_MATERIALS),
            choice_labels=tuple(material.label for material in WINDOW_MATERIALS),
            description="Glass of both windows",
        ),
        InputSpec(
            "facing",
            "Light meets",
            MEMBRANE_FIRST,
            choices=(MEMBRANE_FIRST, MEMBRANE_LAST),
            choice_labels=("Membrane first", "Membrane last"),
            description="Which way round the lens stands",
        ),
    ),
    build=build,
    results=results,
    assembly_name=part_name,
    summary=summary,
    in_instruments_menu=False,  # a part, like a lens: it has a tool of its own
    single_part=True,
    is_sealed=True,
    inputs_in_dialog=True,
    bar_inputs=("power_dpt",),
    input_limits=input_limits,
    focal_power_input="power_dpt",
)
