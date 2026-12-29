"""Wave plates and linear polarisers: thin plates of glass that change the light's polarisation (#592).

A polarisation plate is a round window (``windows``), a ``PlacedLens`` with ``polarisation`` set, so
everything that works for a window works for it: the trace, moving, gaps and locks, glass and coating
losses, the project file. What it adds is a kind and an axis; what those do to the light is in
``raycrafter.core.polarisation``. It bends no ray, so spots, wavefront, PSF and MTF see its glass alone.

- A half-wave or quarter-wave plate has a fast axis and a design wavelength.
- A linear polariser has the axis it passes, and an extinction ratio.

The axis is an angle in the axes across the light, from +x (0) towards +y (90, up in the side view),
as every other angle in RayCrafter. It stands square to the light: how a tilted plate's retardance
changes depends on how it is made, so a tilt is refused (``plate_tilt``). Turned round, about the
vertical, its axis goes from a to 180 - a (``PolarisationPlate.turned_round``), as that of a plate in the hand does.
It has no Qt code.
"""

from __future__ import annotations

import math

from raycrafter.core import replacement, windows
from raycrafter.core.materials import PLATE_MATERIALS
from raycrafter.core.state import (
    DEFAULT_WAVELENGTH_NM,
    OpticalState,
    PlacedLens,
    PolarisationPlate,
    PolarisationPlateKind,
    WindowSpec,
)
from raycrafter.lenscatalog.catalog import UNCOATED

DEFAULT_KIND = PolarisationPlateKind.QUARTER_WAVE
DEFAULT_DIAMETER_MM = 25.4
DEFAULT_THICKNESS_MM = 2.0
DEFAULT_MATERIAL = "SILICA"
DEFAULT_AXIS_DEG = 45.0
DEFAULT_EXTINCTION_RATIO = 1000.0
WAVELENGTH_RANGE_NM = (100.0, 20000.0)  # any light: only a slip of the unit is refused
MAX_EXTINCTION_RATIO = 1e12  # as good as perfect

KIND_NAMES = {
    PolarisationPlateKind.HALF_WAVE: "Half-wave plate",
    PolarisationPlateKind.QUARTER_WAVE: "Quarter-wave plate",
    PolarisationPlateKind.POLARISER: "Linear polariser",
}


def is_wave_plate(plate: PolarisationPlate) -> bool:
    """True for a half-wave or quarter-wave plate, False for a polariser."""
    return plate.kind != PolarisationPlateKind.POLARISER


def named_kind(text: str) -> PolarisationPlateKind:
    """The kind ``text`` names: "half_wave_plate", "quarter_wave_plate" or "linear_polariser", or
    how the window writes them.

    Raises
    ------
    ValueError
        If it is none of them.
    """
    wanted = text.strip().casefold().replace("-", "_").replace(" ", "_")
    for kind in PolarisationPlateKind:
        if wanted == kind.value:
            return kind
    raise ValueError(
        f"{text!r} is not a polarisation plate RayCrafter offers: choose from "
        f"{', '.join(PolarisationPlateKind)}"
    )


def plate_name(plate: PolarisationPlate, diameter_mm: float, thickness_mm: float) -> str:
    """What a plate is called on the bench, e.g. "Quarter-wave plate 633 nm Ø25.4 × 2 mm"."""
    made_for = f" {plate.design_wavelength_nm:g} nm" if is_wave_plate(plate) else ""
    return f"{KIND_NAMES[plate.kind]}{made_for} Ø{diameter_mm:g} × {thickness_mm:g} mm"


def axis_text(plate: PolarisationPlate) -> str:
    """How a plate stands, e.g. "fast axis 45 deg" or "passes 90 deg"."""
    word = "fast axis" if is_wave_plate(plate) else "passes"
    return f"{word} {plate.axis_deg:g} deg"


def make_plate(
    kind: str = DEFAULT_KIND,
    axis_deg: float = DEFAULT_AXIS_DEG,
    design_wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    extinction_ratio: float = DEFAULT_EXTINCTION_RATIO,
    diameter_mm: float = DEFAULT_DIAMETER_MM,
    thickness_mm: float = DEFAULT_THICKNESS_MM,
    material: str = DEFAULT_MATERIAL,
    coating: str = UNCOATED,
    z: float = 0.0,
) -> PlacedLens:
    """A wave plate or polariser with its front face at ``z``, not yet on the bench.

    Parameters
    ----------
    kind : str
        A ``PolarisationPlateKind``.
    axis_deg : float
        Its fast axis, or the direction a polariser passes (module docstring). Taken between 0
        and 180: an axis has no front and back.
    design_wavelength_nm : float
        Where a wave plate is exactly a half or a quarter of a wave.
    extinction_ratio : float
        Of a polariser: what it passes along its axis over what it passes across it, above 1.
    diameter_mm, thickness_mm, material, coating
        Of its glass, as a window's (``windows.make_window``).

    Raises
    ------
    ValueError
        If one of them is not possible.
    """
    if not math.isfinite(axis_deg):
        raise ValueError("The axis of a wave plate or polariser needs a finite angle")
    low_nm, high_nm = WAVELENGTH_RANGE_NM
    if not low_nm <= design_wavelength_nm <= high_nm:
        raise ValueError(
            f"A wave plate's design wavelength is between {low_nm:g} and {high_nm:g} nm, not "
            f"{design_wavelength_nm:g}"
        )
    if not 1.0 < extinction_ratio <= MAX_EXTINCTION_RATIO:
        raise ValueError(
            "A polariser's extinction ratio (passed along its axis : across it) is above 1 and at "
            f"most {MAX_EXTINCTION_RATIO:g}, not {extinction_ratio:g}"
        )
    plate = PolarisationPlate(
        named_kind(kind), float(axis_deg) % 180.0, float(design_wavelength_nm), extinction_ratio
    )
    spec = WindowSpec(material=material, thickness_mm=thickness_mm, coating=coating)
    windows.check_spec(spec, diameter_mm, materials=PLATE_MATERIALS)
    return PlacedLens(
        part_number=plate_name(plate, diameter_mm, thickness_mm),
        surfaces=windows.window_surfaces(spec),
        semi_aperture=diameter_mm / 2.0,
        z=z,
        window=spec,
        polarisation=plate,
    )


def plate_settings(lens: PlacedLens) -> dict:
    """A plate's settings, as keyword arguments of ``make_plate`` (but for its place)."""
    assert lens.polarisation is not None and lens.window is not None, "only of a polarisation plate"
    return {
        "kind": lens.polarisation.kind,
        "axis_deg": lens.polarisation.axis_deg,
        "design_wavelength_nm": lens.polarisation.design_wavelength_nm,
        "extinction_ratio": lens.polarisation.extinction_ratio,
        "diameter_mm": 2.0 * lens.semi_aperture,
        "thickness_mm": lens.window.thickness_mm,
        "material": lens.window.material,
        "coating": lens.window.coating,
    }


def set_plate(state: OpticalState, element_index: int, **changed: object) -> None:
    """Change a wave plate or polariser on the bench: ``changed`` holds keyword arguments of
    ``make_plate``, and one left out (or None) stays as it is. It keeps its place as a window does.

    Raises
    ------
    ValueError
        If the element is not one, or the new one cannot be made or would overlap a neighbour.
        Nothing is changed then.
    """
    old = state.elements[element_index]
    if not isinstance(old, PlacedLens) or old.polarisation is None:
        raise ValueError(f"{old.name} is not a wave plate or polariser")
    given = {name: value for name, value in changed.items() if value is not None}
    new_plate = make_plate(**{**plate_settings(old), **given}, z=old.z)  # type: ignore[arg-type]
    replacement.replace_lens(state, element_index, new_plate)
