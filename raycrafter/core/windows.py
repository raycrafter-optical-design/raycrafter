"""Windows: flat, parallel glass plates of a chosen size, thickness, material and coating (#185).

A window is a ``PlacedLens`` whose two surfaces are flat, made here from a ``WindowSpec``
(kept on the lens, so it can be shown and edited as a window). Everything that works for a
lens therefore works for a window: moving, gaps and locks, drawing, the trace, transmission
and the project file.

It is round, or rectangular (#23): then ``PlacedLens.rectangle_mm`` holds its width along x and
height along y, as for a rectangular lens, and ``semi_aperture`` is half the height. It is not
turned about the axis: the other way round, its width and height are swapped.

Its material is one of ``materials.WINDOW_MATERIALS`` or a custom model glass. Its coating is
none, or one of the anti-reflection coatings Thorlabs and Edmund Optics put on their
windows, with the reflectance they publish (``WINDOW_COATINGS``, taken from the lens
catalogues' coating tables).

A window that is edited keeps its place as a replaced lens does (``replacement``): a locked
gap in front keeps its front face, else a locked gap behind keeps its back face; otherwise,
as it has no power, it stays centred where it was. An edit that would make it overlap a
neighbour makes room by growing free gaps, as a replacement does; it is refused only where
the overlap is across a locked gap. It has no Qt code.
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass

from raycrafter.core import replacement
from raycrafter.core.cylinders import rectangle_of_sides
from raycrafter.core.diode_windows import WINDOW_GLASSES
from raycrafter.core.materials import PLATE_MATERIALS, NamedMaterial, material_label
from raycrafter.core.prescription import LensSurface, model_glass_numbers
from raycrafter.core.state import OpticalState, PlacedLens, WindowSpec
from raycrafter.lenscatalog import edmund_optics, thorlabs
from raycrafter.lenscatalog.catalog import UNCOATED, ReflectanceBands

DEFAULT_DIAMETER_MM = 25.4
DEFAULT_THICKNESS_MM = 2.0
DEFAULT_MATERIAL = "N-BK7"
WINDOW_NAME_PREFIX = "Window"


@dataclass(frozen=True)
class WindowCoating:
    """An anti-reflection coating a window may have on both faces.

    It answers ``transmission``'s questions as a catalogue entry does: its name
    (``coating``) and the reflectance of one coated face (``coating_reflectance``).

    Attributes
    ----------
    key : str
        What ``WindowSpec.coating`` holds, e.g. ``"Thorlabs A"``.
    coating : str
        What the user is shown, e.g. ``"Thorlabs A: 350-700 nm"``.
    reflectance_bands : ReflectanceBands
        The reflectance of one face, band by band (see ``CatalogEntry.reflectance_bands``).
    """

    key: str
    coating: str
    reflectance_bands: ReflectanceBands

    def coating_reflectance(self, wavelength_nm: float) -> float | None:
        """The reflectance (0 to 1) of one coated face; None outside every band."""
        for (shortest_nm, longest_nm), reflectance in self.reflectance_bands:
            if shortest_nm <= wavelength_nm <= longest_nm:
                return reflectance
        return None


def _vendor_coatings() -> tuple[WindowCoating, ...]:
    """The broadband coatings Thorlabs and Edmund Optics offer on windows."""
    thorlabs_coatings = tuple(
        WindowCoating(
            f"Thorlabs {code}",
            f"Thorlabs {thorlabs.coating_name(code)}",
            thorlabs.COATING_REFLECTANCE[code],
        )
        for code in ("A", "AB", "B", "C", "UV")
    )
    edmund_coatings = tuple(
        WindowCoating(
            f"Edmund {code}",
            f"Edmund {edmund_optics.COATINGS[code][0]}",
            edmund_optics.COATINGS[code][2],
        )
        for code in ("VIS 0", "VIS-EXT", "VIS-NIR", "NIR I", "NIR II", "UV-AR", "UV-VIS", "SWIR")
    )
    return thorlabs_coatings + edmund_coatings


WINDOW_COATINGS: dict[str, WindowCoating] = {coating.key: coating for coating in _vendor_coatings()}

# A cage cube's dichroic that the light passes (#450) is coated, by definition, for the light
# it passes (Rob, 261220): a generic anti-reflection coating, at every wavelength. It is not
# offered for windows.
DICHROIC_COATING = WindowCoating(
    "Dichroic AR", "Dichroic: anti-reflection coated", (((0.0, math.inf), 0.005),)
)
_COATINGS = {**WINDOW_COATINGS, DICHROIC_COATING.key: DICHROIC_COATING}


def coating_of(spec: WindowSpec) -> WindowCoating | None:
    """A window's coating; None if it is uncoated."""
    return _COATINGS.get(spec.coating) or stated_coating(spec.coating)


def stated_coating_key(reflectance: float, shortest_nm: float, longest_nm: float) -> str:
    """The name of an anti-reflection coating given only by what its maker states of it, for
    ``WindowSpec.coating``: "AR 0.25% 627-639 nm" (#592)."""
    return f"AR {100.0 * reflectance:g}% {shortest_nm:g}-{longest_nm:g} nm"


_STATED_COATING = re.compile(r"AR (\d+(?:\.\d+)?)% (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?) nm")


@functools.lru_cache(maxsize=1000)
def stated_coating(key: str) -> WindowCoating | None:
    """The coating a ``stated_coating_key`` names; None if ``key`` is no such name. Outside its range
    the reflectance is not known, and that of bare glass is used, as for every coating."""
    match = _STATED_COATING.fullmatch(key)
    if match is None:
        return None
    percent, shortest_nm, longest_nm = map(float, match.groups())
    if percent > 100.0 or shortest_nm >= longest_nm:
        return None
    return WindowCoating(key, key, (((shortest_nm, longest_nm), percent / 100.0),))


def named_coating(text: str) -> str:
    """The coating ``text`` means: a key of ``WINDOW_COATINGS`` or its label, or ``UNCOATED``,
    in any case. Other text is returned as it is, for ``check_spec`` to refuse."""
    wanted = text.strip().casefold()
    if wanted == UNCOATED.casefold():
        return UNCOATED
    for coating in WINDOW_COATINGS.values():
        if wanted in (coating.key.casefold(), coating.coating.casefold()):
            return coating.key
    return text


def window_surfaces(spec: WindowSpec) -> list[LensSurface]:
    """The two flat surfaces of a window, front to back."""
    return [
        LensSurface(
            radius=math.inf, thickness_after=spec.thickness_mm, material_after=spec.material
        ),
        LensSurface(radius=math.inf, thickness_after=0.0, material_after="air"),
    ]


def window_name(
    spec: WindowSpec, diameter_mm: float, rectangle_mm: tuple[float, float] | None = None
) -> str:
    """What a window is called on the bench, e.g. "Window N-BK7 Ø25.4 × 2 mm", or, rectangular,
    "Window N-BK7 25.4 × 10 × 2 mm" (width, height, thickness)."""
    size = f"Ø{diameter_mm:g}"
    if rectangle_mm is not None:
        size = f"{rectangle_mm[0]:g} × {rectangle_mm[1]:g}"
    return f"{WINDOW_NAME_PREFIX} {material_label(spec.material)} {size} × {spec.thickness_mm:g} mm"


def check_spec(
    spec: WindowSpec,
    diameter_mm: float,
    rectangle_mm: tuple[float, float] | None = None,
    materials: tuple[NamedMaterial, ...] = PLATE_MATERIALS,
) -> None:
    """Refuse a window that cannot be made (``materials``: those for this kind of one;
    the crystals of wave plates are not offered for a window, but one read from a file may have them).

    Raises
    ------
    ValueError
        If a size is not positive, or the material (one offered, a model glass or a diode
        window's glass) or the coating is not one offered.
    """
    if rectangle_mm is not None and not min(rectangle_mm) > 0.0:
        raise ValueError("A window needs a width and a height greater than 0 mm")
    if not diameter_mm > 0.0:
        raise ValueError("A window needs a diameter greater than 0 mm")
    if not spec.thickness_mm > 0.0:
        raise ValueError("A window needs a thickness greater than 0 mm")
    offered = {material.name for material in materials}
    # A laser diode's window keeps its maker's glass (BK7, K3, ZnSe; ``diode_windows``, #144),
    # though only the offered ones are listed to choose from.
    if (
        spec.material not in offered
        and model_glass_numbers(spec.material) is None
        and spec.material.upper() not in WINDOW_GLASSES
    ):
        raise ValueError(f"{spec.material} is not a window material RayCrafter offers")
    if spec.coating != UNCOATED and coating_of(spec) is None:
        raise ValueError(f"{spec.coating} is not a window coating RayCrafter offers")


def make_window(
    diameter_mm: float | None = None,
    thickness_mm: float = DEFAULT_THICKNESS_MM,
    material: str = DEFAULT_MATERIAL,
    coating: str = UNCOATED,
    z: float = 0.0,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> PlacedLens:
    """A window with its front face at ``z``, not yet on the bench: round, of
    ``DEFAULT_DIAMETER_MM`` unless a diameter is given, or, with a width along x and a height
    along y, rectangular.

    Raises
    ------
    ValueError
        As ``check_spec``, if one side of a rectangle is missing, or if it is given as well as a
        diameter.
    """
    spec = WindowSpec(material=material, thickness_mm=thickness_mm, coating=coating)
    rectangle_mm = None
    if width_mm is not None or height_mm is not None:
        if diameter_mm is not None:
            raise ValueError("Give a window a diameter, or a width and height, not both")
        rectangle_mm = rectangle_of_sides(width_mm, height_mm)
        diameter_mm = rectangle_mm[1]  # what ``semi_aperture`` is of a rectangular lens
    elif diameter_mm is None:
        diameter_mm = DEFAULT_DIAMETER_MM
    check_spec(spec, diameter_mm, rectangle_mm)
    return PlacedLens(
        part_number=window_name(spec, diameter_mm, rectangle_mm),
        surfaces=window_surfaces(spec),
        semi_aperture=diameter_mm / 2.0,
        z=z,
        window=spec,
        rectangle_mm=rectangle_mm,
    )


def is_window(element: object) -> bool:
    """True for a window."""
    return isinstance(element, PlacedLens) and element.window is not None


def set_window(
    state: OpticalState,
    element_index: int,
    diameter_mm: float | None = None,
    thickness_mm: float | None = None,
    material: str | None = None,
    coating: str | None = None,
    width_mm: float | None = None,
    height_mm: float | None = None,
) -> None:
    """Give a window on the bench a new size, material or coating, placed as the module
    docstring says. A setting left out (None) stays as it is. A diameter makes it round; a width
    and height make it rectangular (one of them will do if it is so already).

    Raises
    ------
    ValueError
        If the element is not a window, the new one cannot be made (``make_window``) or would
        overlap a neighbour. Nothing is changed then.
    """
    window = state.elements[element_index]
    if not is_window(window):
        raise ValueError(f"{window.name} is not a window")
    if window.cube is not None:  # type: ignore[union-attr]  # as is_window found
        raise ValueError(f"{window.name} is a beam splitter cube: change it with its own settings")
    assert isinstance(window, PlacedLens) and window.window is not None  # as is_window found
    if window.polarisation is not None:
        raise ValueError(f"{window.name} is a polarisation plate: change it with its own settings")
    if width_mm is None and height_mm is None and diameter_mm is None:  # its size is kept
        if window.rectangle_mm is None:
            diameter_mm = 2.0 * window.semi_aperture
        else:
            width_mm, height_mm = window.rectangle_mm
    elif diameter_mm is None:
        width_mm, height_mm = rectangle_of_sides(width_mm, height_mm, window.rectangle_mm)
    new_window = make_window(
        diameter_mm,
        window.window.thickness_mm if thickness_mm is None else thickness_mm,
        window.window.material if material is None else material,
        window.window.coating if coating is None else coating,
        window.z,
        width_mm,
        height_mm,
    )
    # It keeps its tilt (#425); the overlap check then counts the new size's tilted rim.
    new_window.tilt_x_deg, new_window.tilt_y_deg = window.tilt_x_deg, window.tilt_y_deg
    replacement.replace_lens(state, element_index, new_window)
