"""What a Zemax file says about its surfaces, read before they are grouped into lenses.

Holds the details Optiland does not read (``SurfaceExtras``), the aperture and grouping
records that ``zmx_import`` fills in (``ClearAperture``, ``AirAperture``, ``SurfaceGrouping``)
and where the file's surfaces sit on the bench. ``zmx_import_apertures`` and
``zmx_import_fields`` use these records too, which is why they live here and not in
``zmx_import``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from raycrafter.core.state import PlacedLens
from raycrafter.core.zmx_unfold import ZmxImportError

FIRST_SURFACE_Z = 100.0  # mm; a Zemax file has no axis start, so its surface 1 is put here


def surface_z_values(surfaces: list) -> list[float]:
    """The z of every surface's vertex on the bench: surface 1 is at FIRST_SURFACE_Z.

    The object is at ``-inf`` if it is at infinity.
    """
    z_values = [FIRST_SURFACE_Z - float(surfaces[0].thickness)]
    if len(surfaces) > 1:
        z_values.append(FIRST_SURFACE_Z)
    for number in range(1, len(surfaces) - 1):
        z_values.append(z_values[number] + float(surfaces[number].thickness))
    return z_values


# ------------------------------------------------------- what Optiland does not read
#
# The glass line (GLAS) is read here too: Optiland makes a model glass of any name it does
# not know, and does not say which glass the file named.
#
# Optiland workaround (Optiland 0.6.3): its Zemax reader ignores square apertures (SQAP) and
# surface comments (COMM), and keeps the semi-diameter (DIAM) only for the stop. RayCrafter
# needs all three, so they are read from the file text here. Fixed on Optiland main, not yet
# released: https://github.com/optiland/optiland/issues/931 (SQAP) and
# https://github.com/optiland/optiland/issues/928 (DIAM); see optiland_fix.md. Once a release
# reads them, this section and its callers should use Optiland instead.


@dataclass
class SurfaceExtras:
    """What the file says about one surface beyond what Optiland reads (all optional).

    Attributes
    ----------
    comment : str
        The surface's comment (COMM), e.g. "fold mirror".
    semi_diameter_mm : float or None
        The drawn semi-diameter (DIAM). Zemax does not block rays outside it.
    square_half_widths_mm : tuple of float or None
        Half-widths in x and y of a rectangular aperture (SQAP), which does block rays.
    model_glass : tuple of float or None
        Index, Abbe number and partial dispersion offset of a model glass (``___BLANK``).
    """

    comment: str = ""
    model_glass: tuple[float, float, float] | None = None
    semi_diameter_mm: float | None = None
    square_half_widths_mm: tuple[float, float] | None = None


MODEL_GLASS = "___BLANK"  # the name a ZMX file gives a model glass

_SURFACE_START = re.compile(r"^SURF\s+\d+", re.MULTILINE)


def read_surface_extras(text: str, surface_count: int) -> list[SurfaceExtras]:
    """Comment, semi-diameter and square aperture of every surface, from the file text.

    ``text`` is what Optiland read: with folds, the unfolded text, so that its surfaces are
    Optiland's. Returns ``surface_count`` empty entries if the text cannot be matched to
    Optiland's surfaces (a different count), so that the import goes on without these details.
    """
    starts = [match.start() for match in _SURFACE_START.finditer(text)]
    blocks = [text[start:end] for start, end in zip(starts, starts[1:] + [len(text)])]
    if len(blocks) != surface_count:
        return [SurfaceExtras() for _ in range(surface_count)]

    extras = []
    for block in blocks:
        surface = SurfaceExtras()
        for line in block.splitlines()[1:]:
            words = line.split()
            if not words:
                continue
            if words[0] == "COMM":
                surface.comment = line.strip()[len("COMM") :].strip()
            try:
                if words[0] == "DIAM" and len(words) > 1:
                    surface.semi_diameter_mm = float(words[1])
                elif words[0] == "SQAP" and len(words) > 2:
                    surface.square_half_widths_mm = (float(words[1]), float(words[2]))
                elif words[:2] == ["GLAS", MODEL_GLASS] and len(words) > 5:
                    # GLAS ___BLANK 1 0 nd Vd dPgF ..., perhaps with decimal commas.
                    numbers = [float(word.replace(",", ".")) for word in words[4:7]]
                    partial_offset = numbers[2] if len(numbers) > 2 else 0.0
                    surface.model_glass = (numbers[0], numbers[1], partial_offset)
            except ValueError as error:
                raise ZmxImportError(
                    f"The file has a value that is not a number: {line.strip()!r}"
                ) from error
        extras.append(surface)
    return extras


@dataclass
class ClearAperture:
    """A surface's aperture from the file: round, or rectangular (SQAP).

    Attributes
    ----------
    semi_aperture_mm : float
        Radius of the round aperture, or of the largest circle inside the rectangle.
    square_half_widths_mm : tuple of float or None
        For a rectangular aperture, its half-widths in x and y.
    """

    semi_aperture_mm: float
    square_half_widths_mm: tuple[float, float] | None = None

    def describe(self) -> str:
        """E.g. "a 38 mm round aperture" or "a 35 x 48 mm rectangular aperture"."""
        if self.square_half_widths_mm is None:
            return f"a {2 * self.semi_aperture_mm:g} mm round aperture"
        half_x, half_y = self.square_half_widths_mm
        return f"a {2 * half_x:g} x {2 * half_y:g} mm rectangular aperture"


@dataclass
class AirAperture:
    """An aperture on a surface with air on both sides, which RayCrafter cannot model.

    ``surface_number`` is the surface's number in what Optiland read; ``file_number`` is its
    number in the file, which is what the user is told.
    """

    surface_number: int
    file_number: int
    comment: str
    aperture: ClearAperture


@dataclass
class SurfaceGrouping:
    """The file's surfaces turned into lenses, plus what could not be turned into anything.

    Attributes
    ----------
    lenses : list of PlacedLens
        Placed from FIRST_SURFACE_Z onwards.
    lens_surface_numbers : list of list of int
        For each lens, the numbers of the file surfaces it is made of.
    lens_has_file_aperture : list of bool
        For each lens, True if the file gives one of its surfaces an aperture. Otherwise
        Zemax blocks no rays at the lens, whatever size it is drawn.
    air_apertures : list of AirAperture
        Apertures on surfaces in air, which were left out.
    image_z : float
        z of the image plane.
    """

    lenses: list[PlacedLens] = field(default_factory=list)
    lens_surface_numbers: list[list[int]] = field(default_factory=list)
    lens_has_file_aperture: list[bool] = field(default_factory=list)
    air_apertures: list[AirAperture] = field(default_factory=list)
    image_z: float = 0.0
    image_in_glass: bool = False

    def add(
        self,
        lens: PlacedLens,
        surface_numbers: list[int],
        apertures: list[ClearAperture | None],
    ) -> None:
        """Append one lens, the file surfaces it came from and their apertures."""
        self.lenses.append(lens)
        self.lens_surface_numbers.append(surface_numbers)
        self.lens_has_file_aperture.append(any(aperture is not None for aperture in apertures))
