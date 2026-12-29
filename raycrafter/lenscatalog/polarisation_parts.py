"""The catalogue of wave plates, polarisers and beam splitter cubes (#592).

These are not lenses, and are not in ``LensCatalog``: they are chosen with the tools that place wave
plates, polarisers and cubes. Each part holds its maker's figures: a plate's (``PlateData``), a
cube's (``CubeData``), or both for a variable beam splitter, which is a half-wave plate in front of a
polarising cube. ``raycrafter.core.polarisation_parts`` puts them on the bench.

The data are made by ``scripts/make_polarisation_catalogue.py`` from Thorlabs' product pages.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable
from dataclasses import dataclass

from raycrafter.lenscatalog.catalog import read_packaged_catalog

FILE_NAME = "polarisation_parts.json.gz"
METRIC_SUFFIX = "/M"
CUBE = "cube"
PART_KINDS = ("half_wave_plate", "quarter_wave_plate", "linear_polariser", CUBE)


@dataclass(frozen=True)
class PlateData:
    """What a maker states of a wave plate or polariser.

    Attributes
    ----------
    kind : str
        "half_wave_plate", "quarter_wave_plate" or "linear_polariser".
    clear_mm : float
        The diameter light may pass, or the side of a square (``is_square``).
    outside_mm : float
        The size of the glass itself, out of its mount.
    thickness_mm : float
        Of the glass, face to face.
    material, coating : str
        As in ``raycrafter.core.windows.WindowSpec``.
    design_wavelength_nm : float or None
        Where a wave plate has its retardance; None for a polariser.
    waves : float or None
        Its whole retardance there; None for just the half or quarter.
    crystal : str
        What gives the retardance ("quartz" or "magnesium fluoride"), or empty.
    achromatic : bool
        Whether it keeps its retardance over all of the part's wavelengths.
    extinction_ratio : float or None
        Of a polariser.
    """

    kind: str
    clear_mm: float
    outside_mm: float
    thickness_mm: float
    material: str
    coating: str
    design_wavelength_nm: float | None = None
    waves: float | None = None
    crystal: str = ""
    achromatic: bool = False
    extinction_ratio: float | None = None
    is_square: bool = False


@dataclass(frozen=True)
class CubeData:
    """What a maker states of a beam splitter cube: its size, its glass and coating (as in
    ``WindowSpec``), the shares of p and s light it lets through and turns (``p_turned`` and
    ``s_transmitted`` are None if they are all the rest), and the part of a face light may use:
    a diameter, or a width and a height. A non-polarising one (``is_split``) treats p and s alike."""

    size_mm: float
    material: str
    coating: str
    p_transmitted: float
    s_turned: float
    p_turned: float | None = None
    s_transmitted: float | None = None
    clear_mm: tuple[float, ...] | None = None
    is_split: bool = False


@dataclass(frozen=True)
class PolarisationPart:
    """One part to order.

    Attributes
    ----------
    part_number : str
        The maker's; the imperial one if there are two.
    has_metric : bool
        Whether there is a metric version, the same number with "/M", with other threads only.
    vendor, family, description : str
        Its maker, the group it is listed in, and what it is.
    wavelengths_nm : tuple of float
        The shortest and longest wavelength it is made for; the same twice for a laser line.
    plate, cube : PlateData or None, CubeData or None
        What it is made of; both for a variable beam splitter.
    """

    part_number: str
    vendor: str
    family: str
    description: str
    wavelengths_nm: tuple[float, float]
    has_metric: bool = False
    plate: PlateData | None = None
    cube: CubeData | None = None

    @property
    def order_text(self) -> str:
        """The part number as the maker's pages give it, e.g. "VA5-633(/M)"."""
        return f"{self.part_number}({METRIC_SUFFIX})" if self.has_metric else self.part_number

    def suits(self, wavelength_nm: float) -> bool:
        """True if it is made for this wavelength: within its range, or 1% from its laser line."""
        low_nm, high_nm = self.wavelengths_nm
        return 0.99 * low_nm <= wavelength_nm <= 1.01 * high_nm


@functools.cache
def load_polarisation_parts() -> tuple[PolarisationPart, ...]:
    """Every part, read the first time it is asked for, family by family."""
    return tuple(_part_from_record(each) for each in read_packaged_catalog(FILE_NAME)["parts"])


def _part_from_record(record: dict) -> PolarisationPart:
    plate, cube = record.get("plate"), record.get("cube")
    if cube is not None and cube.get("clear_mm") is not None:
        cube = {**cube, "clear_mm": tuple(cube["clear_mm"])}
    return PolarisationPart(
        **{
            **record,
            "wavelengths_nm": tuple(record["wavelengths_nm"]),
            "plate": None if plate is None else PlateData(**plate),
            "cube": None if cube is None else CubeData(**cube),
        }
    )


@functools.cache
def _parts_by_number() -> dict[str, PolarisationPart]:
    return {part.part_number.casefold(): part for part in load_polarisation_parts()}


def get_polarisation_part(part_number: str) -> PolarisationPart | None:
    """The part with this number, the metric one included; None if there is none."""
    number = part_number.strip().casefold()
    part = _parts_by_number().get(number)
    if part is None and number.endswith(METRIC_SUFFIX.casefold()):
        part = _parts_by_number().get(number[: -len(METRIC_SUFFIX)])
        return part if part is not None and part.has_metric else None
    return part


def find_polarisation_part(part_number: str) -> PolarisationPart:
    """As ``get_polarisation_part``, but refuses a number that is not there.

    Raises
    ------
    ValueError
        If the catalogue has no such part.
    """
    part = get_polarisation_part(part_number)
    if part is None:
        raise ValueError(
            f"The catalogue has no wave plate, polariser or beam splitter cube {part_number!r}"
        )
    return part


def search_polarisation_parts(
    text: str = "",
    wavelengths_nm: Iterable[float] = (),
    kind: str | None = None,
) -> list[PolarisationPart]:
    """The parts with every word of ``text`` in their number, family or description, made for all
    of these wavelengths, and of this kind: a plate's ("half_wave_plate"...) or "cube", which
    includes the variable beam splitters. None: any kind."""
    words, wanted_nm = text.casefold().split(), list(wavelengths_nm)

    def fits(part: PolarisationPart) -> bool:
        numbers = f"{part.order_text} {part.part_number}{'/M' if part.has_metric else ''}"
        described = f"{numbers} {part.family} {part.description}".casefold()
        return (
            (kind is None or kind == kind_of(part))
            and all(word in described for word in words)
            and all(map(part.suits, wanted_nm))
        )

    return [part for part in load_polarisation_parts() if fits(part)]


def kind_of(part: PolarisationPart) -> str:
    """What the part is: "cube", or the kind of plate."""
    if part.cube is not None:
        return CUBE
    assert part.plate is not None  # a part is one or the other
    return part.plate.kind
