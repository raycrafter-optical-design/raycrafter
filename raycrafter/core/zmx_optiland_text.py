"""A ZMX text as RayCrafter gives it to Optiland's reader, and RayCrafter's glasses in what it
reads (Optiland 0.7.1).

RayCrafter reads a ZMX file with Optiland (the ZMX import, and the lenses of the catalogue),
but takes from the file text itself what Optiland reads in another way than RayCrafter needs.
``for_optiland`` makes three changes to the text, each in one function here:

- **Glasses** (``with_glass_numbers``). RayCrafter takes each glass by its name in the file and
  looks it up itself (``glass_catalogues``). Optiland's reader looks a catalogue glass up by its
  exact name in the catalogues the file lists (``GCAT``), as Zemax does, but its database lacks
  many of Zemax's glasses (SILICA in Zemax's MISC, LightPath's BD2, GERMANIUM in INFRARED,
  Schott's old K50 and BASF2). With no n_d and V_d on the ``GLAS`` line, as the vendors' files
  often have, or with OpticStudio's placeholder there (1.5, 40; from 0.7.1, evaluation#95), it
  refuses the file. So each ``GLAS`` line that names a glass RayCrafter has
  is given that glass's n_d and V_d; a placeholder beside a glass RayCrafter lacks too is made to
  look like a glass's own numbers, so that RayCrafter says which glass it is, or leaves it out if
  it is only the object's medium. The ZMX import, which traces Optiland's system (pupils,
  how far the rays reach), then gives each surface RayCrafter's own material of its glass, the
  bench's (``raycrafter_glasses``).
- **Pickups** (``without_pickups``). Optiland now applies Zemax's pickups (a curvature,
  thickness, conic, parameter or glass taken from another surface). The file holds each picked
  up value as Zemax solved it, which is what RayCrafter imports, and its unfolding renumbers
  the surfaces (``zmx_unfold``), which would point a pickup at the wrong one.
- **Fixed semi-diameters** (``without_fixed_semi_diameters``). Optiland now gives a surface
  with a fixed semi-diameter and no aperture of its own a round aperture of that radius
  wherever the media on its two sides differ: a wall into water too. RayCrafter decides itself
  where Zemax holds such a floating aperture (``zmx_import_surfaces.floating_aperture``, lens
  faces and curved mirrors, #223); in Optiland's system, traced only to see where the light
  goes, only the file's own apertures block rays, as on 0.6.3.

Optiland workaround, see ``optiland_fix.md`` ("Zemax reader (0.7.0): glasses, pickups and
fixed semi-diameters"). No Qt.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
from optiland.materials.base import BaseMaterial

from raycrafter.core.glass_catalogues import (
    DEFAULT_CATALOGUES,
    file_catalogues,
    find_glass,
    material_of,
    read_catalogue,
)
from raycrafter.core.materials import WATER, optiland_source
from raycrafter.core.prescription import model_glass_of_line
from raycrafter.core.zmx_errors import ZmxImportError

# The F, d and C lines (um), of n_d and V_d = (n_d - 1) / (n_F - n_C).
F_D_C_LINES_UM = np.array([0.4861327, 0.5875618, 0.6562725])
# For a material whose data do not reach the visible (germanium): the first of these its data
# reach gives its index, undispersed (V_d 0), only so that Optiland reads the file.
INFRARED_WAVELENGTHS_UM = np.array([1.0, 2.0, 4.0, 10.0])
# Optiland refuses a glass whose index is not above 1. Zemax's VACUUM (MISC) is just below, as its
# indices are relative to air (n_d 0.99973): it is written as this instead (#528).
VACUUM_LEAST_INDEX = 0.999
INDEX_WRITTEN_FOR_VACUUM = 1.000001
# OpticStudio's stand-in for the n_d and V_d of a catalogue glass, and a V_d just off it.
PLACEHOLDER_ND_VD = (1.5, 40.0)
ABBE_NUMBER_NOT_A_PLACEHOLDER = 40.001
WATER_NAMES = ("WATER", "H2O")  # as zmx_media.ZEMAX_WATER_NAMES (which imports the bench)
NOT_A_CATALOGUE_GLASS = ("MIRROR", "___BLANK", "MODEL")
_GLAS_LINE = re.compile(r"^(\s*)GLAS\s+(.*?)(\r?)$")
_SURFACE_LINE = re.compile(r"(?m)^SURF\s+\d+\s*$")


_FIXED_SEMI_DIAMETER = re.compile(r"(?m)^(\s*DIAM\s+\S+\s+)1\b")
_CURVATURE_PICKUP = re.compile(r"(?m)^(\s*CURV\s+\S+\s+)4\b")
_GLASS_PICKUP = re.compile(r"(?m)^(\s*GLAS\s+\S+\s+)2\b")
_PICKUP_LINE = re.compile(r"(?m)^\s*(PZUP|PKUP|PPAR)\b.*(\n|$)")


def for_optiland(zmx_text: str) -> str:
    """The text as Optiland is to read it: ``with_glass_numbers``, ``without_pickups`` and
    ``without_fixed_semi_diameters``."""
    return with_glass_numbers(without_fixed_semi_diameters(without_pickups(zmx_text)))


def without_pickups(zmx_text: str) -> str:
    """The text with no pickup: each value stays as the file holds it (as Zemax solved it).

    A curvature pickup (``CURV c 4 ...``) and a glass pickup (``GLAS name 2 ...``) lose their
    solve type; the pickup lines of a thickness (``PZUP``), a conic (``PKUP``) and a parameter
    (``PPAR``) go.
    """
    text = _PICKUP_LINE.sub("", zmx_text)
    text = _CURVATURE_PICKUP.sub(r"\g<1>0", text)
    return _GLASS_PICKUP.sub(r"\g<1>0", text)


def without_fixed_semi_diameters(zmx_text: str) -> str:
    """The text with every fixed semi-diameter (``DIAM r 1 ...``) made automatic (``DIAM r 0``).
    The stop's size (``FLOA``) is read either way."""
    return _FIXED_SEMI_DIAMETER.sub(r"\g<1>0", zmx_text)


def with_glass_numbers(zmx_text: str) -> str:
    """The text with each ``GLAS`` line that names a glass RayCrafter has given its n_d and V_d.

    The glass is found as ``file_glass`` finds it. A glass RayCrafter does not have keeps its
    numbers, but for OpticStudio's placeholder, with which Optiland would refuse the file before
    RayCrafter can (``_without_placeholder``). A mirror and a model glass (``___BLANK``, or the
    model flag set) are left as they are, but a model glass line with an index and no Abbe number,
    which Optiland would refuse, is given V_d 0 (undispersed): RayCrafter reads such a line itself
    (``immersion.object_medium``).
    """
    catalogues = _catalogues(zmx_text)
    lines = zmx_text.split("\n")
    for number, line in enumerate(lines):
        match = _GLAS_LINE.match(line)
        if match is None:
            continue
        words = match.group(2).split()
        if words[:1] == ["___BLANK"] and len(words) == 4:  # GLAS ___BLANK solve pickup n_d
            lines[number] = f"{match.group(1)}GLAS {' '.join(words)} 0{match.group(3)}"
        words = _catalogue_glass_words(line)
        if words is None:
            continue
        numbers = glass_numbers(words[0], catalogues) or _without_placeholder(words)
        if numbers is None:
            continue
        words += ["0"] * (3 - len(words))  # name, solve, pickup surface
        words[3:5] = [repr(value) for value in numbers]
        lines[number] = f"{match.group(1)}GLAS {' '.join(words)}{match.group(3)}"
    return "\n".join(lines)


def _without_placeholder(glass_words: list[str]) -> tuple[float, float] | None:
    """The n_d and V_d to write for a glass RayCrafter does not have, where its line (the words
    after ``GLAS``) has OpticStudio's placeholder; None to leave the line as it is."""
    try:
        numbers = tuple(float(word.replace(",", ".")) for word in (glass_words[3], glass_words[4]))
    except (IndexError, ValueError):
        return None
    if numbers != PLACEHOLDER_ND_VD:
        return None
    return PLACEHOLDER_ND_VD[0], ABBE_NUMBER_NOT_A_PLACEHOLDER


def raycrafter_glasses(zmx_text: str) -> dict[int, BaseMaterial]:
    """RayCrafter's material of the glass after each surface of a ZMX text, where the text
    names a glass RayCrafter has (``file_glass``; a glass picked up by its name too) or gives a
    model glass, by the surface's place in the text (the object 0), as Optiland numbers the
    surfaces it reads.

    Raises
    ------
    ZmxImportError
        For a model glass whose numbers cannot be read or describe no glass (but the object's
        medium, which the import may leave out).
    """
    # Imported here: optic_builder needs the bench's modules, which import this one's users.
    from raycrafter.core.optic_builder import glass

    catalogues = _catalogues(zmx_text)
    found: dict[int, BaseMaterial] = {}
    for place, block in enumerate(_SURFACE_LINE.split(without_pickups(zmx_text))[1:]):
        for line in block.splitlines():
            try:
                model_name = model_glass_of_line(line)
            except ValueError as error:
                if place == 0:  # the object's medium: zmx_import_media reads it, or leaves it
                    break
                raise ZmxImportError(f"The glass after surface {place}: {error}.") from error
            if model_name is not None:
                found[place] = glass(model_name)
                break
            words = _catalogue_glass_words(line)
            if words is not None:
                material = file_glass(words[0], catalogues)
                if material is not None:
                    found[place] = material
                break
    return found


def glass_numbers(name: str, catalogues: tuple[str, ...] = ()) -> tuple[float, float] | None:
    """n_d and V_d of the glass a ZMX file names (``file_glass``); None if RayCrafter does not
    have the glass.

    A material whose data do not cover the F to C lines (germanium, LightPath's BD2) gets its
    index at the first of ``INFRARED_WAVELENGTHS_UM`` they cover, and V_d 0 (Optiland then
    makes it undispersed), only so that Optiland reads the file. So does one without
    dispersion there. Vacuum, whose index is just below 1, which Optiland refuses, gets one just
    above, and V_d 0.
    """
    material = file_glass(name, catalogues)
    if material is None:
        return None
    # Optiland offers no public way to ask a formula's range (optiland_fix.md, as glass_path).
    low_um, high_um = getattr(material, "_formula_wavelength_range", None) or (0.0, np.inf)
    if not (low_um <= F_D_C_LINES_UM[0] and F_D_C_LINES_UM[-1] <= high_um):
        inside = [value for value in INFRARED_WAVELENGTHS_UM if low_um <= value <= high_um]
        index = _index(material, inside[0] if inside else float(low_um))
        return (index, 0.0) if index > 1.0 else None
    index_f, index_d, index_c = _indices(material, F_D_C_LINES_UM)
    if VACUUM_LEAST_INDEX < index_d <= 1.0:
        return INDEX_WRITTEN_FOR_VACUUM, 0.0
    if not index_d > 1.0:
        return None
    dispersion = index_f - index_c
    abbe_d = (index_d - 1.0) / dispersion if dispersion > 0 else 0.0
    return index_d, abbe_d


def file_glass(name: str, catalogues: tuple[str, ...] = ()) -> BaseMaterial | None:
    """RayCrafter's material for a glass a ZMX file names; None if it has none.

    Found by exact name in the file's catalogues (``catalogues``), in their order, as the ZMX
    import finds it (``zmx_import_catalogue.catalogue_glass_name``), else in
    ``DEFAULT_CATALOGUES``, as the bench finds a lens's glass (the ZMX import then refuses it
    itself, with its own message). Water and the media RayCrafter has its own data for are
    RayCrafter's, whatever the catalogues.
    """
    if name.upper() in WATER_NAMES or optiland_source(name) is not None:
        from raycrafter.core.optic_builder import glass  # see raycrafter_glasses

        return glass(WATER if name.upper() in WATER_NAMES else name.upper())
    entry = find_glass(name, catalogues) or find_glass(name, DEFAULT_CATALOGUES)
    return None if entry is None else material_of(entry)


def _catalogues(zmx_text: str) -> tuple[str, ...]:
    """The text's catalogues (``GCAT``), a renamed one of a maker read as the maker's."""
    return tuple(read_catalogue(name) for name in file_catalogues(zmx_text))


def _catalogue_glass_words(line: str) -> list[str] | None:
    """The words after ``GLAS`` of a line naming a catalogue glass; None for any other line (a
    mirror, a model glass, a glass picked up from another surface)."""
    words = line.split()
    if words[:1] != ["GLAS"] or len(words) < 2 or words[1].upper() in NOT_A_CATALOGUE_GLASS:
        return None
    solve = words[2] if len(words) > 2 else "0"
    return None if solve in ("1", "2") else words[1:]


def _indices(material: BaseMaterial, wavelengths_um: np.ndarray) -> list[float]:
    """The material's indices; NaN where its data do not reach."""
    return [_index(material, float(wavelength_um)) for wavelength_um in wavelengths_um]


def _index(material: BaseMaterial, wavelength_um: float) -> float:
    """The material's index at one wavelength; NaN where its data do not reach."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")  # Optiland warns outside a material's data
        try:
            return float(np.ravel(material.n(wavelength_um))[0])
        except (ValueError, IndexError):
            return float("nan")
