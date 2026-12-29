"""The materials RayCrafter offers by name for parts it makes itself, such as windows (#185).

A surface names the material behind it (``LensSurface.material_after``), and
``optic_builder.glass`` loads it from Optiland's database. Most names are looked up there as
they are. A few materials have several data sets in that database, and the one Optiland picks
by name is not the best: those are given here with the data set to use
(``optiland_source``). For example Optiland's "diamond" is a table of measurements (Phillip
and Taft 1964) from which the dispersion comes out wrong (Abbe number 65.6 instead of 55.3),
so RayCrafter uses Peter's dispersion formula (1923) for it. Water is Daimon and Masumura's
formula at 20 °C (Optiland's pick, a table, gives an Abbe number of 73 instead of 55.8).
Optiland has no index data for immersion oils: Cargille's are shipped as formula files
(``material_data``), and a generic oil is a model glass with the numbers of ISO 8036.

The media that may fill a gap (#186) are offered as ``IMMERSION_MEDIA``; air is the default. A
gap may also hold any glass of the catalogues (``glass_catalogues``), by its name, or a window
material (#200): glass that runs up to the image, or an object in glass (``check_medium``).

A custom material, given by its index and Abbe number, is a model glass
(``prescription.model_glass_name``). It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from raycrafter.core.glass_catalogues import find_glass
from raycrafter.core.prescription import (
    D_LINE,
    E_LINE,
    model_glass_line,
    model_glass_name,
    model_glass_numbers,
    model_glass_offset,
)

AIR = "air"
DIAMOND = "DIAMOND"
WATER = "WATER"
GLYCEROL = "GLYCEROL"
CARGILLE_LDF = "CARGILLE-LDF"
CARGILLE_FF = "CARGILLE-FF"
# Immersion oil to ISO 8036 (type F): n_e 1.5180 and V_e 44 at 23 °C, the middle of its range.
ISO_OIL = model_glass_name(1.518, 44.0, E_LINE)
MATERIAL_DATA_FOLDER = Path(__file__).parent / "material_data"


@dataclass(frozen=True)
class MaterialSource:
    """Where a material's data are: a name and data set in Optiland's database, or a file in
    refractiveindex.info's format that RayCrafter ships."""

    optiland_name: str = ""
    reference: str = ""
    file: Path | None = None


@dataclass(frozen=True)
class NamedMaterial:
    """A material offered by name.

    Attributes
    ----------
    name : str
        What a surface calls it (as Zemax and the lens catalogues do, where they know it).
    label : str
        What the user is shown.
    note : str
        Anything the user should know about its data; empty if nothing.
    """

    name: str
    label: str
    note: str = ""


# Materials whose data are not the set Optiland picks by name.
_OPTILAND_SOURCES = {
    DIAMOND: MaterialSource("C", "Peter"),  # Peter 1923, a formula fitted from 226 to 760 nm
    WATER: MaterialSource("H2O", "Daimon-20.0C"),  # a formula fitted from 182 to 1129 nm
    GLYCEROL: MaterialSource("glycerol", "Gupta"),  # a formula fitted from 400 to 710 nm
    CARGILLE_LDF: MaterialSource(file=MATERIAL_DATA_FOLDER / "cargille_type_ldf.yml"),
    CARGILLE_FF: MaterialSource(file=MATERIAL_DATA_FOLDER / "cargille_type_ff.yml"),
}

# The crystals of wave plates and polarisers (#592): name -> the material of its ordinary and of its
# extraordinary ray.
QUARTZ, MGF2_CRYSTAL = "quartz", "magnesium fluoride"
CRYSTALS = {QUARTZ: ("QUARTZ-O", "QUARTZ-E"), MGF2_CRYSTAL: ("MGF2-O", "MGF2-E")}
CALCITE_E = "CALCITE-E"
_OPTILAND_SOURCES |= {
    "QUARTZ-O": MaterialSource("SiO2", "Ghosh-o"),
    "QUARTZ-E": MaterialSource("SiO2", "Ghosh-e"),  # Ghosh 1999: 198 to 2053 nm
    "MGF2-O": MaterialSource("MgF2", "Dodge-o"),
    "MGF2-E": MaterialSource("MgF2", "Dodge-e"),  # Dodge 1984: 200 to 7000 nm
    CALCITE_E: MaterialSource("CaCO3", "Ghosh-e"),  # Ghosh 1999: 204 to 2172 nm
}

# Materials whose absorption comes from another data set than their index. Daimon's water
# formula has no absorption; Hale and Querry's tables (1973, 0.2 to 200 um) have it.
_ABSORPTION_SOURCES = {
    WATER: MaterialSource("H2O", "Hale"),
}

# The window materials, in the order offered. The names are those the lens catalogues use.
WINDOW_MATERIALS = (
    NamedMaterial("N-BK7", "N-BK7"),
    NamedMaterial("SILICA", "UV fused silica"),
    NamedMaterial("B270", "B270"),
    NamedMaterial("BOROFLOAT33", "Borofloat 33"),
    NamedMaterial(
        "SAPPHIRE",
        "Sapphire",
        "Sapphire is birefringent: the index of the ordinary ray is used.",
    ),
    NamedMaterial("CAF2", "Calcium fluoride"),
    NamedMaterial(
        DIAMOND,
        "Diamond",
        "Diamond's dispersion formula (Peter 1923) was fitted from 226 to 760 nm.",
    ),
)

# The glasses of a beam splitter cube (#592), in the order offered: what catalogue cubes are mostly
# made of.
CUBE_MATERIALS = (
    NamedMaterial("N-BK7", "N-BK7"),
    NamedMaterial("N-SF1", "N-SF1"),
    NamedMaterial("SILICA", "UV fused silica"),
)


# The media that may fill a gap, in the order offered. Air first: the default.
IMMERSION_MEDIA = (
    NamedMaterial(AIR, "Air"),
    NamedMaterial(WATER, "Water", "Water at 20 °C (Daimon and Masumura 2007)."),
    NamedMaterial(
        ISO_OIL,
        "Immersion oil (ISO 8036)",
        "A generic microscope immersion oil: n_e 1.518, V_e 44 at 23 °C (the standard allows "
        "V_e 39 to 49); its dispersion is estimated from these two numbers.",
    ),
    NamedMaterial(
        CARGILLE_LDF,
        "Cargille Type LDF oil",
        "Cargille's formula at 23 °C, fitted from 486 to 656 nm.",
    ),
    NamedMaterial(
        CARGILLE_FF,
        "Cargille Type FF oil",
        "Cargille's formula at 23 °C, fitted from 486 to 656 nm.",
    ),
    NamedMaterial(GLYCEROL, "Glycerol", "Glycerol (Gupta et al. 2022), fitted from 400 to 710 nm."),
)
# Media of the glass catalogues that are not in the short list, but are named there in capitals.
OTHER_MEDIA = (NamedMaterial("SEAWATER", "Sea water"),)
# What wave plates and polarisers are made of beside glass (#592)
PLATE_MATERIALS = (
    *WINDOW_MATERIALS,
    NamedMaterial("QUARTZ-O", "Crystal quartz", "The index of the ordinary ray is used."),
    NamedMaterial("MGF2-O", "Magnesium fluoride", "The index of the ordinary ray is used."),
    NamedMaterial(
        CALCITE_E, "Calcite", "The index of the extraordinary ray, which a Glan prism passes."
    ),
)

_NAMED_MATERIALS = PLATE_MATERIALS + CUBE_MATERIALS + IMMERSION_MEDIA + OTHER_MEDIA


def optiland_source(name: str) -> MaterialSource | None:
    """The data set to load for a material; None to let Optiland look the name up itself."""
    return _OPTILAND_SOURCES.get(name.upper())


def absorption_source(name: str) -> MaterialSource | None:
    """Where a material's absorption data are, if not with its index; None if they are."""
    return _ABSORPTION_SOURCES.get(name.upper())


def material_label(name: str) -> str:
    """What the user is shown for a material: its label, or the numbers of a custom one."""
    for material in _NAMED_MATERIALS:
        if material.name == name:
            return material.label
    numbers = model_glass_numbers(name)
    if numbers is not None:
        line = model_glass_line(name)
        index, abbe = numbers
        offset = model_glass_offset(name)
        offset_text = f", dPgF {offset:g}" if offset else ""
        return f"Custom (n{line} {index:g}, V{line} {abbe:g}{offset_text})"
    return name


def material_in_text(name: str) -> str:
    """A material's label as it reads inside a sentence: "water", but the name of a glass
    ("N-BK7") and "Custom (nd 1.45, Vd 60)", whose capitals name its lines, stay as they are."""
    label = material_label(name)
    is_own_label = any(name == medium.name for medium in IMMERSION_MEDIA + OTHER_MEDIA)
    if not is_own_label or model_glass_numbers(name) is not None:
        return label
    return label[0].lower() + label[1:]


def material_note(name: str) -> str:
    """Anything the user should know about a material's data; empty if nothing."""
    for material in _NAMED_MATERIALS:
        if material.name == name:
            return material.note
    return ""


def named_material(text: str) -> str:
    """The name of the material or medium that ``text`` means: its name or its label, in any
    case ("water", "Water" and "WATER" are all WATER). Other text is returned as it is, for
    the checks (``check_medium``, ``windows.check_spec``) to refuse or accept."""
    wanted = text.strip().casefold()
    for material in _NAMED_MATERIALS:
        if wanted in (material.name.casefold(), material.label.casefold()):
            return material.name
    return text


def resolve_material(
    name: str | None,
    refractive_index: float | None = None,
    abbe_number: float | None = None,
    line: str | None = None,
) -> str | None:
    """The material a script or agent asked for: a named one, or a custom one given by its
    index and Abbe number (a model glass, see ``prescription.model_glass_name``).

    Parameters
    ----------
    name : str or None
        A material offered by name (``named_material`` accepts its label too); None if the
        numbers give a custom one, or to leave the material as it is.
    refractive_index, abbe_number : float or None
        A custom material's index and Abbe number at ``line``; both or neither.
    line : str or None
        ``"d"`` (the default) or ``"e"``: where the two numbers are given. Only with them.

    Returns
    -------
    str or None
        The material's name; None only if nothing was asked for.

    Raises
    ------
    ValueError
        If a name and numbers are both given, only one number is, ``line`` has no numbers
        to go with, or the numbers describe no glass.
    """
    if refractive_index is None and abbe_number is None:
        if line is not None:
            raise ValueError("The line (d or e) goes with a refractive index and an Abbe number")
        return None if name is None else named_material(name)
    if name is not None:
        raise ValueError(
            "Give a material by name, or by refractive index and Abbe number, not both"
        )
    if refractive_index is None or abbe_number is None:
        raise ValueError("A custom material needs both a refractive index and an Abbe number")
    return model_glass_name(refractive_index, abbe_number, D_LINE if line is None else line)


def check_medium(name: str) -> str:
    """The name a gap holds this medium by; refuse one RayCrafter has no data for.

    A medium is one of ``IMMERSION_MEDIA``, a window material, a custom one (a model glass) or
    any glass of the catalogues, whose name is returned as its catalogue spells it ("n-bk7" is
    N-BK7), so that one glass is one medium.

    Raises
    ------
    ValueError
        If the name is none of these.
    """
    if any(name == material.name for material in _NAMED_MATERIALS):
        return name
    if model_glass_numbers(name) is not None:
        return name
    glass = find_glass(name)
    if glass is None:
        raise ValueError(
            f"{name} is not a medium RayCrafter offers, nor a glass of the catalogues it has"
        )
    return glass.name
