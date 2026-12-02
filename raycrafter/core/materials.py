"""The materials RayCrafter offers by name for parts it makes itself, such as windows (#185).

A surface names the material behind it (``LensSurface.material_after``), and
``optic_builder.glass`` loads it from Optiland's database. Most names are looked up there as
they are. A few materials have several data sets in that database, and the one Optiland picks
by name is not the best: those are given here with the data set to use
(``optiland_source``). For example Optiland's "diamond" is a table of measurements (Phillip
and Taft 1964) from which the dispersion comes out wrong (Abbe number 65.6 instead of 55.3),
so RayCrafter uses Peter's dispersion formula (1923) for it.

A custom material, given by its index and Abbe number, is a model glass
(``prescription.model_glass_name``). It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

from raycrafter.core.prescription import model_glass_line, model_glass_numbers

DIAMOND = "DIAMOND"


@dataclass(frozen=True)
class MaterialSource:
    """Where in Optiland's database a material's data are: its name there and the data set."""

    optiland_name: str
    reference: str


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


def optiland_source(name: str) -> MaterialSource | None:
    """The data set to load for a material; None to let Optiland look the name up itself."""
    return _OPTILAND_SOURCES.get(name.upper())


def has_own_data_set(name: str) -> bool:
    """True for a material whose data set RayCrafter chooses (``optiland_source``), so that
    the file's name is not the material's."""
    return optiland_source(name) is not None


def material_label(name: str) -> str:
    """What the user is shown for a material: its label, or the numbers of a custom one."""
    for material in WINDOW_MATERIALS:
        if material.name == name:
            return material.label
    numbers = model_glass_numbers(name)
    if numbers is not None:
        line = model_glass_line(name)
        index, abbe = numbers
        return f"Custom (n{line} {index:g}, V{line} {abbe:g})"
    return name


def material_note(name: str) -> str:
    """Anything the user should know about a material's data; empty if nothing."""
    for material in WINDOW_MATERIALS:
        if material.name == name:
            return material.note
    return ""
