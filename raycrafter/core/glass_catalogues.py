"""Which glass a name means: Zemax's glass catalogues, searched in order, by exact name (#216, #213).

Zemax looks a glass up by its exact name in the catalogues a file lists (``GCAT``), in that
order, and uses the formula and coefficients of the catalogue's entry. RayCrafter does the
same, with these data:

- Optiland's database holds the catalogues of most makers (Schott, Ohara, Hoya, Hikari,
  Sumita, CDGM, ...), from refractiveindex.info. Where it has a glass under the name, its data
  are Zemax's to 2e-7 (checked for Schott, Ohara, Hoya, Hikari, Sumita and CDGM against Zemax's
  own catalogue files, but for the few glasses shipped below, #221).
- ``material_data/zemax_glass/<CATALOGUE>.json`` holds what Optiland lacks or has different:
  entries of Zemax's catalogue files, copied with their formulas and coefficients by
  ``scripts/make_zemax_glass_data.py``. They are Schott's and Sumita's old names (BK7, SF3,
  K50, LASFN8, ...) and B270, whose data in Optiland is a four-digit table 8e-5 away from
  Zemax's (#216); Hoya's old names (FD10); the formulas of Zemax's MISC, INFRARED and RPO
  catalogues (SILICA, SAPPHIRE, IG6, ...); newer Ohara, CDGM and Sumita glasses, and six whose data in
  Optiland are not Zemax's (K-GIR79 by 0.0035, K-SFLDn3, L-LAH85, H-LAK67, H-ZLAF56B, F4GTI,
  #221); and the CORNING, LIGHTPATH, HERAEUS, VITAL and
  BIREFRINGENT catalogues (C79-80, LightPath's moulding glasses D-ZK3M, ECO550, ..., INFRASIL,
  sapphire as AL2O3), which Optiland lacks by those names (#144). A birefringent crystal is
  traced with its entry's index (AL2O3 ordinary, AL2O3-E extraordinary), as on a Zemax surface
  that is not birefringent. A shipped entry comes before Optiland's of the same catalogue.

A name that no catalogue has is not given to another glass: it has no data here, and
``find_glass`` says so by returning None (#213, where SF3 had become LASF35 by its name's
likeness). A glass the bench holds is only a name, so ``DEFAULT_CATALOGUES`` is the order a name is
searched in when no file says otherwise; ``zmx_import`` refuses a glass whose name would mean
another glass there than in its file's order.

The material is Optiland's ``Material`` (so that its Zemax writer names the glass), made
without Optiland's own search by name, which takes the nearest name when there is no exact one
and chooses among equal ones in an order that depended on the machine
(optiland_fix.md, "A glass name is taken for the nearest name").
It has no Qt code.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from importlib import resources
from itertools import pairwise
from pathlib import Path

import numpy as np
from optiland.materials import Material, MaterialFile
from optiland.materials.material_spec import MatchPolicy
from optiland.materials.registry import MaterialRegistry

SHIPPED_FOLDER = Path(__file__).parent / "material_data" / "zemax_glass"

# The order a name is searched in when nothing says otherwise: Zemax's most used catalogues
# first. A name that two catalogues share (F2 is Schott's, Hikari's and CDGM's) is the first's.
DEFAULT_CATALOGUES = (
    "SCHOTT",
    "OHARA",
    "HOYA",
    "HIKARI",
    "SUMITA",
    "CDGM",
    "MISC",
    "INFRARED",
    "RPO",
    "CORNING",
    "LZOS",
    "LIGHTPATH",
    "NSG",
    # Added with their data (#144); last, so that they take no name from those above.
    "HERAEUS",
    "VITAL",
    "BIREFRINGENT",
)
# Optiland's folders of the glass makers that are catalogues of Zemax's. (Its "misc", "ami",
# "barberini" and "vitron" folders are not Zemax's MISC and the like, so they are left out.)
_OPTILAND_FOLDERS = {
    "schott": "SCHOTT",
    "ohara": "OHARA",
    "hoya": "HOYA",
    "hikari": "HIKARI",
    "sumita": "SUMITA",
    "cdgm": "CDGM",
    "corning": "CORNING",
    "lzos": "LZOS",
    "lightpath": "LIGHTPATH",
    "nsg": "NSG",
}


@dataclass(frozen=True)
class GlassEntry:
    """A glass of a catalogue: where its data are.

    Attributes
    ----------
    catalogue : str
        Zemax's name of the catalogue (``SCHOTT``).
    name : str
        The glass's name as the catalogue spells it.
    optiland_file : str or None
        Path of its file in Optiland's database, relative to the database folder.
    record : dict or None
        Its data in refractiveindex.info's file layout, if RayCrafter ships them.
    """

    catalogue: str
    name: str
    optiland_file: str | None = None
    record: dict | None = None


def catalogue_name(text: str) -> str:
    """A catalogue as ``GCAT`` or a user may write it: in capitals, without ``.AGF``."""
    name = text.strip().upper()
    return name[: -len(".AGF")] if name.endswith(".AGF") else name


def file_catalogues(zmx_text: str) -> tuple[str, ...]:
    """The glass catalogues a ZMX file lists (its ``GCAT`` line), in the file's order; empty
    if it lists none."""
    for line in zmx_text.splitlines():
        words = line.split()
        if words[:1] == ["GCAT"]:
            return tuple(catalogue_name(word) for word in words[1:])
    return ()


def known_catalogues() -> tuple[str, ...]:
    """Every catalogue name RayCrafter has a meaning for."""
    return tuple(dict.fromkeys((*DEFAULT_CATALOGUES, *_OPTILAND_FOLDERS.values())))


def read_catalogue(name: str) -> str:
    """The catalogue a ``GCAT`` name stands for. A known name is itself. A dated or suffixed
    variant of a maker's catalogue (``OHARA-2018-10-19``, ``SUMITA_NEW``, as Zemax users rename
    AGF files) is that maker's: the name must start with a known catalogue and go on with ``-``,
    ``_``, a space or digits. Any other name is returned unchanged (and has no data)."""
    name = catalogue_name(name)
    known = known_catalogues()
    if name in known:
        return name
    # The longest first, so that a name that starts with two makers' names is the longer one's.
    for maker in sorted(known, key=len, reverse=True):
        rest = name[len(maker) :]
        if name.startswith(maker) and rest and (rest[0] in "-_ " or rest[0].isdigit()):
            return maker
    return name


@functools.cache
def _shipped(catalogue: str) -> dict[str, GlassEntry]:
    """The glasses RayCrafter ships for a catalogue, by name in capitals."""
    path = SHIPPED_FOLDER / f"{catalogue}.json"
    if not path.is_file():
        return {}
    glasses = json.loads(path.read_text(encoding="utf-8"))["glasses"]
    return {name.upper(): GlassEntry(catalogue, name, record=glasses[name]) for name in glasses}


@functools.cache
def _in_optiland(catalogue: str) -> dict[str, GlassEntry]:
    """The glasses Optiland's database has for a catalogue, by name in capitals. Where it lists
    a name twice, the first is taken."""
    table = MaterialRegistry.instance().built_in_df
    glasses: dict[str, GlassEntry] = {}
    for group, filename in zip(table["group"], table["filename"]):
        parts = filename.split("/")
        if group != "glass" or _OPTILAND_FOLDERS.get(parts[1]) != catalogue:
            continue
        name = Path(filename).stem
        glasses.setdefault(name.upper(), GlassEntry(catalogue, name, optiland_file=filename))
    return glasses


def catalogue_glasses(catalogue: str) -> dict[str, GlassEntry]:
    """Every glass RayCrafter has data for in a catalogue, by name in capitals: Optiland's, and
    those RayCrafter ships, which come first."""
    return {**_in_optiland(catalogue), **_shipped(catalogue)}


def find_glass(name: str, catalogues: tuple[str, ...] = DEFAULT_CATALOGUES) -> GlassEntry | None:
    """The glass of this exact name (capitals do not matter) in the first catalogue that has it;
    None if none does. A catalogue RayCrafter has no data for is passed over."""
    wanted = name.strip().upper()
    for catalogue in catalogues:
        entry = catalogue_glasses(catalogue_name(catalogue)).get(wanted)
        if entry is not None:
            return entry
    return None


def unknown_glass_message(name: str, catalogues: tuple[str, ...] = DEFAULT_CATALOGUES) -> str:
    """What to tell the user of a glass that ``find_glass`` did not find."""
    return (
        f"The glass {name} is in none of the catalogues searched ({', '.join(catalogues)}): "
        "RayCrafter has no data for it, and does not use another glass's"
    )


# ------------------------------------------------------------------ Optiland's material


class _CatalogueGlass(Material):
    """Optiland's ``Material`` for a glass of a catalogue, made without Optiland's search.

    Optiland's ZMX writer names a ``Material`` (writing a bare ``MaterialFile`` as a model
    glass), and its ``Material.__init__`` looks the name up, which is what this avoids: the
    entry is already chosen. Optiland workaround, see optiland_fix.md ("A glass name is
    taken for the nearest name"). The data are read from the file Optiland has, or are those
    RayCrafter ships, with each table's rows put in order (``rows_in_order``).
    """

    def __init__(self, entry: GlassEntry) -> None:
        self.name = entry.name
        self.reference = None
        self.min_wavelength = None
        self.max_wavelength = None
        self._catalog = entry.catalogue.lower()
        self._match_policy = MatchPolicy.STRICT
        self.robust = False
        self.material_data: dict = {}
        self._entry = entry
        if entry.optiland_file is not None:
            database = resources.files("optiland.database").joinpath("data-nk")
            filename = str(database.joinpath(*entry.optiland_file.split("/")))
        else:
            filename = f"{entry.catalogue}/{entry.name}"  # only a label: the data are in memory
        MaterialFile.__init__(self, filename)

    def _read_file(self) -> dict:
        data = self._entry.record if self._entry.record is not None else super()._read_file()
        # New dictionaries: the entry's record and Optiland's parsed file are shared.
        blocks = [
            {**block, "data": rows_in_order(block["data"])} if "data" in block else block
            for block in data["DATA"]
        ]
        return {**data, "DATA": blocks}


def rows_in_order(table: str) -> str:
    """A table of n or k against wavelength without slips that need no guess to put right.

    Optiland refuses a table whose wavelengths do not increase from row to row. A few glasses of
    its database have a row written twice (L-BAL35P and Hikari's NIFS and NICF glasses, k at
    0.37 um) or one row out of its place (LZOS's CTK8 and OF1, n). A row carries its own
    wavelength, so the copy is dropped and the rows are sorted; no value changes. Optiland
    workaround, see optiland_fix.md ("Glass tables with a row twice or out of its place").

    Parameters
    ----------
    table : str
        The table in refractiveindex.info's layout: a row a line, the wavelength first.

    Returns
    -------
    str
        The table in order. It is returned as it was if it is in order already, or if it has two
        different values at one wavelength (VC78_MOLD, #535): which is right is not guessed.
    """
    rows = [
        tuple(float(word) for word in line.split()) for line in table.splitlines() if line.strip()
    ]
    wavelengths_um = [row[0] for row in rows]
    if all(first < second for first, second in pairwise(wavelengths_um)):
        return table
    distinct_rows = sorted(set(rows))
    if len({row[0] for row in distinct_rows}) < len(distinct_rows):
        return table
    return "\n".join(" ".join(repr(number) for number in row) for row in distinct_rows) + "\n"


def material_of(entry: GlassEntry) -> Material:
    """The Optiland material of a glass found by ``find_glass``."""
    material = _CatalogueGlass(entry)
    silence_missing_absorption(material)
    return material


def silence_missing_absorption(material: MaterialFile) -> None:
    """Keep Optiland from printing that a material has no absorption data.

    Tracing a glass without them (CaF2, MgF2) makes Optiland print a warning to standard output,
    once for each material, which would corrupt the channel agents talk to RayCrafter on.
    Optiland has no public way to stop it, so the warning is marked as already printed. Optiland
    workaround, see optiland_fix.md ("A missing k is printed to standard output").
    """
    material._k_warning_printed = True


def has_formula(material: MaterialFile) -> bool:
    """True if a material's index follows a formula, not a table of measured points (which has
    no coefficients)."""
    return len(material.coefficients) > 0


def formula_range_um(material: MaterialFile) -> tuple[float, float] | None:
    """The wavelengths (um) a material's dispersion formula was fitted over; None if it has no
    formula, or its data do not say."""
    return material.spectral_range("n") if has_formula(material) else None


def index_difference(first: GlassEntry, second: GlassEntry) -> float:
    """The largest difference between the indices of two entries at the F, d and C lines: how
    far apart two catalogues' glasses of one name are (0 for the same entry)."""
    if first == second:
        return 0.0
    wavelengths_um = np.array([0.4861, 0.5876, 0.6563])
    first_index, second_index = (
        np.ravel(material_of(entry).n(wavelengths_um)) for entry in (first, second)
    )
    return float(np.abs(first_index - second_index).max())
