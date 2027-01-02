"""Black-box lenses: surrogates of vendors' black-box Zemax files, listed under "Whitebox" (#266).

Some vendors give a lens only as a Zemax black box, which traces rays without showing what is
inside. A surrogate is a fit to rays Zemax traced through it: where each ray leaves the lens
body, and whether it gets through, over a stated beam and range of wavelengths
(``raycrafter.core.black_box``). The fits are made, and checked against Zemax, in the
evaluation repository (its issues #26 to #34), and gathered into the packaged file
``data/whitebox.json.gz`` by ``scripts/make_catalogs.py`` (``package``).

They are listed under the vendor "Whitebox", by the maker's name and part number, e.g.
"Thorlabs LSM54-850": a surrogate is a known model of the lens, not the part itself.

Example
-------
>>> from raycrafter.lenscatalog import whitebox
>>> entry = whitebox.load_lenses()["Thorlabs LSM54-850"]
>>> round(entry.focal_length, 1)
53.9
"""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    MICROSCOPE_OBJECTIVES,
    SCAN_LENSES,
    TUBE_LENSES,
    CatalogEntry,
    read_packaged_catalog,
)

if TYPE_CHECKING:
    from raycrafter.core.black_box import Surrogate

CATALOG_FILE_NAME = "whitebox.json.gz"
VENDOR_NAME = "Whitebox"
VENDOR_CODE = "WB"  # the short name shown on the bench
BEAM_EXPANDERS = "Beam expanders"  # the category of their groups, which no list of lenses shows
PER_SURFACE_APERTURES = True  # a box's two flat surfaces have their own sizes
BUILD_INPUT_PATH = "black_boxes"  # a folder of surrogate files, within the full catalogues

# Each packaged surrogate: who makes the real lens, its part number, and what kind of lens it
# is. A surrogate file names its source archive, not the part, so the build needs this.
KNOWN_BLACK_BOXES = {
    "Avocado": ("Pacific Optica", MICROSCOPE_OBJECTIVES, "Microscope objective"),
    "Cousa": ("Pacific Optica", MICROSCOPE_OBJECTIVES, "Microscope objective"),
    "FTH100-1064": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "LSM04-BB": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "LSM54-850": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "LSM54-1050": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "SL50-2P2": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "TL200-2P2": ("Thorlabs", TUBE_LENSES, "Tube lens"),
}

# Beam expanders that are bought as one part (#628), by magnification: the radius (mm) of the input
# and of the output lens, in the maker's files. Each comes with three coatings.
EXPANDER_RIMS_MM = {
    "GBE02": (6.35, 11.0),
    "GBE03": (6.35, 19.0),
    "GBE05": (6.35, 19.0),
    "GBE10": (4.0, 19.0),
    "GBE15": (4.0, 23.25),
    "GBE20": (4.0, 23.25),
}
# The range (nm) of each coating, and the least that a coated surface passes within it
EXPANDER_COATINGS_NM = {"A": (400.0, 650.0), "B": (650.0, 1050.0), "C": (1050.0, 1650.0)}
EXPANDER_SURFACE_PASSES = 0.995
EXPANDER_NAMES = tuple(f"{size}-{coating}" for size in EXPANDER_RIMS_MM for coating in "ABC")
# Their input and output groups, each a surrogate of its own because the focus ring changes the gap
# between them. The groups are never listed as lenses (``load_lenses``):
# ``core.beam_expander_parts`` places the two together. Each expander has a packaged file of its own,
# read when it is first used, as all of them together are larger than every other catalogue.
EXPANDER_GROUPS = {
    f"Thorlabs {name}": (f"Thorlabs {name} input group", f"Thorlabs {name} output group")
    for name in EXPANDER_NAMES
}
EXPANDER_OF_GROUP = {
    group: expander for expander, groups in EXPANDER_GROUPS.items() for group in groups
}
EXPANDER_FILE_NAME = "beam_expander_{}.json.gz"


# What the lens browser lists a box as, where its part number alone would not tell it from another
# model of the same lens: the Cousa is also there as its published lenses (``cousa``).
LISTED_NAMES = {"Pacific Optica Cousa": "Cousa (maker's black box)"}


@dataclass(frozen=True)
class BoxTransmission:
    """The share of the light a whole black box passes (0 to 1), as a table against wavelength
    (nm), with where it comes from. It is read at a wavelength by linear interpolation, and is
    unknown outside the table. A surrogate carries no loss data, so this is separate (#289)."""

    wavelengths_nm: tuple[float, ...]
    values: tuple[float, ...]
    source: str

    @property
    def range_nm(self) -> tuple[float, float]:
        """The wavelengths (nm) the table covers."""
        return self.wavelengths_nm[0], self.wavelengths_nm[-1]

    @property
    def is_flat(self) -> bool:
        """True if one value is taken for every wavelength."""
        return len(set(self.values)) == 1

    def at(self, wavelength_nm) -> np.ndarray:
        """The transmission at each wavelength (nm); NaN outside the table."""
        wavelengths = np.atleast_1d(np.asarray(wavelength_nm, dtype=float))
        low, high = self.range_nm
        passed = np.interp(wavelengths, self.wavelengths_nm, self.values)
        return np.where((wavelengths >= low) & (wavelengths <= high), passed, np.nan)


# The transmission of whole black boxes, by part number: only those with a published or measured
# value, or a limit their maker states, are here. Kept apart from the surrogates (``data/whitebox.json.gz``), which
# have none, and which are rebuilt from files that are not committed.
BOX_TRANSMISSION = {
    # 86 % of 910 nm light went through the whole objective (91 % at 532 nm, outside its range);
    # taken as flat over the fitted range. Rob, 2026-12-06 (#289). Zemax's own figure for the
    # vendor file, 47-48 %, looks like bare surfaces and is not used.
    "Pacific Optica Cousa": BoxTransmission(
        (800.0, 1300.0),
        (0.86, 0.86),
        "measured at 910 nm, Yu et al. 2024, Nature Methods (doi 10.1038/s41592-023-02098-1)",
    ),
    # Thorlabs gives only a limit (#628): each coated surface reflects under 0.5 % over the coating's
    # range. Each group is one lens (the output group a cemented achromat), so two such surfaces.
    # What the few mm of glass absorb is not known and not counted.
    **{
        f"Thorlabs {name} {group} group": BoxTransmission(
            EXPANDER_COATINGS_NM[name[-1]],
            (EXPANDER_SURFACE_PASSES**2, EXPANDER_SURFACE_PASSES**2),
            "from Thorlabs' limit for its coating, 0.5 % reflected at each of 2 surfaces; what the "
            "glass absorbs is not counted",
        )
        for name in EXPANDER_NAMES
        for group in ("input", "output")
    },
}


# The numerical aperture the maker states for a microscope objective, by part number (no vendor's
# file and no fit has it). Kept here for the same reason.
# - Cousa: NA 0.50 (pacificoptica.com/cousa, and Yu et al. 2024): 2 f NA is its 20 mm stop.
# - Avocado: NA 0.6, as its maker states; 2 f NA is the 20 mm beam of its file.
BOX_NUMERICAL_APERTURE = {"Pacific Optica Cousa": 0.5, "Pacific Optica Avocado": 0.6}


# The cover glass and the water behind it (mm) that a vendor's black box is corrected for, by part
# number. The real objective has a correction collar; its black box has it fixed at one setting.
# - Cousa: collar for 0 to 1 mm of glass (pacificoptica.com/cousa). Its file has 0.17 mm of BK7 and
#   0.35 mm of sea water behind the box, one configuration.
# - Avocado: its file has 0.17 mm of BK7 and 0.30 mm of sea water. Whether the real one has a collar
#   is not confirmed.
BOX_COLLAR_SETTING_MM = {
    "Pacific Optica Cousa": (0.17, 0.35),
    "Pacific Optica Avocado": (0.17, 0.30),
}


# The stop (semi-diameter, mm) a vendor's black-box file has on the box's input plane, by part
# number. A surrogate was fitted with it widened to the beam sampled (the stop's own radius plus
# a margin), so it holds the box's own clipping only; RayCrafter stops rays beyond this radius
# on the input plane as an aperture does (``BlackBoxInteraction``). Committed here, not in the
# packaged surrogates, which are rebuilt from files that are not committed. Rob, 2026-12-06:
# "We must clip" (#294).
# - Cousa: the vendor file's surface 1 ("Back Aperture plane", the stop, Float By Stop Size)
#   has a 10 mm semi-diameter circular clear aperture (9.99999999996 mm in the file).
# - LSM04-BB, LSM54-850, SL50-2P2: none. Their stop is the entrance pupil set by an Entrance
#   Pupil Diameter (4, 6 and 4 mm, so the stop is 2, 3 and 2 mm in semi-diameter) with no
#   clear aperture on it, and the fit was made at a wider pupil.
# - FTH100-1064, TL200-2P2: none, likewise. Their stops (6 and 10 mm in semi-diameter) are the
#   file's beam, with no clear aperture on them.
# - Avocado: none. Its stop is inside, between its two groups, and its maker's boxes stop the light
#   there themselves, so the fit holds it.
BOX_INPUT_STOP_MM = {"Pacific Optica Cousa": 10.0}


# The largest field angle (degrees) of the vendor's own file, where the fit was widened beyond it
# (``Surrogate.vendor_field_deg``, #575): between it and the fit's own the box is extrapolated. Not
# in the packaged surrogates, which hold only the field they were sampled to.
# - SL50-2P2: 11.5 degrees; the fit was sampled to 16.5, past the corner of a square scan (#575).
# - LSM54-1050: 14.5 degrees; the fit was sampled to 24, past most of where the lens cuts its beam.
# - LSM54-850: 14.5 degrees too; the fit goes to 21.
# - LSM04-BB: 10.6 degrees; the fit goes to 16.
# - TL200-2P2: images up to 11 mm from the axis, 3.15 degrees; the fit goes to 5.
# - Avocado: 4 degrees; the fit goes to 14.
# Not recorded: the FTH100-1064, whose file turns the light with scan mirrors and has no field angles,
# and the Cousa, whose file has fields to 3 degrees while the fit goes to 8.5.
BOX_VENDOR_FIELD_DEG = {
    "Thorlabs SL50-2P2": 11.5,
    "Thorlabs LSM54-1050": 14.5,
    "Thorlabs LSM54-850": 14.5,
    "Thorlabs LSM04-BB": 10.6,
    "Thorlabs TL200-2P2": 3.15,
    "Pacific Optica Avocado": 4.0,
}


# Boxes with the same optics in their vendor's files, and the wavelength (nm) that each is coated for
# by its name: a search shows one row for them (``one_of_each``).
SAME_OPTICS = ({"Thorlabs LSM54-850": 850.0, "Thorlabs LSM54-1050": 1050.0},)


# What a user should know of a box that its numbers do not show, by part number: the lens
# browser's tooltip and the agents' tools give it.
BOX_NOTES = {
    "Pacific Optica Avocado": (
        "Corrected for 0.17 mm of cover glass, with 0.30 mm of water behind it: this model has no "
        "correction collar to set it for another thickness. Its stop is inside, so a scanned beam stays "
        "centred if it turns about a point 9.9 mm behind the front of the optics, not at the front. It "
        "follows its maker's Zemax file, which is made for up to 4 degrees; the fit goes to 14. What the "
        "lens absorbs and reflects is not in this model."
    ),
    "Thorlabs LSM54-1050": (
        "At the widest angles the real lens may pass less light than shown. This model follows "
        "Thorlabs' Zemax file, which lets light out through 43 mm at the wide end; their drawing "
        "gives a clear aperture of 35.4 mm there. A 6 mm beam reaches past that from about 16 "
        "degrees; the file is made for up to 14.5 degrees. In Thorlabs' files this lens and the "
        "LSM54-850 have the same optics: Zemax's rays through the two are the same, and only the "
        "image plane is elsewhere, by 0.12 mm. The coatings are not in this model."
    ),
}


# How wide (half, mm) each box is drawn and listed, by part number, whatever the fit's range: a
# fit made over a wider field does not make the lens bigger, and the edge rays of so wide a
# range are ones the lens stops, where the fit's numbers mean nothing. Each holds the rays its
# box lets through at its middle wavelength (tested). It stops no light. A box not named here is drawn as wide as its
# fitted beam (``Surrogate.drawn_semi_aperture_mm``).
BOX_DRAWN_SEMI_APERTURE_MM = {
    "Pacific Optica Avocado": 23.648,  # the wider of its two groups, in its maker's file
    "Pacific Optica Cousa": 21.636,
    "Thorlabs LSM04-BB": 16.244,
    "Thorlabs LSM54-850": 22.647,
    "Thorlabs LSM54-1050": 21.5,  # its housing, and its aperture in the vendor's file
    "Thorlabs SL50-2P2": 14.588,
    "Thorlabs TL200-2P2": 24.979,
    **{
        f"Thorlabs {name} {group} group": rim_mm
        for name in EXPANDER_NAMES
        for group, rim_mm in zip(("input", "output"), EXPANDER_RIMS_MM[name[:5]], strict=True)
    },
}


@dataclass(frozen=True)
class InputStop:
    """A black box's stop on its input plane: its semi-diameter (mm) and how far the plane is
    behind the front of the box's body (mm, negative if in front of it)."""

    radius_mm: float
    behind_front_mm: float


def input_stop(part_number: str | None) -> InputStop | None:
    """The stop on a packaged black box's input plane, by its part number (a lens's
    ``black_box``); None if its vendor file has none, or for None (not a black box)."""
    if part_number is None or part_number not in BOX_INPUT_STOP_MM:
        return None
    radius_mm = BOX_INPUT_STOP_MM[part_number]
    return InputStop(radius_mm, -_record(part_number)["lens_front_z_mm"])


def input_stop_diameter_mm(part_number: str | None) -> float | None:
    """The diameter (mm) of the stop on a packaged black box's input plane; None if it has none
    (or is not a black box)."""
    stop = input_stop(part_number)
    return None if stop is None else 2.0 * stop.radius_mm


def transmission(part_number: str) -> BoxTransmission | None:
    """The measured transmission of a packaged black box; None if it has none (or is not one)."""
    return BOX_TRANSMISSION.get(part_number)


def numerical_aperture(part_number: str) -> float | None:
    """The NA the maker of a packaged black box states, on its sample side; None if none is."""
    return BOX_NUMERICAL_APERTURE.get(part_number)


def collar_setting_mm(part_number: str) -> tuple[float, float] | None:
    """The cover glass and water (mm) at which a box's correction collar is fixed, or None."""
    return BOX_COLLAR_SETTING_MM.get(part_number)


def short_name(part_number: str) -> str:
    """A black box's name without its maker: "Thorlabs SL50-2P2" is "SL50-2P2" and "Pacific
    Optica Cousa" is "Cousa". Any other name (a user's own box) is returned as it is."""
    for name, (maker, _kind, _description) in KNOWN_BLACK_BOXES.items():
        if part_number == f"{maker} {name}":
            return name
    return part_number


def is_packaged(part_number: str) -> bool:
    """True for a black box that comes with RayCrafter, whose sides are known by name
    (``side_names``); False for a user's own."""
    return short_name(part_number) in KNOWN_BLACK_BOXES


def side_names(part_number: str) -> tuple[str, str]:
    """What a black box's input and output sides are called: the side the light comes from when
    the box is used the way it was fitted, and the side it focuses to (#299). An objective:
    ("back aperture", "sample"); a scan lens: ("scan mirror", "focus"); a tube lens:
    ("objective", "image"); any other box: ("input", "output")."""
    name = short_name(part_number)
    kind = KNOWN_BLACK_BOXES[name][1] if name in KNOWN_BLACK_BOXES else None
    if kind == MICROSCOPE_OBJECTIVES:
        return "back aperture", "sample"
    if kind == SCAN_LENSES:
        return "scan mirror", "focus"
    if kind == TUBE_LENSES:
        return "objective", "image"
    return "input", "output"


def is_objective(part_number: str) -> bool:
    """True for the packaged black box of a microscope objective."""
    name = short_name(part_number)
    return name in KNOWN_BLACK_BOXES and KNOWN_BLACK_BOXES[name][1] == MICROSCOPE_OBJECTIVES


def is_tube_lens(part_number: str) -> bool:
    """True for the packaged black box of a tube lens."""
    name = short_name(part_number)
    return name in KNOWN_BLACK_BOXES and KNOWN_BLACK_BOXES[name][1] == TUBE_LENSES


def is_usually_flipped(part_number: str) -> bool:
    """True for a black box that goes on the bench flipped: a tube lens. It was fitted with the
    light coming from the objective, but RayCrafter's benches mostly scan a laser, where the
    light comes from the scan lens's focus and leaves towards the objective (Rob, 261224)."""
    return is_tube_lens(part_number)


def scan_mirror_distance_mm(part_number: str | None) -> float | None:
    """How far (mm) in front of a packaged scan lens's body its vendor puts the scan mirror:
    the box's input plane, where the vendor file has its stop. None for any other box or part.

    Parameters
    ----------
    part_number : str or None
        A lens's ``black_box``, or a part number.
    """
    if part_number is None or part_number not in _records():
        return None
    name = short_name(part_number)
    if name not in KNOWN_BLACK_BOXES or KNOWN_BLACK_BOXES[name][1] != SCAN_LENSES:
        return None
    return _record(part_number)["lens_front_z_mm"]


def is_microscope_objective(part_number: str) -> bool:
    """True for the black box of a microscope objective (not a scan lens, nor a user's own)."""
    name = short_name(part_number)
    return name in KNOWN_BLACK_BOXES and KNOWN_BLACK_BOXES[name][1] == MICROSCOPE_OBJECTIVES


def facing_text(part_number: str, reversed_round: bool) -> str:
    """Which side of a black box faces the light, in words: "back aperture side faces the
    light", or turned round (#299) "sample side faces the light"."""
    input_side, output_side = side_names(part_number)
    return f"{output_side if reversed_round else input_side} side faces the light"


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Every packaged black box is offered (as every vendor module must say)."""
    return None


@functools.cache
def _records() -> dict[str, dict]:
    """The packaged records, part number -> record, read once."""
    return read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]


@functools.cache
def _expander_records(expander: str) -> dict[str, dict]:
    """The packaged records of a beam expander's two groups, read once."""
    file_name = EXPANDER_FILE_NAME.format(expander.partition(" ")[2])
    return read_packaged_catalog(file_name)["lenses"]


def body(part_number: str) -> tuple[float, float]:
    """The box's body length (mm), from its front to its output plane, and its drawn
    semi-aperture (mm). ``core.placement`` makes its two flat surfaces from these."""
    record = _record(part_number)
    length_mm = record["output_plane_z_mm"] - record["lens_front_z_mm"]
    return length_mm, record["semi_aperture_mm"]


def _record(part_number: str) -> dict:
    """One packaged record; a KeyError that says which boxes there are if it is not one."""
    expander = expander_of(part_number)
    records = _records() if expander is None else _expander_records(expander)
    if part_number not in records:
        known = ", ".join(sorted(records))
        raise KeyError(f"There is no black box {part_number!r}; RayCrafter has {known}.")
    return records[part_number]


def entry_from_lens_record(part_number: str, lens_record: dict) -> CatalogEntry:
    """Make a CatalogEntry from one packaged black box (without reading its fit)."""
    low_nm, high_nm = lens_record["wavelength_range_nm"]
    return CatalogEntry(
        part_number=part_number,
        zmx_text="",  # no prescription: ``core.placement`` makes its surfaces from ``body``
        semi_aperture=lens_record["semi_aperture_mm"],
        focal_length=lens_record["focal_length_mm"],
        category=lens_record["category"],
        family=lens_record["family"],
        coating=COATING_NOT_STATED,
        vendor=VENDOR_NAME,
        coating_range_nm=(low_nm, high_nm),  # it is listed only for beams the fit covers
        gaps_nm=_gaps_nm(lens_record),
        description=lens_record["description"],
        per_surface_apertures=PER_SURFACE_APERTURES,
        short_name=LISTED_NAMES.get(part_number, part_number),
        provenance="black-box",
        notes=BOX_NOTES.get(part_number, ""),
    )


def _gaps_nm(lens_record: dict) -> tuple[tuple[float, float], ...]:
    """The gaps (nm) between the wavelength bands a surrogate was fitted in, which it refuses
    (``core.black_box.Band``; format version 2, #299); none for a file of one band, or of bands
    that meet (Cousa's, at 780 nm). A file of too few wavelengths to interpolate between (the
    FTH100-1064's three) works only at those, so there is a gap between each and the next."""
    # Imported here, as in ``surrogate``
    from raycrafter.core.black_box import INTERPOLATION_FEWEST

    known_nm = sorted(
        1000.0 * each["um"] for each in lens_record["surrogate"].get("wavelengths", [])
    )
    if len(known_nm) < INTERPOLATION_FEWEST:
        return tuple(zip(known_nm, known_nm[1:]))
    bands = lens_record["surrogate"].get("interpolation", {}).get("bands") or []
    edges = sorted((1000.0 * band["um"][0], 1000.0 * band["um"][1]) for band in bands)
    slack_nm = 1e-3  # as ``core.black_box.WAVELENGTH_TOLERANCE_UM``
    return tuple(
        (lower[1], upper[0])
        for lower, upper in zip(edges, edges[1:])
        if upper[0] - lower[1] > slack_nm
    )


def wavelengths_text(entry: CatalogEntry) -> str:
    """The wavelengths a black box works at, as a user reads them: "680-1600 nm", or for one
    known at a few only "1062, 1064, 1066 nm"."""
    if entry.coating_range_nm is None:
        return ""
    low_nm, high_nm = entry.coating_range_nm
    edges = [low_nm, *(edge for gap in entry.gaps_nm for edge in gap), high_nm]
    spans = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
    listed = [f"{low:g}" if high - low < 1e-3 else f"{low:g}-{high:g}" for low, high in spans]
    return f"{', '.join(listed)} nm"


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged black boxes: part number -> CatalogEntry. The groups of a beam expander
    are left out, being no parts of their own (``EXPANDER_GROUPS``, ``group_entry``)."""
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in _records().items()
    }


def expander_groups(expander: str) -> tuple[str, str]:
    """The part numbers of the input and output groups of a beam expander."""
    return EXPANDER_GROUPS[expander]


def expander_of(part_number: str | None) -> str | None:
    """The beam expander that a black box is one group of; None for any other box or part."""
    return EXPANDER_OF_GROUP.get(part_number or "")


def group_entry(part_number: str) -> CatalogEntry:
    """The entry of one group of a beam expander, which ``load_lenses`` leaves out."""
    return entry_from_lens_record(part_number, _record(part_number))


@functools.cache
def surrogate(part_number: str) -> Surrogate:
    """The fitted surrogate of a packaged black box, read the first time it is asked for.

    Raises
    ------
    KeyError
        If no packaged black box has that part number.
    """
    # Imported here: ``raycrafter.core`` imports the catalogue when it is first imported
    from raycrafter.core.black_box import surrogate_from_dict

    fitted = surrogate_from_dict(_record(part_number)["surrogate"])
    return dataclasses.replace(
        fitted,
        name=part_number,
        input_stop_radius_mm=BOX_INPUT_STOP_MM.get(part_number),
        vendor_field_deg=BOX_VENDOR_FIELD_DEG.get(part_number),
    )


def package(input_folder: Path) -> dict:
    """The packaged file's contents from a folder of surrogate files named by part number.

    Each record keeps the whole surrogate, and the numbers the catalogue lists the lens by:
    focal length (at the middle of the fitted range), the size it is drawn at, and the
    wavelengths it covers.

    Raises
    ------
    ValueError
        If a file is of a part not in ``KNOWN_BLACK_BOXES``.
    """
    paths = sorted(input_folder.glob("*.json"))
    return _packaged([path for path in paths if f"Thorlabs {path.stem}" not in EXPANDER_OF_GROUP])


def package_others(input_folder: Path) -> dict[str, dict]:
    """The packaged file of each beam expander in the same folder, by file name."""
    packaged = {}
    for name in EXPANDER_NAMES:
        paths = [input_folder / f"{name} {group} group.json" for group in ("input", "output")]
        if all(path.exists() for path in paths):
            packaged[EXPANDER_FILE_NAME.format(name)] = _packaged(paths)
    return packaged


def _packaged(paths: list[Path]) -> dict:
    """The contents of a packaged file that holds these surrogate files (``package``)."""
    from raycrafter.core.black_box import surrogate_from_dict  # see ``surrogate``

    lenses = {}
    for path in paths:
        if f"Thorlabs {path.stem}" in EXPANDER_OF_GROUP:
            maker, category, family = "Thorlabs", BEAM_EXPANDERS, "Beam expander"
        elif path.stem in KNOWN_BLACK_BOXES:
            maker, category, family = KNOWN_BLACK_BOXES[path.stem]
        else:
            raise ValueError(f"{path.name}: add its maker and kind to KNOWN_BLACK_BOXES first.")
        data = json.loads(path.read_text(encoding="utf-8"))
        fitted = surrogate_from_dict(data)
        low_um, high_um = fitted.wavelength_range_um
        middle_um = fitted.wavelengths[len(fitted.wavelengths) // 2].um
        source = data["source"]
        # "405-1300", or with a gap between two bands of the fit "405-780 and 800-1300"
        bands_text = " and ".join(
            f"{1000 * low:.0f}-{1000 * high:.0f}" for low, high in fitted.wavelength_bands_um
        )
        part_number = f"{maker} {path.stem}"
        drawn_mm = BOX_DRAWN_SEMI_APERTURE_MM.get(part_number)
        lenses[part_number] = {
            "surrogate": data,
            "category": category,
            "family": family,
            "lens_front_z_mm": fitted.lens_front_z_mm,
            "output_plane_z_mm": fitted.output_plane_z_mm,
            "semi_aperture_mm": drawn_mm or fitted.drawn_semi_aperture_mm(middle_um),
            "focal_length_mm": fitted.paraxial(middle_um)["effective_focal_length_mm"],
            "wavelength_range_nm": [1000.0 * low_um, 1000.0 * high_um],
            "description": (
                f"{maker} {path.stem} as a black box: a fit to rays OpticStudio "
                f"{source.get('opticstudio', '')} traced through the {maker} file "
                f"{source.get('archive', '')}, within a {fitted.domain.radius_mm:g} mm beam "
                f"radius and {bands_text} nm."
            ),
        }
    return {"source": {"vendor": VENDOR_NAME, "n_lenses": len(lenses)}, "lenses": lenses}


def entry_with_groups(part_number: str) -> CatalogEntry | None:
    """The entry of a packaged black box, or of one group of a beam expander, which a design file may
    hold; None if there is no such box."""
    is_known = part_number in _records() or expander_of(part_number) is not None
    return group_entry(part_number) if is_known else None


def one_of_each(
    entries: Sequence[CatalogEntry], wavelength_nm: float
) -> list[tuple[CatalogEntry, str]]:
    """The entries with one for each set of the same optics (``SAME_OPTICS``), the one coated for
    the nearest wavelength, in the first one's place; and with each the part number of the other
    that it stands for ("" if none)."""
    known = {entry.part_number: entry for entry in entries}
    kept: list[tuple[CatalogEntry, str]] = []
    done: set[str] = set()
    for entry in entries:
        if entry.part_number in done:
            continue
        coated = next((each for each in SAME_OPTICS if entry.part_number in each), {})
        same = [name for name in coated if name in known]
        same.sort(key=lambda name: abs(coated[name] - wavelength_nm))
        done.update(same)
        if len(same) < 2:
            kept.append((entry, ""))
        else:
            kept.append((known[same[0]], same[1]))
    return kept
