"""Complete lens designs from other sources: objectives, eyepieces, coma correctors, cameras.

The packaged file ``data/other.json.gz`` holds the designs that RayCrafter can model. It is
made by ``scripts/make_catalogs.py``. These are published designs (from patents and books) to
study or start from, not parts that can be bought, listed for testing under the vendor
"Other".

Each surface has the clear aperture the file gives it, and the lens is listed by the widest.
Many of these are the size of the real element; others the file worked out from the rays of
the design's own fields, so wider beams or larger angles are clipped even where the real
glass may be larger. Every design has its stop, wherever the file puts it; one whose file
gives only a pupil inside the glass, not a part, is left out (#146).

Most designs come from www.lens-designs.com. Unless a file's notes say otherwise, they are
under the MIT License (see ``LICENCE_NOTICE``); each design's notes stay in its ``zmx`` text.
The others are water-immersion microscope objectives modelled from patents (lens-vault's
"patent objectives", #318). Each has a ``patent_objective`` record: the stated numerical
aperture, working distance and immersion medium, the ``provenance`` (by the patent's filing
date; lens-vault works it out), the caveats and its own licence notice, which
``licence_notice`` gives (cleared for publication, 2026-12-07). Their clear apertures are
derived from ray traces, not from the patents.

Ten eyepieces from expired patents (US 4,286,844, US 4,747,675, US 1,159,233, #386) have a
``patent_eyepiece`` record instead, and seven generic ones a ``generic_eyepiece`` record (no
licence): provenance, caveats and the field used only. The eye is the stop, the object is at
infinity and light enters from the eye side.

A coma corrector (#397) has a ``coma_corrector`` record (no licence, no source named). lens-vault
stores it with the paraboloid it was designed for, which is the stop; the catalogue cannot hold a
mirror, so it ships the corrector's lenses alone (``packaged_record``), with no stop of their own.
Its notes say which mirror it needs and where it goes: the user puts the mirror on the bench
(a Newtonian, say) and the corrector in front of the mirror's focus. ``coma_correctors`` lists
them with those numbers, for the Newtonian's builder (``raycrafter.core.newtonian``, #411).

One objective is not in the packaged file: the Cousa, whose published prescription is short enough
to be written out, with its source, in the module ``cousa``.

An objective's object medium (the water) is not part of the lens on the bench: fill the gap on
its front with it (in front, or after it if turned round); ``raycrafter.core.immersion`` warns
until then.

Example
-------
>>> from raycrafter.lenscatalog import other
>>> designs = other.load_lenses()
>>> designs["Note60-Fig1"].category
'Camera lenses'
"""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass

from raycrafter.lenscatalog import cousa
from raycrafter.lenscatalog.catalog import (
    CAMERA_LENSES,
    COATING_NOT_STATED,
    COMA_CORRECTORS,
    EYEPIECES,
    MICROSCOPE_OBJECTIVES,
    CatalogEntry,
    read_packaged_catalog,
)

CATALOG_FILE_NAME = "other.json.gz"
VENDOR_NAME = "Other"
VENDOR_CODE = "Other"  # the short name shown on the bench, e.g. "Other, Ø30.1, f=50"
PER_SURFACE_APERTURES = True  # these are complete designs
# Within the full catalogues; ``scripts/make_catalogs.py`` merges them.
BUILD_INPUT_PATH = (
    "lens_designs/lens_designs_zmx.json",
    "patent_objectives/patent_objectives_zmx.json",
    "patent_eyepieces/patent_eyepieces_zmx.json",
    "generic_eyepieces/generic_eyepieces_zmx.json",
    "coma_correctors/coma_correctors_zmx.json",
)

VENDOR_CATEGORY_TO_CATEGORY = {
    "Microscope objectives": MICROSCOPE_OBJECTIVES,
    "Eyepieces": EYEPIECES,
    "Photographic primes": CAMERA_LENSES,
    "Coma correctors": COMA_CORRECTORS,
}

# The file of this macro lens gives a conic constant of 0.9487, with which its spot is 26 um RMS
# on the axis and worse than with no asphere at every angle. With 1 less, -0.0513, it is 6 um, so
# the file is taken to hold the patent's number, which is 1 for a sphere, not Zemax's, 0.
WRONG_CONIC_PARTS = frozenset({"US07777974-2"})

# An underwater camera lens (Nikonos): its file puts the object in water (a model glass on
# SURF 0), which its record does not state (``stated_immersion``). The bench's immersion is
# meant for objectives, so it is left out rather than offered with water in front (#144).
UNDERWATER_PARTS = frozenset({"JP1989-031113_Example05P"})

# Two designs from one patent whose model glasses have a dPgF of 0.748 and 0.06, far beyond any
# real glass's (a few hundredths at most): likely slips in the file. Their colour results could
# not be checked, so they are left out (Rob, 2026-12-13, #144).
IMPLAUSIBLE_MODEL_GLASS_PARTS = frozenset({"US08773783-1", "US08773783-3"})

# An immersion objective whose file has no immersion medium: its light leaves into air at f/0.6,
# with a spot of 39 um RMS on the axis.
MISSING_IMMERSION_PARTS = frozenset({"US07889433-2"})

# Its glass VC78_MOLD has an absorption table that RayCrafter cannot read: in Zemax's RPO.AGF the
# wavelengths run to 2.0 um and then start again at 0.6 um (#535). No other design uses it.
UNREADABLE_GLASS_PARTS = frozenset({"US05724195-1"})

# Designs that pass the checks only since the glass work of 2026-12-03 (#216, #213), not yet
# reviewed (#319). Left out so that the designs shipped stay as they were.
NOT_YET_REVIEWED_PARTS = frozenset(
    {
        "Imaging_Optics_Figure_7_59a",
        "Imaging_Optics_Figure_7_59b",
        "US01478704-2",
        "US02338614-1",
        "US02549158-3",
        "US02600207-3",
        "US02601367-1",
        "US02731884-1",
        "US02750839-1",
        "US02771006-1",
        "US04150871-1",
        "US04592624-2",
        "US05059004-1",
        "US05638213-1",
        "US05726808-1",
        "US06104542-1",
        "US06154324-1",
        "US06476983-1",
        "US08203795-1",
        "US08503089-1",
    }
)

# The record a coma corrector carries (#397): the mirror it needs and where, no licence.
COMA_CORRECTOR_RECORD_NAME = "coma_corrector"

# The record a patent design carries: objectives state NA, working distance and immersion;
# eyepieces (#386) state an eye relief and half field instead, and have no such values.
PATENT_RECORD_NAMES = ("patent_objective", "patent_eyepiece")

# The generic eyepieces (classical forms, #386) have a ``generic_eyepiece`` record like a patent
# eyepiece's, but no licence: such a design has no source to name or licence to carry.
EYEPIECE_RECORD_NAMES = ("patent_eyepiece", "generic_eyepiece")

# The type a design is listed as where the catalogue names none.
USUAL_TYPE = {
    MICROSCOPE_OBJECTIVES: "Microscope objective",
    EYEPIECES: "Eyepiece",
    CAMERA_LENSES: "Camera lens",
    COMA_CORRECTORS: "Coma corrector",
}

# A design names no coating. It is traced uncoated (with a note), and is not a coated part
# that could be wrong for a wavelength, so it is listed whatever the beams' wavelengths.
ANY_WAVELENGTH_NM = (0.0, math.inf)

# The licence asks for this notice to go with copies of the files.
LICENCE_NOTICE = """\
The MIT License (MIT)
Copyright (c) 2014, Daniel J. Reiley

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""


# The sentence of an eyepiece's caveats that says its apertures are ours. lens-vault's record has
# no field for it; a proposal to add one is in #386.
DERIVED_APERTURES_CAVEAT = "Lens apertures are derived by us."


def licence_notice(lens_record: dict) -> str:
    """The licence notice that goes with a design: its own if it is a patent objective or
    eyepiece, else lens-designs.com's (``LICENCE_NOTICE``); empty for a generic eyepiece or a
    coma corrector, which have none."""
    if "generic_eyepiece" in lens_record or COMA_CORRECTOR_RECORD_NAME in lens_record:
        return ""
    for record_name in PATENT_RECORD_NAMES:
        if record_name in lens_record:
            return lens_record[record_name]["licence"]
    return LICENCE_NOTICE


def packaged_record(lens_record: dict) -> dict:
    """The record ``scripts/make_catalogs.py`` ships for a design of the full catalogues: a
    coma corrector's lenses alone (``corrector_lenses_record``), any other design as it is."""
    if COMA_CORRECTOR_RECORD_NAME in lens_record:
        return corrector_lenses_record(lens_record)
    return lens_record


def needs_own_stop(lens_record: dict) -> bool:
    """False for a coma corrector, whose stop is its telescope's mirror; True for any other
    design (``raycrafter.core.lens_support.unsupported_reason``)."""
    return COMA_CORRECTOR_RECORD_NAME not in lens_record


def corrector_lenses_record(lens_record: dict) -> dict:
    """A coma corrector's record with its lenses alone, unfolded, as the catalogue ships it.

    lens-vault's file is the whole system in Zemax's convention: the paraboloid (``GLAS
    MIRROR``, the stop), then the corrector, which the light crosses going towards -z (negative
    thicknesses, and radii signed in the global frame), then the image. Unfolded, so that the
    light goes on towards +z as on the bench, every curvature and thickness behind the mirror
    changes sign; a conic constant does not. The mirror is dropped, and with it the stop: the
    file keeps the object, the lenses, the gap from the last lens to the design's image and the
    image. The aperture is the width of the paraboloid's cone where the corrector starts.

    The focal length is the lenses' own (``lens_support.paraxial_focal_length_mm``); the
    ``coma_corrector`` block, kept as it is, gives the whole system's and says where the lenses
    go.

    Raises
    ------
    ValueError
        If the file has no mirror, or a surface behind it this cannot turn round (not
        ``STANDARD``, or a stop).
    """
    from raycrafter.core.lens_support import paraxial_focal_length_mm  # ``core`` imports us

    stated = lens_record[COMA_CORRECTOR_RECORD_NAME]
    header, *blocks = re.split(r"(?m)^(?=SURF\s+\d+\s*$)", lens_record["zmx"])
    mirror = next(
        (n for n, block in enumerate(blocks) if re.search(r"(?m)^\s*GLAS\s+MIRROR\b", block)),
        None,
    )
    if mirror is None:
        raise ValueError(f"{lens_record['part_number']}: no mirror in the coma corrector's file")
    lens_blocks = [_unfolded(block) for block in blocks[mirror + 1 : -1]]
    surfaces = [blocks[0], *lens_blocks, blocks[-1]]
    surfaces = [
        re.sub(r"(?m)^SURF\s+\d+", f"SURF {number}", block) for number, block in enumerate(surfaces)
    ]
    cone_diameter_mm = (
        stated["mirror_diameter_mm"]
        * stated["corrector_to_mirror_focus_mm"]
        / stated["mirror_focal_length_mm"]
    )
    header = re.sub(r"(?m)^ENPD\s+\S+", f"ENPD {cone_diameter_mm:g}", header)
    zmx_text = header + "".join(surfaces)

    semi_diameters_mm = [
        float(value)
        for block in lens_blocks
        for value in re.findall(r"(?m)^\s*DIAM\s+(\S+)", block)
    ]
    glasses = sorted(
        {name for block in lens_blocks for name in re.findall(r"(?m)^\s*GLAS\s+(\S+)", block)}
    )
    return {
        **lens_record,
        "zmx": zmx_text,
        "description": (
            f"Coma corrector for a {stated['mirror_diameter_mm']:g} mm"
            f" f/{stated['design_f_ratio']:g} paraboloid (the lenses only)"
        ),
        "tags": [tag for tag in lens_record["tags"] if tag != "mirror"],
        "efl_mm": paraxial_focal_length_mm(zmx_text),
        "entrance_pupil_diameter_mm": cone_diameter_mm,
        "max_clear_diameter_mm": 2.0 * max(semi_diameters_mm),
        "materials": glasses,
        "n_surfaces": len(surfaces),
    }


def _unfolded(surface_block: str) -> str:
    """One surface of a ``.zmx`` file behind a mirror, turned to face the light going on along
    +z: its curvature (``CURV``) and the thickness after it (``DISZ``) change sign."""
    surface_type = re.search(r"(?m)^\s*TYPE\s+(\S+)", surface_block)
    if surface_type is not None and surface_type.group(1) != "STANDARD":
        raise ValueError(f"cannot turn round a {surface_type.group(1)} surface")
    if re.search(r"(?m)^\s*STOP\b", surface_block):
        raise ValueError("a stop behind the mirror")

    def negated(match: re.Match) -> str:
        value = -float(match.group(2))
        return f"{match.group(1)}{value + 0.0:.16E}"  # + 0.0: no "-0" for a flat surface

    return re.sub(r"(?m)^(\s*(?:CURV|DISZ)\s+)(\S+)", negated, surface_block)


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Why this design is not offered, whatever its shape; None if it may be.

    ``scripts/make_catalogs.py`` asks this before checking that the design can be modelled.
    """
    if part_number in WRONG_CONIC_PARTS:
        return "wrong conic constant in the design file"
    if part_number in NOT_YET_REVIEWED_PARTS:
        return "not yet reviewed (#319)"
    if part_number in UNDERWATER_PARTS:
        return "an underwater lens: its object is in water"
    if part_number in IMPLAUSIBLE_MODEL_GLASS_PARTS:
        return "model glass with an implausible dPgF"
    if part_number in MISSING_IMMERSION_PARTS:
        return "an immersion objective whose file has no immersion medium"
    if part_number in UNREADABLE_GLASS_PARTS:
        return "a glass whose absorption table cannot be read"
    return None


def entry_from_lens_record(part_number: str, lens_record: dict) -> CatalogEntry:
    """Make a CatalogEntry from one design record.

    A design is listed by a short name (e.g. "Nikkor 80mm f/2.8"), as its part number says
    little, and the kind of lens it is (e.g. "SLR lens") takes the place of a product family.
    A patent objective also has its stated NA, working distance and immersion, and notes.
    """
    category = VENDOR_CATEGORY_TO_CATEGORY[lens_record["category"]]
    return CatalogEntry(
        part_number=part_number,
        zmx_text=lens_record["zmx"],
        semi_aperture=lens_record["max_clear_diameter_mm"] / 2.0,
        focal_length=lens_record["efl_mm"],
        category=category,
        family=lens_record["lens_type"] or USUAL_TYPE[category],
        coating=COATING_NOT_STATED,
        vendor=VENDOR_NAME,
        coating_range_nm=ANY_WAVELENGTH_NM,
        description=lens_record["description"],
        mechanical_diameter_mm=lens_record["mechanical_diameter_mm"],
        per_surface_apertures=PER_SURFACE_APERTURES,
        short_name=lens_record["short_name"],
        **_stated_values(lens_record),
    )


def stated_immersion(lens_record: dict) -> str:
    """What a design's record says its object is in, e.g. "water (n_d 1.333, V_d 55.79)";
    empty if it says nothing, or the object is in air (a dry design). ``scripts/make_catalogs.py``
    refuses a design whose file puts its object in a medium its record does not state."""
    stated = lens_record.get("patent_objective")
    if stated is None:
        return ""
    if stated["immersion_n_d"] == 1.0:
        return ""
    liquid = "water" if "water" in lens_record["tags"] else "immersion liquid"
    return f"{liquid} (n_d {stated['immersion_n_d']:g}, V_d {stated['immersion_abbe_v_d']:g})"


def _stated_values(lens_record: dict) -> dict:
    """The ``CatalogEntry`` fields of a patent objective's record: what its patent states, and
    notes with the caveats and licence; empty for any other design. A coma corrector's
    (``_coma_corrector_values``) gives provenance, notes and ``apertures_derived``. A patent
    eyepiece's record (#386) gives only provenance and notes: no NA, working distance or
    immersion. Its apertures
    are derived for US 4,286,844 and the patent's own for US 4,747,675, which only its caveats
    say, so ``apertures_derived`` is read from them (``DERIVED_APERTURES_CAVEAT``)."""
    if COMA_CORRECTOR_RECORD_NAME in lens_record:
        return _coma_corrector_values(lens_record[COMA_CORRECTOR_RECORD_NAME])
    for record_name in EYEPIECE_RECORD_NAMES:
        eyepiece = lens_record.get(record_name)
        if eyepiece is None:
            continue
        # A generic eyepiece's record says whether its apertures are derived; a patent
        # eyepiece's only its caveats do.
        derived = eyepiece.get("apertures_derived", DERIVED_APERTURES_CAVEAT in eyepiece["caveats"])
        notes = f"{eyepiece['caveats']}{_field_used_note(eyepiece)}"
        if licence_notice(lens_record):
            notes += f"\nSource/licence: {licence_notice(lens_record)}"
        return {
            "apertures_derived": derived,
            "provenance": eyepiece.get("provenance", ""),
            "notes": notes,
        }
    stated = lens_record.get("patent_objective")
    if stated is None:
        return {}
    return {
        "numerical_aperture": stated["numerical_aperture"],
        "working_distance_mm": stated["working_distance_mm"],
        "immersion": stated_immersion(lens_record),
        "apertures_derived": stated["apertures_derived"],
        "provenance": stated.get("provenance", ""),
        "notes": f"{stated['caveats']}\nSource/licence: {licence_notice(lens_record)}",
    }


def _coma_corrector_values(stated: dict) -> dict:
    """A coma corrector's ``CatalogEntry`` fields: its provenance, whether its apertures are
    derived, and notes that say first which mirror it needs and where it goes, then the
    caveats. It has no licence and names no source."""
    mirror_to_corrector_mm = (
        stated["mirror_focal_length_mm"] - stated["corrector_to_mirror_focus_mm"]
    )
    placing = (
        f"The corrector's lenses only. Place them behind a {stated['mirror_diameter_mm']:g} mm"
        f" f/{stated['design_f_ratio']:g} paraboloid (focal length"
        f" {stated['mirror_focal_length_mm']:g} mm, conic {stated['mirror_conic']:g}), which is"
        f" the stop: the first lens surface {stated['corrector_to_mirror_focus_mm']:g} mm in front"
        f" of the mirror's focus ({mirror_to_corrector_mm:g} mm from the mirror), the image"
        f" {stated['back_focus_mm']:g} mm behind the last surface. Design f-ratio"
        f" f/{stated['design_f_ratio']:g}; with the mirror the focal length is"
        f" {stated['stated_efl_mm']:g} mm, over a {stated['half_field_deg']:g} deg half-field."
    )
    return {
        "apertures_derived": stated["apertures_derived"],
        "provenance": stated["provenance"],
        "notes": f"{placing}\n{stated['caveats']}",
    }


def _field_used_note(eyepiece: dict) -> str:
    """A sentence for the notes if lens-vault's search left the field narrower than the
    stated one, or the eye relief shorter than its nominal one; empty if neither."""
    narrower = eyepiece["clear_half_field_deg"] < eyepiece["half_field_deg"]
    shorter = eyepiece["eye_relief_mm"] < eyepiece["eye_relief_nominal_mm"]
    if not (narrower or shorter):
        return ""
    share = eyepiece["share_passing_at_edge"]
    passing = (
        "all of the pupil's rays pass"
        if share >= 1.0
        else f"at least {int(share * 100 + 1e-9)}% of the pupil's rays pass"
    )
    return (
        f"\nField used: half-field {eyepiece['clear_half_field_deg']:g} deg"
        f" (stated: {eyepiece['half_field_deg']:g} deg), eye relief"
        f" {eyepiece['eye_relief_mm']:g} mm (nominal {eyepiece['eye_relief_nominal_mm']:g} mm):"
        f" {passing} at that field's edge; beyond it the lens apertures vignette."
    )


@dataclass(frozen=True)
class ComaCorrector:
    """A coma corrector of the catalogue, with what a telescope's builder needs to place it.

    Attributes
    ----------
    entry : CatalogEntry
        The part: its lenses alone (``corrector_lenses_record``).
    design_f_ratio : float
        The focal ratio of the mirror it was designed for, e.g. 4.0.
    to_mirror_focus_mm : float
        Its design spacing: from its first lens surface to the mirror's focus (mm).
    back_focus_mm : float
        In the design, from its last surface to the image (mm).
    """

    entry: CatalogEntry
    design_f_ratio: float
    to_mirror_focus_mm: float
    back_focus_mm: float

    @property
    def part_number(self) -> str:
        """Its part number, e.g. "ROSS-CC-F4"."""
        return self.entry.part_number


@functools.cache
def coma_correctors() -> dict[str, ComaCorrector]:
    """The catalogue's coma correctors (category ``COMA_CORRECTORS``): part number ->
    ``ComaCorrector``, read from their ``coma_corrector`` records. Loaded once."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    correctors = {}
    for part_number, record in sorted(records.items()):
        if COMA_CORRECTOR_RECORD_NAME not in record:
            continue
        stated = record[COMA_CORRECTOR_RECORD_NAME]
        correctors[part_number] = ComaCorrector(
            entry=entry_from_lens_record(part_number, record),
            design_f_ratio=float(stated["design_f_ratio"]),
            to_mirror_focus_mm=float(stated["corrector_to_mirror_focus_mm"]),
            back_focus_mm=float(stated["back_focus_mm"]),
        )
    return correctors


@dataclass(frozen=True)
class GenericEyepiece:
    """A generic classical eyepiece form of the catalogue, with what scaling it needs (#419).

    Attributes
    ----------
    entry : CatalogEntry
        The part, as lens-vault's file gives it: eye side first, its first surface the eye's
        pupil (a flat, whose thickness is the eye relief).
    half_field_deg : float
        The apparent half field (degrees) the form is stated to cover.
    eye_relief_mm : float
        From the eye's pupil to the first glass surface at the entry's focal length (mm): the
        eye relief lens-vault found passes the lens apertures at the whole field.
    """

    entry: CatalogEntry
    half_field_deg: float
    eye_relief_mm: float


@functools.cache
def generic_eyepieces() -> dict[str, GenericEyepiece]:
    """The catalogue's generic eyepiece forms: part number (e.g. "Plossl-1in") ->
    ``GenericEyepiece``, read from their ``generic_eyepiece`` records. Loaded once."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    forms = {}
    for part_number, record in sorted(records.items()):
        stated = record.get("generic_eyepiece")
        if stated is None:
            continue
        forms[part_number] = GenericEyepiece(
            entry=entry_from_lens_record(part_number, record),
            half_field_deg=float(stated["half_field_deg"]),
            eye_relief_mm=float(stated["eye_relief_mm"]),
        )
    return forms


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged designs, and the Cousa of the module ``cousa``: part number ->
    CatalogEntry."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    lenses = {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in records.items()
    }
    return {**lenses, cousa.PART_NUMBER: cousa.entry()}
