"""Complete lens designs from other sources: microscope objectives, eyepieces, camera lenses.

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

import math

from raycrafter.lenscatalog.catalog import (
    CAMERA_LENSES,
    COATING_NOT_STATED,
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
)

VENDOR_CATEGORY_TO_CATEGORY = {
    "Microscope objectives": MICROSCOPE_OBJECTIVES,
    "Eyepieces": EYEPIECES,
    "Photographic primes": CAMERA_LENSES,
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

# Designs that pass the checks only since the glass work of 2026-12-03 (#216, #213), not yet
# reviewed or given short names (#319). Left out so that the designs shipped stay as they were.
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
    eyepiece, else lens-designs.com's (``LICENCE_NOTICE``); empty for a generic eyepiece, which
    has none."""
    if "generic_eyepiece" in lens_record:
        return ""
    for record_name in PATENT_RECORD_NAMES:
        if record_name in lens_record:
            return lens_record[record_name]["licence"]
    return LICENCE_NOTICE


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
    notes with the caveats and licence; empty for any other design. A patent eyepiece's record
    (#386) gives only provenance and notes: no NA, working distance or immersion. Its apertures
    are derived for US 4,286,844 and the patent's own for US 4,747,675, which only its caveats
    say, so ``apertures_derived`` is read from them (``DERIVED_APERTURES_CAVEAT``)."""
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


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged designs: part number -> CatalogEntry."""
    records = read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in records.items()
    }
