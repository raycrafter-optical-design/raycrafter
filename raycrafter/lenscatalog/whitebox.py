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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    MICROSCOPE_OBJECTIVES,
    SCAN_LENSES,
    CatalogEntry,
    read_packaged_catalog,
)

if TYPE_CHECKING:
    from raycrafter.core.black_box import Surrogate

CATALOG_FILE_NAME = "whitebox.json.gz"
VENDOR_NAME = "Whitebox"
VENDOR_CODE = "WB"  # the short name shown on the bench
PER_SURFACE_APERTURES = True  # a box's two flat surfaces have their own sizes
BUILD_INPUT_PATH = "black_boxes"  # a folder of surrogate files, within the full catalogues

# Each packaged surrogate: who makes the real lens, its part number, and what kind of lens it
# is. A surrogate file names its source archive, not the part, so the build needs this.
KNOWN_BLACK_BOXES = {
    "Cousa": ("Pacific Optica", MICROSCOPE_OBJECTIVES, "Microscope objective"),
    "LSM04-BB": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "LSM54-850": ("Thorlabs", SCAN_LENSES, "Scan lens"),
    "SL50-2P2": ("Thorlabs", SCAN_LENSES, "Scan lens"),
}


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


# The measured transmission of whole black boxes, by part number: only those with a published
# or measured value are here. Kept apart from the surrogates (``data/whitebox.json.gz``), which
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
}


def transmission(part_number: str) -> BoxTransmission | None:
    """The measured transmission of a packaged black box; None if it has none (or is not one)."""
    return BOX_TRANSMISSION.get(part_number)


def short_name(part_number: str) -> str:
    """A black box's name without its maker: "Thorlabs SL50-2P2" is "SL50-2P2" and "Pacific
    Optica Cousa" is "Cousa". Any other name (a user's own box) is returned as it is."""
    for name, (maker, _kind, _description) in KNOWN_BLACK_BOXES.items():
        if part_number == f"{maker} {name}":
            return name
    return part_number


def exclusion_reason(part_number: str, lens_record: dict) -> str | None:
    """Every packaged black box is offered (as every vendor module must say)."""
    return None


@functools.cache
def _records() -> dict[str, dict]:
    """The packaged records, part number -> record, read once."""
    return read_packaged_catalog(CATALOG_FILE_NAME)["lenses"]


def body(part_number: str) -> tuple[float, float]:
    """The box's body length (mm), from its front to its output plane, and its drawn
    semi-aperture (mm). ``core.placement`` makes its two flat surfaces from these."""
    record = _record(part_number)
    length_mm = record["output_plane_z_mm"] - record["lens_front_z_mm"]
    return length_mm, record["semi_aperture_mm"]


def _record(part_number: str) -> dict:
    """One packaged record; a KeyError that says which boxes there are if it is not one."""
    records = _records()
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
        description=lens_record["description"],
        per_surface_apertures=PER_SURFACE_APERTURES,
        short_name=part_number,
    )


def load_lenses() -> dict[str, CatalogEntry]:
    """Load the packaged black boxes: part number -> CatalogEntry."""
    return {
        part_number: entry_from_lens_record(part_number, record)
        for part_number, record in _records().items()
    }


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
    return dataclasses.replace(fitted, name=part_number)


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
    from raycrafter.core.black_box import surrogate_from_dict  # see ``surrogate``

    lenses = {}
    for path in sorted(input_folder.glob("*.json")):
        if path.stem not in KNOWN_BLACK_BOXES:
            raise ValueError(f"{path.name}: add its maker and kind to KNOWN_BLACK_BOXES first.")
        maker, category, family = KNOWN_BLACK_BOXES[path.stem]
        data = json.loads(path.read_text(encoding="utf-8"))
        fitted = surrogate_from_dict(data)
        low_um, high_um = fitted.wavelength_range_um
        middle_um = fitted.wavelengths[len(fitted.wavelengths) // 2].um
        source = data["source"]
        lenses[f"{maker} {path.stem}"] = {
            "surrogate": data,
            "category": category,
            "family": family,
            "lens_front_z_mm": fitted.lens_front_z_mm,
            "output_plane_z_mm": fitted.output_plane_z_mm,
            "semi_aperture_mm": fitted.drawn_semi_aperture_mm(middle_um),
            "focal_length_mm": fitted.paraxial(middle_um)["effective_focal_length_mm"],
            "wavelength_range_nm": [1000.0 * low_um, 1000.0 * high_um],
            "description": (
                f"{maker} {path.stem} as a black box: a fit to rays OpticStudio "
                f"{source.get('opticstudio', '')} traced through the {maker} file "
                f"{source.get('archive', '')}, within a {fitted.domain.radius_mm:g} mm beam "
                f"radius and {1000 * low_um:.0f}-{1000 * high_um:.0f} nm."
            ),
        }
    return {"source": {"vendor": VENDOR_NAME, "n_lenses": len(lenses)}, "lenses": lenses}
