"""Make the packaged lens catalogues from the vendors' full catalogues.

Each vendor's full catalogue is a JSON file with a ``source`` block and a ``lenses``
dictionary keyed by part number. RayCrafter ships the lenses it offers (see
``exclusion_reason`` in each vendor's module) and can model faithfully
(``raycrafter.core.lens_support``) as one gzipped JSON file per vendor, adding each lens's
mechanical diameter, and a rectangular lens's width and height (``rectangle_mm``, from its
file's ``SQAP``; its clear diameter is then its height). Coating variants of a lens share a
prescription, so the files compress very well. Run this again whenever a full catalogue
changes, or RayCrafter learns to model more kinds of lens:

    uv run python scripts/make_catalogs.py path/to/folder/of/full/catalogues

Add ``--vendor NAME`` (more than once if need be) to remake only those vendors' files.
Where each vendor's file is within that folder is set by ``BUILD_INPUT_PATH`` in its module;
a tuple of paths names several full catalogues, which are merged (``other``: lens-designs.com,
the patent objectives, the eyepieces and the coma correctors). A vendor module may also have
``packaged_record`` (the record to ship in place of the full catalogue's) and
``needs_own_stop`` (False for a design that works behind another part's stop).
A vendor module with a ``package`` function (black boxes: ``whitebox``) is given that path,
a folder of its own files, instead.
The script prints how many lenses it left out, and why.
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from collections import Counter
from pathlib import Path
from types import ModuleType

from raycrafter.core.immersion import object_medium
from raycrafter.core.lens_support import (
    file_rectangle_mm,
    mechanical_diameter_mm,
    unsupported_reason,
)
from raycrafter.core.materials import AIR
from raycrafter.core.prescription import prescription_from_zmx_text
from raycrafter.lenscatalog.vendors import VENDORS

OUTPUT_FOLDER = Path(__file__).parents[1] / "raycrafter" / "lenscatalog" / "data"
# The facts about where a full catalogue came from that the packaged file keeps.
SOURCE_KEYS = ["vendor", "built_on", "optiland_version"]


def make_packaged_catalog(full_catalog: dict, vendor: ModuleType) -> tuple[dict, Counter]:
    """The packaged form of a full catalogue, and a count of the lenses left out, by reason."""
    lenses = {}
    left_out: Counter = Counter()
    for part_number, record in full_catalog["lenses"].items():
        # A vendor may ship a record otherwise than the full catalogue holds it (``other``: a
        # coma corrector without the mirror it is designed for, #397).
        if hasattr(vendor, "packaged_record"):
            record = vendor.packaged_record(record)
        needs_own_stop = (
            vendor.needs_own_stop(record) if hasattr(vendor, "needs_own_stop") else True
        )
        # A rectangular singlet or doublet (a cylinder, #365) is clipped to its rectangle, and
        # its clear diameter is its height: the bench's semi-aperture (``PlacedLens``).
        rectangle_mm = None if vendor.PER_SURFACE_APERTURES else file_rectangle_mm(record["zmx"])
        if rectangle_mm is not None:
            record = {**record, "rectangle_mm": list(rectangle_mm)}
            record["max_clear_diameter_mm"] = rectangle_mm[1]
        reason = vendor.exclusion_reason(part_number, record) or unsupported_reason(
            record["zmx"],
            record["efl_mm"],
            record["max_clear_diameter_mm"] / 2.0,
            vendor.PER_SURFACE_APERTURES,
            needs_own_stop,
        )
        if reason is None:
            _check_immersion_stated(part_number, record, vendor)
            diameter_mm = mechanical_diameter_mm(record["zmx"])
            lenses[part_number] = {**record, "mechanical_diameter_mm": diameter_mm}
            if vendor.PER_SURFACE_APERTURES:
                lenses[part_number]["max_clear_diameter_mm"] = _widest_diameter_mm(record["zmx"])
        else:
            left_out[reason] += 1

    source = {key: full_catalog["source"][key] for key in SOURCE_KEYS}
    source["n_lenses"] = len(lenses)
    return {"source": source, "lenses": lenses}, left_out


def _check_immersion_stated(part_number: str, record: dict, vendor: ModuleType) -> None:
    """Refuse to build a design whose file puts its object in a medium its record does not
    state: the bench would place it with no word of the medium (``CatalogEntry.immersion``).

    Raises
    ------
    ValueError
        If so: say the medium in the vendor's ``stated_immersion``, or leave the design out.
    """
    stated = vendor.stated_immersion(record) if hasattr(vendor, "stated_immersion") else ""
    if object_medium(record["zmx"]) != AIR and not stated:
        raise ValueError(
            f"{vendor.VENDOR_NAME} {part_number}: its object is in a medium (surface 0) that "
            "its record does not state"
        )


def merged_catalogs(full_catalogs: list[dict]) -> dict:
    """One full catalogue holding the lenses of all of these, in order.

    Each fact about the source (``SOURCE_KEYS``) is the catalogues' values in the same order,
    joined by "; " (e.g. the vendor "lens-designs.com; patent objectives"), so that the n-th
    vendor goes with the n-th date.

    Raises
    ------
    ValueError
        If two of the catalogues have a lens with the same part number.
    """
    lenses: dict[str, dict] = {}
    for full_catalog in full_catalogs:
        shared = lenses.keys() & full_catalog["lenses"].keys()
        if shared:
            raise ValueError(f"Part numbers in two full catalogues: {sorted(shared)}")
        lenses.update(full_catalog["lenses"])
    source = {
        key: "; ".join(str(catalog["source"][key]) for catalog in full_catalogs)
        for key in SOURCE_KEYS
    }
    return {"source": source, "lenses": lenses}


def _widest_diameter_mm(zmx_text: str) -> float:
    """The clear diameter (mm) of a design's widest surface, which it is listed by."""
    surfaces = prescription_from_zmx_text(zmx_text, surface_apertures=True)
    return 2.0 * max(surface.semi_aperture_mm or 0.0 for surface in surfaces)


def main() -> None:
    """Read each vendor's full catalogue and write the packaged one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("full_catalogs", type=Path, help="folder holding the full catalogues")
    parser.add_argument(
        "--vendor",
        action="append",
        choices=[vendor.VENDOR_NAME for vendor in VENDORS],
        help="remake only this vendor's file (may be repeated); the default is every vendor",
    )
    arguments = parser.parse_args()

    for vendor in VENDORS:
        if arguments.vendor and vendor.VENDOR_NAME not in arguments.vendor:
            continue
        if hasattr(vendor, "package"):  # its input is not a full catalogue (black boxes)
            input_path = arguments.full_catalogs / vendor.BUILD_INPUT_PATH
            _write(vendor, vendor.package(input_path), Counter())
            continue
        input_paths = vendor.BUILD_INPUT_PATH
        if isinstance(input_paths, str):
            input_paths = (input_paths,)
        full_catalog = merged_catalogs(
            [
                json.loads((arguments.full_catalogs / path).read_text(encoding="utf-8"))
                for path in input_paths
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Optiland warns about glass details
            packaged, left_out = make_packaged_catalog(full_catalog, vendor)
        _write(vendor, packaged, left_out)


def _write(vendor: ModuleType, packaged: dict, left_out: Counter) -> None:
    """Write one vendor's packaged file, and say what it holds and what was left out."""
    # mtime=0 keeps the gzip header free of a time stamp, so re-running the script on the
    # same input gives an identical file (and no spurious git change).
    text = json.dumps(packaged, ensure_ascii=False)
    output_path = OUTPUT_FOLDER / vendor.CATALOG_FILE_NAME
    output_path.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))

    print(f"{vendor.VENDOR_NAME}: wrote {len(packaged['lenses'])} lenses to {output_path}")
    for reason, count in left_out.most_common():
        print(f"  left out {count:5d}: {reason}")


if __name__ == "__main__":
    main()
