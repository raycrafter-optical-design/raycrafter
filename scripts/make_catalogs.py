"""Make the packaged lens catalogues from the vendors' full catalogues.

Each vendor's full catalogue is a JSON file with a ``source`` block and a ``lenses``
dictionary keyed by part number. RayCrafter ships the lenses it offers (see
``exclusion_reason`` in each vendor's module) and can model faithfully
(``raycrafter.core.lens_support``) as one gzipped JSON file per vendor, adding each lens's
mechanical diameter. Coating variants of a lens share a prescription, so the files compress
very well. Run this again whenever a full
catalogue changes, or RayCrafter learns to model more kinds of lens:

    uv run python scripts/make_catalogs.py path/to/folder/of/full/catalogues

Add ``--vendor NAME`` (more than once if need be) to remake only those vendors' files.
Where each vendor's file is within that folder is set by ``BUILD_INPUT_PATH`` in its module.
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

from raycrafter.core.lens_support import mechanical_diameter_mm, unsupported_reason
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
        reason = vendor.exclusion_reason(part_number, record) or unsupported_reason(
            record["zmx"],
            record["efl_mm"],
            record["max_clear_diameter_mm"] / 2.0,
            vendor.PER_SURFACE_APERTURES,
        )
        if reason is None:
            diameter_mm = mechanical_diameter_mm(record["zmx"])
            lenses[part_number] = {**record, "mechanical_diameter_mm": diameter_mm}
            if vendor.PER_SURFACE_APERTURES:
                lenses[part_number]["max_clear_diameter_mm"] = _widest_diameter_mm(record["zmx"])
        else:
            left_out[reason] += 1

    source = {key: full_catalog["source"][key] for key in SOURCE_KEYS}
    source["n_lenses"] = len(lenses)
    return {"source": source, "lenses": lenses}, left_out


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
        input_path = arguments.full_catalogs / vendor.BUILD_INPUT_PATH
        if hasattr(vendor, "package"):  # its input is not a full catalogue (black boxes)
            _write(vendor, vendor.package(input_path), Counter())
            continue
        full_catalog = json.loads(input_path.read_text(encoding="utf-8"))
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
