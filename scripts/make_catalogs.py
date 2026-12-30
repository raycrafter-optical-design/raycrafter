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

Add ``--scanners`` to make the scanner catalogue (``raycrafter.lenscatalog.scanners``) from
``scripts/data/scanners.json`` instead; the folder is then not needed. That file is filled in
by ``scripts/measure_scanners.py``.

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
from raycrafter.lenscatalog.scanners import optical_angle_each_side_deg
from raycrafter.lenscatalog.vendors import VENDORS

OUTPUT_FOLDER = Path(__file__).parents[1] / "raycrafter" / "lenscatalog" / "data"
# The facts about where a full catalogue came from that the packaged file keeps.
SOURCE_KEYS = ["vendor", "built_on", "optiland_version"]
SCANNER_DATA = Path(__file__).parent / "data" / "scanners.json"
SCANNER_OUTPUT = OUTPUT_FOLDER / "scanners.json.gz"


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


def package_scanners(data: dict) -> dict:
    """The packaged scanner catalogue from the source data (``scripts/data/scanners.json``).

    Each mirror gets its ``max_optical_angle_deg`` (the datasheet's angle converted, see
    ``optical_angle_each_side_deg``) and its outline in one form for polygons and ellipses.
    """
    scanners = []
    for part in data["parts"]:
        if not part["mirrors"]:
            raise ValueError(f"{part['part_number']} has no measured mirrors: run measure_scanners")
        angle = part["datasheet_angle"]
        max_angle = optical_angle_each_side_deg(angle["value"], angle["convention"])
        mirrors = []
        for mirror in part["mirrors"]:
            if "outline_ellipse_mm" in mirror:
                width, length = mirror["outline_ellipse_mm"]
                outline = {"kind": "ellipse", "width_mm": width, "length_mm": length}
                outline["convex"] = True
            else:
                outline = {
                    "kind": "polygon",
                    "vertices_mm": mirror["outline_vertices_mm"],
                    "convex": mirror["outline_convex"],
                }
            mirrors.append(
                {
                    "outline": outline,
                    "thickness_mm": mirror["thickness_mm"],
                    "pivot_depth_mm": mirror["pivot_depth_mm"],
                    "max_optical_angle_deg": max_angle,
                    "turn_deg": mirror["turn_deg"],
                    # An ellipse is its own mirror image: which way the light runs does not matter.
                    "travel_sign": mirror.get("travel_sign", -1),
                }
            )
            if "clear_aperture_mm" in mirror:  # where the datasheet states one
                mirrors[-1]["clear_aperture_mm"] = mirror["clear_aperture_mm"]
        sources = dict(part["sources"])
        for key in ("step_file", "drawing"):  # names only, no folder of the maker's
            if sources.get(key):
                sources[key] = Path(sources[key]).name
        scanners.append(
            {
                "maker": part["maker"],
                "part_number": part["part_number"],
                "description": part["description"],
                "kind": part["kind"],
                "mirrors": mirrors,
                "pivot_spacing_mm": part.get("pivot_spacing_mm"),
                "face_spacing_mm": part.get("face_spacing_mm"),
                "resonant_frequency_hz": part.get("resonant_frequency_hz"),
                "datasheet_angle": angle,
                "beam_rating": part["beam_rating"],
                "sources": sources,
                # Only what a user should know: the measurement's workings stay in the data file
                "notes": part["notes"],
            }
        )
    return {"scanners": scanners}


def main() -> None:
    """Read each vendor's full catalogue and write the packaged one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "full_catalogs", type=Path, nargs="?", help="folder holding the full catalogues"
    )
    parser.add_argument(
        "--scanners",
        action="store_true",
        help="make the scanner catalogue from scripts/data/scanners.json (no folder needed)",
    )
    parser.add_argument(
        "--vendor",
        action="append",
        choices=[vendor.VENDOR_NAME for vendor in VENDORS],
        help="remake only this vendor's file (may be repeated); the default is every vendor",
    )
    arguments = parser.parse_args()

    if arguments.scanners:
        data = json.loads(SCANNER_DATA.read_text(encoding="utf-8"))
        packaged = package_scanners(data)
        text = json.dumps(packaged, ensure_ascii=False)
        SCANNER_OUTPUT.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
        print(f"scanners: wrote {len(packaged['scanners'])} scanners to {SCANNER_OUTPUT}")
        return
    if arguments.full_catalogs is None:
        parser.error("give the folder of full catalogues, or --scanners")

    for vendor in VENDORS:
        if arguments.vendor and vendor.VENDOR_NAME not in arguments.vendor:
            continue
        if hasattr(vendor, "package"):  # its input is not a full catalogue (black boxes)
            input_path = arguments.full_catalogs / vendor.BUILD_INPUT_PATH
            _write(vendor, vendor.package(input_path), Counter())
            for file_name, packaged in vendor.package_others(input_path).items():
                (OUTPUT_FOLDER / file_name).write_bytes(_compressed(packaged))
                print(f"{vendor.VENDOR_NAME}: wrote {file_name}")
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


def _compressed(packaged: dict) -> bytes:
    """A packaged file's bytes. mtime=0 keeps the gzip header free of a time stamp, so re-running
    the script on the same input gives an identical file (and no spurious git change)."""
    return gzip.compress(json.dumps(packaged, ensure_ascii=False).encode("utf-8"), mtime=0)


def _write(vendor: ModuleType, packaged: dict, left_out: Counter) -> None:
    """Write one vendor's packaged file, and say what it holds and what was left out."""
    output_path = OUTPUT_FOLDER / vendor.CATALOG_FILE_NAME
    output_path.write_bytes(_compressed(packaged))

    print(f"{vendor.VENDOR_NAME}: wrote {len(packaged['lenses'])} lenses to {output_path}")
    for reason, count in left_out.most_common():
        print(f"  left out {count:5d}: {reason}")


if __name__ == "__main__":
    main()
