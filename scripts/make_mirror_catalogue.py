"""Make the packaged catalogue of Edmund Optics' curved mirrors from their prescriptions (#534).

    uv run python scripts/make_mirror_catalogue.py path/to/folder/of/full/catalogues

The folder is the one ``make_catalogs.py`` reads, and the full catalogue is Edmund's
(``edmund_optics.BUILD_INPUT_PATH``). Each mirror's radius, conic constant and sizes are read
from its prescription, and its coating from its description, where that states one. Only these
numbers are packaged, not the prescriptions. Offered are (Rob, 2026-12-22):

- concave spherical, on-axis parabolic, convex and elliptical mirrors, each coating a part of its
  own, except mirrors with a hole through the middle (all of the elliptical ones have one);
- off-axis parabolas of 90 degrees only. A part that ``make_oap_catalogue.py`` has packaged
  already is kept as it is there, and the script says where the two differ.

The script prints how many of each family it packaged and left out, and stops if a mirror's
focal length is not the catalogue's. The descriptions do not say reliably what the second number
in "25.4 X 50.8" is (the parent's focal length for some off-axis parabolas, the reflected one for
others), so no size is taken from them.

The output is ``raycrafter/lenscatalog/data/edmund_mirrors.json.gz``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

from raycrafter.lenscatalog.catalog import (
    COATING_NOT_STATED,
    UNCOATED,
    read_packaged_catalog,
)
from raycrafter.lenscatalog.edmund_optics import BUILD_INPUT_PATH, VENDOR_NAME
from raycrafter.lenscatalog.mirrors import SHAPE_NAMES
from raycrafter.lenscatalog.off_axis_parabolas import (
    CATALOG_FILE_NAME as OFF_AXIS_FILE_NAME,
)
from raycrafter.lenscatalog.off_axis_parabolas import (
    EDMUND_MIRRORS_FILE_NAME,
)

OUTPUT = (
    Path(__file__).parents[1] / "raycrafter" / "lenscatalog" / "data" / EDMUND_MIRRORS_FILE_NAME
)
MIRROR_CATEGORY = "Mirrors"  # in the full catalogue
OFF_AXIS_FAMILY = "Off-axis parabolic mirrors"
SOURCE_KEYS = ["vendor", "built_on"]  # what is kept of where the full catalogue came from
SOURCES = ["Edmund Optics' Zemax catalogue"]

OFF_AXIS_DEG = 90.0
ANGLE_TOLERANCE_DEG = 0.1  # 37248's decentre is rounded, and gives 89.94 degrees
FOCAL_LENGTH_TOLERANCE = 5e-3  # relative: the full catalogue's are rounded
SIZE_TOLERANCE_MM = 0.15  # between a description's diameter and the prescription's

# What a description says -> the coating's name; the first found counts. "AL" alone is protected
# aluminium too, as in ``make_oap_catalogue.py`` (Rob, 2026-12-21).
COATINGS = (
    (r"UV EN ALUM|UV AL", "UV enhanced aluminium"),
    (r"ENH AL|EN AL", "Enhanced aluminium"),
    (r"BARE GOLD", "Bare gold"),
    (r"PROT GOLD", "Protected gold"),
    (r"GOLD|AU", "Gold"),
    (r"SILV", "Silver"),
    (r"COLD", "Cold mirror"),
    (r"UNCOATED|UNCTD", UNCOATED),
    (r"PROT ALUM|PROT AL|PR AL|AL", "Protected aluminium"),
)


class LeftOut(Exception):
    """A mirror that is not offered; the message says why."""


def coating_name(description: str) -> str:
    """The coating a description states, e.g. "MIRROR SPH 2.00IN F/1.0 PR AL"."""
    for pattern, name in COATINGS:
        if re.search(rf"\b(?:{pattern})\b", description.upper()):
            return name
    return COATING_NOT_STATED


def mirror_surface(prescription: str) -> str:
    """The lines of the prescription's one mirror surface."""
    blocks = re.split(r"(?m)^SURF\s+\d+\s*$", prescription)[1:]
    mirrors = [block for block in blocks if re.search(r"(?m)^\s*GLAS\s+MIRROR\b", block)]
    if len(mirrors) != 1:
        raise ValueError(f"{len(mirrors)} mirror surfaces, not one")
    return mirrors[0]


def numbers_after(keyword: str, surface: str) -> list[float]:
    """The first two numbers after a keyword of a surface; empty if it is not there."""
    found = re.search(rf"(?m)^\s*{keyword}\s+(\S+)(?:[ \t]+(\S+))?", surface)
    return [] if found is None else [float(number) for number in found.groups() if number]


def aperture_radius_mm(surface: str) -> float:
    """The radius of a mirror's circular aperture; ``LeftOut`` if it has a hole."""
    inner_mm, outer_mm = numbers_after("(?:CLAP|FLAP)", surface)
    if inner_mm > 0.0:
        raise LeftOut("a hole through the middle")
    return outer_mm


def check_focal_length(part_number: str, focal_length_mm: float, stated_mm: float) -> None:
    """Stop if a prescription's focal length is not the full catalogue's, sign included."""
    if not math.isclose(focal_length_mm, stated_mm, rel_tol=FOCAL_LENGTH_TOLERANCE):
        raise ValueError(f"{part_number}: f {focal_length_mm:g} mm, but {stated_mm:g} is stated")


def on_axis_record(part_number: str, record: dict) -> dict:
    """One packaged on-axis mirror; ``LeftOut`` if it is not offered."""
    surface = mirror_surface(record["zmx"])
    aperture_mm = aperture_radius_mm(surface)
    # The file's light comes along +z, so a concave mirror's curvature is negative there.
    radius_mm = round(-1.0 / numbers_after("CURV", surface)[0], 4)
    conic = (numbers_after("CONI", surface) or [0.0])[0]
    if conic not in SHAPE_NAMES:
        raise ValueError(f"{part_number}: conic constant {conic:g} has no name")
    check_focal_length(part_number, 0.5 * radius_mm, record["efl_mm"])
    # A few files give the clear radius as the aperture and the mirror's as DIAM, or the other
    # way round (35726522, 35726000): the smaller is the clear one.
    radii_mm = [aperture_mm, *(numbers_after(key, surface)[0] for key in ("DIAM", "MEMA"))]
    return {
        "vendor": VENDOR_NAME,
        "part_number": part_number,
        "family": record["family"],
        "radius_mm": radius_mm,
        "conic": conic,
        "clear_diameter_mm": round(2.0 * min(radii_mm), 4),
        "mechanical_diameter_mm": round(2.0 * max(radii_mm), 4),
        "coating": coating_name(record["description"]),
        "stated_focal_length_mm": record["efl_mm"],
        "sources": SOURCES,
    }


def off_axis_record(part_number: str, record: dict) -> dict:
    """One packaged off-axis parabola, with the keys of ``make_oap_catalogue.package_parabola``;
    ``LeftOut`` if it is not offered.

    The angle is that at which light along the parent's axis is turned where the face's centre is:
    a parabola of focal length f at a height h turns it by 2 atan(h / 2 f). The file's image plane
    is not used: in many it is at the mirror.
    """
    surface = mirror_surface(record["zmx"])
    aperture_mm = aperture_radius_mm(surface)
    if numbers_after("CONI", surface) != [-1.0]:
        raise ValueError(f"{part_number}: not a parabola")
    parent_mm = -0.5 / numbers_after("CURV", surface)[0]
    decentre_mm = math.hypot(*numbers_after("OBDC", surface))
    angle_deg = 2.0 * math.degrees(math.atan(decentre_mm / (2.0 * parent_mm)))
    if abs(angle_deg - OFF_AXIS_DEG) > ANGLE_TOLERANCE_DEG:
        raise LeftOut("not 90 degrees")
    check_focal_length(part_number, parent_mm, record["efl_mm"])
    diameter_mm = round(2.0 * aperture_mm, 4)
    notes = ""
    stated = re.search(r"([\d.]+)\s*(?:MM)?\s*X", record["description"].upper())
    if stated and abs(float(stated.group(1)) - diameter_mm) > SIZE_TOLERANCE_MM:
        notes = (
            f"The vendor's description gives a diameter of {float(stated.group(1)):g} mm; its "
            f"Zemax file's {diameter_mm:g} mm is used."
        )
    return {
        "vendor": VENDOR_NAME,
        "part_number": part_number,
        "diameter_mm": diameter_mm,
        "parent_focal_length_mm": round(parent_mm, 4),
        "off_axis_deg": OFF_AXIS_DEG,
        "coating": coating_name(record["description"]),
        "stated_focal_length_mm": record["efl_mm"],  # the parent's
        "sources": SOURCES,
        "notes": notes,
    }


def without_parts_packaged_already(parabolas: list[dict]) -> list[dict]:
    """The off-axis parabolas that ``make_oap_catalogue.py`` has not packaged; prints where one
    it has differs."""
    packaged = {
        record["part_number"]: record
        for record in read_packaged_catalog(OFF_AXIS_FILE_NAME)["parabolas"]
        if record["vendor"] == VENDOR_NAME
    }
    new = []
    for record in parabolas:
        kept = packaged.get(record["part_number"])
        if kept is None:
            new.append(record)
            continue
        for key in ("diameter_mm", "parent_focal_length_mm", "coating"):
            if kept[key] != record[key]:
                print(f"{kept['part_number']}: kept {key} {kept[key]}, not {record[key]}")
    return new


def main() -> None:
    """Read Edmund's full catalogue and write the packaged mirrors."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="the folder of full catalogues")
    folder = parser.parse_args().folder
    full_catalog = json.loads((folder / BUILD_INPUT_PATH).read_text(encoding="utf-8"))

    on_axis: list[dict] = []
    off_axis: list[dict] = []
    counts: Counter = Counter()
    for part_number, record in full_catalog["lenses"].items():
        if record["category"] != MIRROR_CATEGORY:
            continue
        family = record["family"]
        try:
            if family == OFF_AXIS_FAMILY:
                off_axis.append(off_axis_record(part_number, record))
            else:
                on_axis.append(on_axis_record(part_number, record))
        except LeftOut as reason:
            counts[family, f"left out: {reason}"] += 1
            print(f"{part_number} left out: {reason}")
        else:
            counts[family, "offered"] += 1

    source = {key: full_catalog["source"][key] for key in SOURCE_KEYS}
    packaged = {
        "source": source,
        "on_axis": on_axis,
        "off_axis": without_parts_packaged_already(off_axis),
    }
    text = json.dumps(packaged, ensure_ascii=False)
    OUTPUT.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    for (family, outcome), count in sorted(counts.items()):
        print(f"{family}: {count} {outcome}")
    print(f"wrote {len(on_axis)} + {len(packaged['off_axis'])} mirrors to {OUTPUT}")


if __name__ == "__main__":
    main()
