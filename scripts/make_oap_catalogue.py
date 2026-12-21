"""Make the packaged off-axis parabola catalogue from the vendors' Zemax files (#481).

    uv run python scripts/make_oap_catalogue.py path/to/OAPs

The folder holds ``ThorLabs_OAPs`` and ``EdmundOptics_OAPs`` (a ``.zmx`` and a ``.step`` for each
part, and a ``RENAME_LOG.md`` that gives the vendors' own file names). The files are not shipped
(nor copied into the repository): only the numbers read from them, and the vendors' file names
as sources. Each file gives the parent paraboloid's curvature (so its focal length), the clear
aperture (so the diameter) and the decentre of the face from the parent's axis, which for a 90
degree part equals the reflected focal length; the script checks them against what the vendor
states in the file (Thorlabs' ``NAME``, Edmund's ``NOTE``) and stops if they disagree.

Edmund's stated size ("25.4 X 50.8") is the parent focal length, not the reflected one: its
files' decentre is twice it. EO 36591 has no ZMX (only a binary ``.ZDA``): its numbers are
entered by hand below (Rob, 2026-12-21).

The output is ``raycrafter/lenscatalog/data/off_axis_parabolas.json.gz``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path

OUTPUT = (
    Path(__file__).parents[1] / "raycrafter" / "lenscatalog" / "data" / "off_axis_parabolas.json.gz"
)
OFF_AXIS_DEG = 90.0
TOLERANCE_MM = 0.15  # between the vendor's stated size and the file's numbers (rounding)
THORLABS, EDMUND = "Thorlabs", "Edmund Optics"
THORLABS_FOLDER, EDMUND_FOLDER = "ThorLabs_OAPs", "EdmundOptics_OAPs"

# EO 36591: no ZMX, so no numbers to read (Edmund's page, Rob 2026-12-21).
HAND_ENTERED = {
    "36591": {
        "diameter_mm": 25.4,
        "parent_focal_length_mm": 76.2,
        "coating": "Protected aluminium",
        "notes": "Entered from the vendor's listing: its file is not a Zemax file.",
    }
}
# What the file's NOTE says -> the coating's name. "AL" is protected aluminium too, as
# "PROT ALUM" is: bare aluminium would soon corrode (Rob, 2026-12-21).
EDMUND_COATINGS = (
    ("BARE GOLD", "Bare gold"),
    ("PROT ALUM", "Protected aluminium"),
    (" AL ", "Protected aluminium"),
)


def read_text(path: Path) -> str:
    """A Zemax file's text (Thorlabs' are UTF-16 with a byte order mark, Edmund's ASCII)."""
    content = path.read_bytes()
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return content.decode("utf-16")
    return content.decode("latin-1")


def mirror_surface_numbers(text: str) -> tuple[float, float, float]:
    """The parent's focal length, the clear radius and the decentre (all mm) of the mirror
    surface (the one with conic -1) of a vendor's file."""
    for block in re.split(r"(?m)^SURF\s+\d+\s*$", text)[1:]:
        if re.search(r"(?m)^\s*CONI\s+-1\s*$", block):
            curvature = float(re.search(r"(?m)^\s*CURV\s+(\S+)", block).group(1))
            radius_mm = float(re.search(r"(?m)^\s*CLAP\s+\S+\s+(\S+)", block).group(1))
            decentre_mm = float(re.search(r"(?m)^\s*OBDC\s+\S+\s+(\S+)", block).group(1))
            return 1.0 / (2.0 * abs(curvature)), radius_mm, decentre_mm
    raise ValueError("no mirror surface with conic -1")


def vendor_file_names(folder: Path) -> dict[str, str]:
    """The vendors' own file names, by the name they have in the folder now (from the
    ``RENAME_LOG.md`` above it); empty if there is no log."""
    log = folder.parent / "RENAME_LOG.md"
    if not log.exists():
        return {}
    pairs = re.findall(r"(?m)^(\S+) -> (\S+)$", log.read_text(encoding="utf-8"))
    return {new: old for old, new in pairs}


def package_parabola(
    vendor: str,
    part_number: str,
    numbers: dict,
    sources: list[str],
    notes: list[str],
) -> dict:
    """One packaged record; the numbers are rounded to 4 decimals (the files carry rounding)."""
    return {
        "vendor": vendor,
        "part_number": part_number,
        "diameter_mm": round(numbers["diameter_mm"], 4),
        "parent_focal_length_mm": round(numbers["parent_focal_length_mm"], 4),
        "off_axis_deg": OFF_AXIS_DEG,
        "coating": numbers["coating"],
        "sources": sources,
        "notes": " ".join(notes),
    }


def check_close(label: str, value_mm: float, stated_mm: float) -> None:
    """Stop if a file's number is not the vendor's stated one (within rounding)."""
    if abs(value_mm - stated_mm) > TOLERANCE_MM:
        raise ValueError(
            f"{label}: the file gives {value_mm:g} mm, the vendor states {stated_mm:g}"
        )


def thorlabs_parabolas(folder: Path) -> list[dict]:
    """Thorlabs' MPD parts: the vendor states the diameter and RFL in the file's NAME (a few
    files have the "Ø" and "°" garbled by the vendor, so the pattern skips what is before the
    number)."""
    original = vendor_file_names(folder)
    records = []
    for zmx in sorted(folder.glob("*.zmx")):
        text = read_text(zmx)
        part_number = zmx.stem.split("_")[1]
        name = re.search(r"(?m)^NAME\s+(.*)$", text).group(1)
        stated = re.search(r"^\D*([\d.]+)\s*mm,\s*RFL\s*=\s*([\d.]+)\s*mm,\s*90", name)
        if stated is None or "Protected Silver" not in name:
            raise ValueError(f"{zmx.name}: cannot read the NAME {name!r}")
        parent_mm, radius_mm, decentre_mm = mirror_surface_numbers(text)
        label = f"{part_number}"
        check_close(f"{label} diameter", 2.0 * radius_mm, float(stated.group(1)))
        check_close(f"{label} RFL", decentre_mm, float(stated.group(2)))
        check_close(f"{label} RFL from curvature", 2.0 * parent_mm, float(stated.group(2)))
        numbers = {
            "diameter_mm": 2.0 * radius_mm,
            "parent_focal_length_mm": parent_mm,
            "coating": "Protected silver",
        }
        step = zmx.with_suffix(".step")
        sources = [original.get(zmx.name, zmx.name), original.get(step.name, step.name)]
        records.append(package_parabola(THORLABS, part_number, numbers, sources, []))
    return records


def edmund_coating(note: str) -> str:
    """The coating's name from the file's NOTE."""
    padded = f" {note.upper()} "
    for key, name in EDMUND_COATINGS:
        if key in padded:
            return name
    raise ValueError(f"cannot find a coating in the NOTE {note!r}")


def edmund_parabolas(folder: Path) -> list[dict]:
    """Edmund's parts: the NOTE says "diameter X parent focal length"; 36591 has no ZMX."""
    original = vendor_file_names(folder)
    records = []
    stock_numbers = sorted({path.name.split("_")[1] for path in folder.glob("EO_*")})
    for stock_number in stock_numbers:
        zmx = next(folder.glob(f"EO_{stock_number}_*.zmx"), None)
        step = next(folder.glob(f"EO_{stock_number}_*.step"))
        sources = [original.get(step.name, step.name)]
        notes: list[str] = []
        if zmx is None:
            numbers = {key: value for key, value in HAND_ENTERED[stock_number].items()}
            notes.append(numbers.pop("notes"))
            zdas = sorted(folder.glob(f"EO_{stock_number}_*.ZDA"))
            sources = [original.get(path.name, path.name) for path in zdas] + sources
        else:
            text = read_text(zmx)
            note = re.search(r"(?m)^NOTE\s+\d+\s+(.*)$", text).group(1)
            stated = re.search(r"([\d.]+)\s*X\s*([\d.]+)", note)
            parent_mm, radius_mm, decentre_mm = mirror_surface_numbers(text)
            check_close(f"{stock_number} diameter", 2.0 * radius_mm, float(stated.group(1)))
            check_close(f"{stock_number} parent f", parent_mm, float(stated.group(2)))
            if abs(decentre_mm - 2.0 * parent_mm) > TOLERANCE_MM:
                raise ValueError(f"{stock_number}: the decentre is not twice the parent's f")
            if abs(decentre_mm - 2.0 * parent_mm) > 1e-6:
                notes.append(
                    f"The file's decentre ({decentre_mm:g} mm) is {abs(decentre_mm - 2 * parent_mm):.1g} "
                    "mm from twice the parent focal length: its curvature is used, as the "
                    "vendor's listing does."
                )
            if f"NAME {stock_number}" not in text:
                notes.append("The file's header names another part; its note and drawing agree.")
            numbers = {
                "diameter_mm": 2.0 * radius_mm,
                "parent_focal_length_mm": parent_mm,
                "coating": edmund_coating(note),
            }
            sources = [original.get(zmx.name, zmx.name), *sources]
        records.append(package_parabola(EDMUND, stock_number, numbers, sources, notes))
    return records


def main() -> None:
    """Read both vendors' folders and write the packaged catalogue."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "folder", type=Path, help="the OAPs folder (ThorLabs_OAPs, EdmundOptics_OAPs)"
    )
    arguments = parser.parse_args()
    records = [
        *thorlabs_parabolas(arguments.folder / THORLABS_FOLDER),
        *edmund_parabolas(arguments.folder / EDMUND_FOLDER),
    ]
    text = json.dumps({"parabolas": records}, ensure_ascii=False)
    OUTPUT.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print(f"wrote {len(records)} off-axis parabolas to {OUTPUT}")


if __name__ == "__main__":
    main()
