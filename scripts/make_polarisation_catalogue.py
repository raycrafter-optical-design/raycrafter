"""Make the packaged catalogue of wave plates, polarisers and beam splitter cubes (#592).

    uv run python scripts/make_polarisation_catalogue.py path/to/folder

The folder holds the text of Thorlabs' product pages, one file for each family, ``<page>.t``, with a
line "[row] ITEM |" for each part sold, and in ``popups`` a file for each wave plate, ``<ITEM>.txt``, the
specifications the page opens for it ("name<tab>value" lines). The pages are not shipped: only the numbers
are. What holds for a whole family is written out below, as its page states it (read 2026-12-29); the item
numbers, and the wave plates' sizes, are read from the files.

How the numbers are used:

- A limit ("> 95%", "< 0.25%") is taken as the value.
- A cube lets Tp of the p light and Tp / extinction ratio of the s light through, and turns Rs of the
  s light. What these leave of the s light is taken as lost. A broadband cube turns
  Rs / 20 of the p light (the worse end of its pages' "roughly 20:1 to 100:1"), and the rest is lost too;
  for the laser line cubes this is not stated: the most it can be, all the rest. A wire grid
  absorbs, and the p light it does not pass is taken as absorbed.
- A non-polarising cube lets through and turns the middle of what its page allows ("47 +- 10%") of
  any light; what is left is lost. Where the page has two such figures for parts of the wavelengths, the
  lower. Of the mounted ones no clear aperture is stated: that of the polarising ones in the same mounts.
- A multi-order quartz plate's page gives its thickness to 0.01 mm: its number of waves is the whole number
  (and quarter or half) nearest to what that thickness of quartz gives. The script stops where the two are
  far apart.
- The low-order plates' waves are as stated; their thickness agrees to 0.02 waves, but for the two for
  5300 nm, whose thickness (as stated: 0.30 and 0.61 mm) does not fit their waves.
- A zero-order quartz plate is two plates with air between, so four coated faces: each of the two
  faces the model has gets the reflectance of two.
- Of a superachromatic plate (six cemented plates of two crystals) only the housing's thickness is given,
  5.8 mm, and is taken for the glass's; the reflectance of its coating is assumed.
- The thickness of the zero-order plates for 1762 nm is not stated: 2.0 mm, as for 1550 nm, is assumed.
- The coatings of single wavelengths are given as good for 1% to each side.

The output is ``raycrafter/lenscatalog/data/polarisation_parts.json.gz``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections.abc import Iterator
from pathlib import Path

from raycrafter.core.glass_path import refractive_index
from raycrafter.core.materials import CALCITE_E, CRYSTALS, MGF2_CRYSTAL, QUARTZ
from raycrafter.core.windows import stated_coating_key

OUTPUT = (
    Path(__file__).parents[1] / "raycrafter" / "lenscatalog" / "data" / "polarisation_parts.json.gz"
)
VENDOR = "Thorlabs"
SAME_WAVES = (
    0.15  # how far the waves worked out from a rounded thickness may be from the whole ones
)
HALF, QUARTER, POLARISER = "half_wave_plate", "quarter_wave_plate", "linear_polariser"
KIND_WORDS = {HALF: "half-wave plate", QUARTER: "quarter-wave plate"}

BROADBAND_NM = {
    "1": (420, 680),
    "2": (620, 1000),
    "5": (700, 1300),
    "3": (900, 1300),
    "4": (1200, 1600),
}
CUBE_SIZES_MM = {"05": 5.0, "10": 10.0, "12": 12.7, "20": 20.0, "25": 25.4, "50": 50.8, "51": 50.8}
BROADBAND_TURNED_EXTINCTION = 20.0  # Rs:Rp, "roughly 20:1 to 100:1, depending on the beamsplitter"
# Of the 780 nm high power cubes the page says 780 - 808 nm
HIGH_POWER_NM = {780: (780, 808)}


def line_coating(reflectance: float, wavelength_nm: float) -> str:
    """A coating for one wavelength."""
    return stated_coating_key(
        reflectance, round(0.99 * wavelength_nm, 1), round(1.01 * wavelength_nm, 1)
    )


def item_numbers(folder: Path, page: str) -> list[str]:
    """The parts a page sells, each once; a metric one only as "ITEM/M"."""
    text = (folder / f"{page}.t").read_text(errors="replace")
    found = re.findall(r"^\[row\] ([A-Z][A-Z0-9/-]+) \|\s*$", text, flags=re.MULTILINE)
    return list(dict.fromkeys(found))


def imperial_numbers(folder: Path, page: str, pattern: str) -> Iterator[tuple[re.Match, bool]]:
    """Each part of a page whose whole number fits ``pattern``, and whether there is a metric one."""
    items = item_numbers(folder, page)
    for item in items:
        match = re.fullmatch(pattern, item)
        if match is not None:
            yield match, f"{item}/M" in items


def popup(folder: Path, item: str) -> dict[str, str]:
    """The specifications a page shows for one wave plate."""
    path = folder / "popups" / f"{item}.txt"
    text = path.read_text(errors="replace")
    for each, plain in (("\u00a0", " "), ("\u2009", " "), ("\u2013", "-"), ("\u2212", "-")):
        text = text.replace(each, plain)
    lines = text.splitlines()
    return dict(line.split("\t", 1) for line in lines if line.count("\t") == 1)


def number_in(text: str) -> float:
    """The first number of e.g. "Ø10.0 mm (Ø0.39")"."""
    match = re.search(r"\d+(?:\.\d+)?", text)
    if match is None:
        raise ValueError(f"no number in {text!r}")
    return float(match.group())


# --------------------------------------------------------------------------------- cubes


def cube_record(
    size_mm: float,
    material: str,
    coating: str,
    p_transmitted: float,
    s_turned: float,
    extinction: float,
    clear_mm: tuple[float, ...] | None,
) -> dict:
    """A cube with a coated diagonal."""
    return {
        "size_mm": size_mm,
        "material": material,
        "coating": coating,
        "p_transmitted": p_transmitted,
        "s_turned": s_turned,
        "s_transmitted": round(p_transmitted / extinction, 7),
        "clear_mm": clear_mm,
    }


def broadband_cube(size_mm: float, range_nm: tuple[float, float], item: str) -> dict:
    """The visible 50.8 mm cube is a little worse than the others."""
    p_transmitted, s_turned = (0.85, 0.93) if item == "PBS519" else (0.90, 0.95)
    coating = stated_coating_key(0.005, *range_nm)
    # The page states no clear aperture
    cube = cube_record(size_mm, "N-SF1", coating, p_transmitted, s_turned, 1000.0, None)
    return {**cube, "p_turned": round(s_turned / BROADBAND_TURNED_EXTINCTION, 7)}


def line_cube(size_mm: float, wavelength_nm: float) -> dict:
    clear_mm = round((0.7 if size_mm == 5.0 else 0.8) * size_mm, 2)
    coating = line_coating(0.0025, wavelength_nm)
    return cube_record(size_mm, "SILICA", coating, 0.95, 0.995, 3000.0, (clear_mm, clear_mm))


def high_power_cube(size_mm: float, wavelength_nm: int) -> tuple[dict, tuple[float, float]]:
    low_nm, high_nm = HIGH_POWER_NM.get(wavelength_nm, (wavelength_nm, wavelength_nm))
    clear_mm = 11.43 if size_mm == 12.7 else 22.86
    coating = stated_coating_key(0.0025, round(0.99 * low_nm, 1), round(1.01 * high_nm, 1))
    record = cube_record(size_mm, "SILICA", coating, 0.95, 0.995, 2000.0, (clear_mm, clear_mm))
    return record, (low_nm, high_nm)


def wire_grid_cube(clear_mm: tuple[float, ...] | None) -> dict:
    return {
        "size_mm": 25.4,
        "material": "N-BK7",
        "coating": stated_coating_key(0.005, 400, 700),
        "p_transmitted": 0.75,
        "s_turned": 0.70,
        "p_turned": 0.0,
        "s_transmitted": 0.00075,
        "clear_mm": clear_mm,
    }


def in_mount(cube: dict, clear_diameter_mm: float) -> dict:
    """A cube behind the round openings of its cage cube."""
    return {**cube, "clear_mm": (clear_diameter_mm,)}


def cube_parts(folder: Path) -> Iterator[dict]:
    """Every polarising cube, bare and in a cage cube."""

    def part(match, has_metric, family, words, range_nm, cube) -> dict:
        low_nm, high_nm = range_nm
        light = f"{low_nm:g} nm" if low_nm == high_nm else f"{low_nm:g}-{high_nm:g} nm"
        return {
            "part_number": match.group(),
            "vendor": VENDOR,
            "family": family,
            "description": f"{words}, {cube['size_mm']:g} mm, {light}",
            "wavelengths_nm": range_nm,
            "has_metric": has_metric,
            "cube": cube,
        }

    page = "broadband-polarizing-beamsplitter-cubes"
    for match, metric in imperial_numbers(folder, page, r"PBS(\d\d)(\d)"):
        range_nm = BROADBAND_NM["1" if match.group() == "PBS519" else match[2]]
        cube = broadband_cube(CUBE_SIZES_MM[match[1]], range_nm, match.group())
        family = "Broadband cubes"
        yield part(match, metric, family, "Broadband polarising cube", range_nm, cube)

    page = "laser-line-polarizing-beamsplitter-cubes"
    for match, metric in imperial_numbers(folder, page, r"PBS(\d\d)-(\d+)"):
        line_nm = int(match[2])
        cube = line_cube(CUBE_SIZES_MM[match[1]], line_nm)
        family = "Laser line cubes"
        yield part(match, metric, family, "Laser line polarising cube", (line_nm, line_nm), cube)

    page = "high-power-laser-line-polarizing-beamsplitter-cubes"
    for match, metric in imperial_numbers(folder, page, r"PBS(\d\d)-(\d+)-HP"):
        cube, range_nm = high_power_cube(CUBE_SIZES_MM[match[1]], int(match[2]))
        family = "High power cubes"
        yield part(match, metric, family, "High power polarising cube", range_nm, cube)

    for match, metric in imperial_numbers(
        folder, "wire-grid-polarizing-beamsplitter-cube", r"WPBS254-VIS"
    ):
        family = "Wire grid cubes"
        words, cube = "Wire grid polarising cube", wire_grid_cube(None)
        yield part(match, metric, family, words, (400, 700), cube)

    for cage, prefix, size, clear_mm in (
        ("16 mm", "CCM5", "20", 12.5),
        ("30 mm", "CCM1", "25", 20.3),
    ):
        family = f"Polarising, {cage} cage"
        page_end = f"in-{cage[:2]}-mm-cage-cubes"
        page = f"broadband-polarizing-beamsplitter-cubes-{page_end}"
        for match, metric in imperial_numbers(folder, page, rf"{prefix}-PBS{size}(\d)"):
            range_nm = BROADBAND_NM[match[1]]
            cube = in_mount(broadband_cube(CUBE_SIZES_MM[size], range_nm, ""), clear_mm)
            words = f"Broadband polarising cube in a {cage} cage cube"
            yield part(match, metric, family, words, range_nm, cube)
        page = f"laser-line-polarizing-beamsplitter-cubes-{page_end}"
        for match, metric in imperial_numbers(folder, page, rf"{prefix}-PBS{size}-(\d+)"):
            line_nm = int(match[1])
            cube = in_mount(line_cube(CUBE_SIZES_MM[size], line_nm), clear_mm)
            words = f"Laser line polarising cube in a {cage} cage cube"
            yield part(match, metric, family, words, (line_nm, line_nm), cube)

    family = "Polarising, 30 mm cage"
    page = "high-power-laser-line-polarizing-beamsplitter-cubes-mounted"
    for match, metric in imperial_numbers(folder, page, r"CCM1-PBS25-(\d+)-HP"):
        cube, range_nm = high_power_cube(25.4, int(match[1]))
        words = "High power polarising cube in a 30 mm cage cube"
        yield part(match, metric, family, words, range_nm, in_mount(cube, 20.3))
    page = "wire-grid-beamsplitter-cube-in-30-mm-cage-cube"
    for match, metric in imperial_numbers(folder, page, r"CCM1-WPBS254"):
        words = "Wire grid polarising cube in a 30 mm cage cube"
        yield part(match, metric, family, words, (400, 700), wire_grid_cube((22.9,)))


# Straight on and turned, by the R:T the page sells it as, of the visible ones and the infrared ones
SPLITS = {
    "10:90": ((0.87, 0.07), (0.87, 0.07)),
    "30:70": ((0.65, 0.26), (0.62, 0.27)),
    "50:50": ((0.47, 0.47), (0.47, 0.47)),
    "70:30": ((0.27, 0.60), (0.27, 0.67)),
    "90:10": ((0.07, 0.87), (0.07, 0.87)),
}
SPLIT_CLEAR_MM = {5.0: 3.5, 10.0: 8.0, 12.7: 10.16, 20.0: 16.0, 25.4: 20.3, 50.8: 40.6}
SPLIT_PAGES = (
    # Page, its family, size if all are the same, clear diameter of the mount
    ("non-polarizing-cube-beamsplitters-400---700-nm", "Non-polarising cubes", None, None),
    ("non-polarizing-cube-beamsplitters-700---1100-nm", "Non-polarising cubes", None, None),
    ("non-polarizing-cube-beamsplitters-1100---1600-nm", "Non-polarising cubes", None, None),
    (
        "non-polarizing-beamsplitter-cubes-in-16-mm-cage-cubes",
        "Non-polarising, 16 mm cage",
        20.0,
        12.5,
    ),
    (
        "non-polarizing-beamsplitter-cubes-in-30-mm-cage-cubes",
        "Non-polarising, 30 mm cage",
        25.4,
        20.3,
    ),
)


def size_in_mm(text: str) -> float:
    """E.g. "5 mm", or 1/2 for half an inch."""
    if text.endswith("mm"):
        return number_in(text)
    return {"1/2": 12.7, "1": 25.4, "2": 50.8}[text]


def non_polarising_cubes(folder: Path) -> Iterator[dict]:
    """Every cube that shares light of any polarisation alike. What each is, is read from the line
    below its number, e.g. "10:90 (R:T) Non-Polarizing Beamsplitter Cube, 400 - 700 nm, 5 mm"."""
    for page, family, mounted_size_mm, clear_diameter_mm in SPLIT_PAGES:
        text = (folder / f"{page}.t").read_text(errors="replace")
        for match, metric in imperial_numbers(folder, page, r"(?:CCM[15]-)?BS\d{3}"):
            item = match.group()
            sold_as = re.search(rf"^\[row\] {item} \|\s*\n(.*)$", text, flags=re.MULTILINE)
            assert sold_as is not None, item
            words_sold = " ".join(sold_as[1].split())  # some spaces are non-breaking ones
            ratio = re.search(r"\d\d:\d\d", words_sold)
            limits = re.search(r"(\d+) - (\d+) nm", words_sold)
            assert ratio is not None and limits is not None, words_sold
            range_nm = (int(limits[1]), int(limits[2]))
            if mounted_size_mm is None:
                size = re.search(r"nm, (\d+ mm|1/2|1|2)", words_sold)
                assert size is not None, words_sold
                size_mm = size_in_mm(size[1])
                clear_mm: tuple[float, ...] = (SPLIT_CLEAR_MM[size_mm],) * 2
            else:
                size_mm, clear_mm = mounted_size_mm, (clear_diameter_mm,)
            straight, turned = SPLITS[ratio.group()][range_nm != (400, 700)]
            words = "Non-polarising cube" + ("" if mounted_size_mm is None else " in a cage cube")
            yield {
                "part_number": item,
                "vendor": VENDOR,
                "family": family,
                "description": f"{words}, {ratio.group()} (turned:straight), {size_mm:g} mm, "
                f"{range_nm[0]}-{range_nm[1]} nm",
                "wavelengths_nm": range_nm,
                "has_metric": metric,
                "cube": {
                    "size_mm": size_mm,
                    "material": "N-BK7",
                    "coating": stated_coating_key(0.005, *range_nm),
                    "p_transmitted": straight,
                    "s_turned": turned,
                    "clear_mm": clear_mm,
                    "is_split": True,
                },
            }


def variable_beam_splitters(folder: Path) -> Iterator[dict]:
    """A half-wave plate that turns, in front of a cube, both in one mount (clear Ø10 mm)."""
    # Of the broadband ones: the plate's wavelengths are narrower than the cube's
    broadband_nm = {"1": (420, 680), "2": (690, 1000), "3": (900, 1200), "4": (1200, 1600)}
    for match, metric in imperial_numbers(folder, "page2", r"VA5-(\d+|PBS25(\d))"):
        # "< 2.00%" of the whole plate, so 1% a face
        plate = {"kind": HALF, "clear_mm": 10.0, "outside_mm": 12.7, "material": "QUARTZ-O"}
        plate["thickness_mm"] = 2.0  # not stated
        if match[2] is None:
            line_nm = int(match[1])
            range_nm = (line_nm, line_nm)
            plate |= {"design_wavelength_nm": line_nm, "waves": 0.5, "crystal": QUARTZ}
            plate["coating"] = line_coating(0.01, line_nm)
            cube = line_cube(25.4, line_nm)
        else:
            range_nm = broadband_nm[match[2]]
            plate |= {"design_wavelength_nm": sum(range_nm) / 2, "achromatic": True}
            plate["coating"] = stated_coating_key(0.01, *range_nm)
            cube = broadband_cube(25.4, BROADBAND_NM[match[2]], "")
        light = f"{range_nm[0]:g} nm" if match[2] is None else f"{range_nm[0]:g}-{range_nm[1]:g} nm"
        yield {
            "part_number": match.group(),
            "vendor": VENDOR,
            "family": "Variable beam splitters",
            "description": f"Variable beam splitter: half-wave plate and polarising cube, {light}",
            "wavelengths_nm": range_nm,
            "has_metric": metric,
            "plate": plate,
            "cube": in_mount(cube, 10.0),
        }


# ---------------------------------------------------------------------------- polarisers

# Clear size and glass (W, L of the drawing: the Specs table gives the mount's A for GL15's L)
GLAN_MM = {
    "GL5": (5.0, 6.5, 10.1),
    "GL10": (10.0, 12.2, 16.1),
    "GL10P": (10.0, 12.2, 16.5),
    "GL15": (15.0, 17.2, 22.2),
    "GT5": (5.0, 6.5, 10.1),
    "GT10": (10.0, 12.2, 16.1),
    "GT15": (15.0, 17.2, 22.2),
}
GLAN_COATINGS = {
    None: ((350, 2300), "Uncoated"),
    "A": ((350, 700), stated_coating_key(0.01, 350, 700)),
    "B": ((650, 1050), stated_coating_key(0.01, 650, 1050)),
    "C": ((1050, 1700), stated_coating_key(0.01, 1050, 1700)),
    "C26": ((1064, 1064), line_coating(0.0025, 1064)),
}


def glan_polarisers(folder: Path) -> Iterator[dict]:
    """The calcite prisms."""
    for name, code in (("Glan-Laser", "GL"), ("Glan-Taylor", "GT")):
        page = f"{name.lower()}-calcite-polarizers_tabName_Specs"
        for match, metric in imperial_numbers(folder, page, rf"({code}\d+P?)(?:-(\w+))?"):
            clear_mm, side_mm, length_mm = GLAN_MM[match[1]]
            range_nm, coating = GLAN_COATINGS[match[2]]
            light = "uncoated" if match[2] is None else f"{range_nm[0]}-{range_nm[1]} nm"
            yield {
                "part_number": match.group(),
                "vendor": VENDOR,
                "family": f"{name} polarisers",
                "description": f"{name} calcite polariser, {clear_mm:g} mm clear, "
                + ("1064 nm" if match[2] == "C26" else light),
                "wavelengths_nm": range_nm,
                "has_metric": metric,
                "plate": {
                    "kind": POLARISER,
                    "clear_mm": clear_mm,
                    "outside_mm": side_mm,
                    "thickness_mm": length_mm,
                    "material": CALCITE_E,
                    "coating": coating,
                    "extinction_ratio": 100_000.0,
                    "is_square": code == "GT",
                },
            }


# --------------------------------------------------------------------------- wave plates


def quartz_waves(crystal: str, thickness_mm: float, wavelength_nm: float) -> float:
    """By how many waves this much of a crystal delays its slow axis."""
    ordinary, extraordinary = (
        refractive_index(each, wavelength_nm)[0] for each in CRYSTALS[crystal]
    )
    return float(extraordinary - ordinary) * thickness_mm * 1e6 / wavelength_nm


def whole_waves(kind: str, worked_out: float, item: str) -> float:
    """The number of waves a multi-order plate has: for a quarter-wave plate a quarter or three
    quarters over a whole number, for a half-wave plate a half over."""
    first, step = (0.5, 1.0) if kind == HALF else (0.25, 0.5)
    waves = first + step * round((worked_out - first) / step)
    if abs(waves - worked_out) > SAME_WAVES:
        raise ValueError(f"{item}: its thickness gives {worked_out:.2f} waves, not near {waves:g}")
    return waves


# Page, the pattern of its item numbers (the design wavelength or centre last), kind of retardance
QUARTZ_PLATES = (
    ("mounted-multi-order-wave-plates", "Multi-order wave plates", r"WPM([QH])\d\dM-(\d+)"),
    ("mounted-low-order-wave-plates-for-mir", "Low-order wave plates", r"WPL([QH])05M-(\d+)"),
    ("mounted-zero-order-half-wave-plates", "Zero-order half-wave plates", r"WP(H)\w+-(\d+)"),
    ("mounted-zero-order-quarter-wave-plates", "Zero-order quarter-wave plates", r"WP(Q)\w+-(\d+)"),
    ("polymer-zero-order-half-wave-plates", "Polymer half-wave plates", r"WP(H)\d\dME-(\d+)"),
    ("polymer-zero-order-quarter-wave-plates", "Polymer quarter-wave plates", r"WP(Q)\d\dME-(\d+)"),
)
# Page, its family, the item numbers' pattern
ACHROMATIC_PLATES = (
    ("mounted-quartz-zero-order-achromatic-wave-plates", "Achromatic wave plates", r"A([QH])WP.*"),
    ("mounted-polymer-zero-order-achromatic-wave-plates", "Achromatic wave plates", r"A([QH])WP.*"),
    ("mounted-polymer-precision-achromatic-wave-plates", "Achromatic wave plates", r"PA([QH])WP.*"),
    ("mounted-superachromatic-wave-plates", "Superachromatic wave plates", r"SA([QH])WP.*"),
)
SUPERACHROMATIC_REFLECTANCE = "1.0%"  # of a face: assumed, as their page states none
# Of the zero-order plates for 1762 nm, whose thickness is not stated: about that of the 1550 nm ones
THICKNESS_1762 = "2.0 mm"
KIND_OF_LETTER = {"H": HALF, "Q": QUARTER}
MIR_WAVES = {  # of the low-order magnesium fluoride plates, by design wavelength (their page's table)
    HALF: {2500: 1.5, 2713: 1.5, 2940: 1.5, 3500: 1.5, 4000: 1.5, 4500: 1.5, 5300: 0.5},
    QUARTER: {2500: 1.25, 2713: 1.25, 2940: 1.25, 3500: 0.75, 4000: 0.75, 4500: 0.75, 5300: 0.75},
}


def spec(specs: dict[str, str], *names: str) -> str:
    """The first of these specifications a plate has, "" if none. A name may be followed by a
    footnote's letter or more words ("Reflectancea (in AR Coating Range)")."""
    return next((specs[key] for name in names for key in specs if key.startswith(name)), "")


def millimetres(text: str) -> float:
    """The length in mm of e.g. "12.7 +0/-0.10 mm" or "1.00 \u00b1 0.008'' (25.4 \u00b1 0.2 mm)"."""
    tolerance = r"(?:\s*(?:\u00b1\s*[\d.]+|\+[\d.]+\s*/\s*-[\d.]+))?"
    match = re.search(rf"(\d+(?:\.\d+)?){tolerance}\s*mm", text)
    if match is None:  # the unit left out: 'Ø22.8 (Ø0.90")', if the inches agree
        match = re.search(r'(\d+(?:\.\d+)?) \(Ø?(\d+(?:\.\d+)?)"\)', text)
        if match is None or abs(float(match[1]) - 25.4 * float(match[2])) > 0.2:
            raise ValueError(f"no length in mm in {text!r}")
    return float(match[1])


def sizes_of(specs: dict[str, str]) -> dict:
    """The clear aperture, and the diameter and thickness out of the mount, that a page states.
    Where it leaves out the diameter, the clear one; of a superachromatic plate it gives only the
    housing's thickness."""
    clear = spec(specs, "Clear Aperture")
    return {
        "clear_mm": millimetres(clear),
        "outside_mm": millimetres(spec(specs, "Unmounted Diameter", "Optic Diameter") or clear),
        "thickness_mm": millimetres(
            spec(
                specs,
                "Unmounted Thickness",
                "Wave Plate Thickness",
                "Optic Thickness",
                "Housing Thickness",
            )
        ),
    }


def polymer_glass(specs: dict[str, str], item: str) -> str:
    """The glass on both sides of a polymer plate, e.g. "Liquid Crystal Polymer Between N-BK7
    Glass Plates"."""
    stated = spec(specs, "Material")
    for name, material in (("BK7", "N-BK7"), ("Suprasil", "SILICA"), ("CaF2", "CAF2")):
        if name in stated:
            return material
    raise ValueError(f"{item}: unknown glass {stated!r}")


def coated_range_nm(specs: dict[str, str], wavelength_nm: float) -> tuple[float, float]:
    """The wavelengths a plate's coating is for, e.g. "350 - 700 nm"; round its line if one."""
    stated = spec(specs, "AR Coating", "Broadband AR Coating")
    numbers = [float(each) for each in re.findall(r"\d+(?:\.\d+)?", stated)]
    if len(numbers) >= 2:
        return numbers[0], numbers[1]
    return round(0.99 * wavelength_nm, 1), round(1.01 * wavelength_nm, 1)


def reflectance_of(specs: dict[str, str], item: str) -> float:
    """Of one surface, e.g. "<0.25% Per Surface"."""
    stated = spec(specs, "Reflectance", "Average Reflectance")
    if not stated:
        if not item.startswith("SA"):
            raise ValueError(f"{item}: no reflectance stated")
        stated = SUPERACHROMATIC_REFLECTANCE
    return number_in(stated) / 100.0


def wave_plates(folder: Path, partial: bool) -> Iterator[dict]:
    """Every mounted wave plate for one wavelength. ``partial``: leave out those whose
    specifications are not in the folder yet."""
    for page, family, pattern in QUARTZ_PLATES:
        for match, metric in imperial_numbers(folder, page, pattern):
            item, kind, line_nm = match.group(), KIND_OF_LETTER[match[1]], int(match[2])
            specs = popup(folder, item) if (folder / "popups" / f"{item}.txt").exists() else {}
            if not specs and partial:
                continue
            if line_nm == 1762:
                specs.setdefault("Unmounted Thickness", THICKNESS_1762)
            sizes = sizes_of(specs)
            waves, crystal, material = (0.5 if kind == HALF else 0.25), QUARTZ, "QUARTZ-O"
            faces, words = 1, family.split(" ")[0]  # coated surfaces to each of the model's two
            if words == "Multi-order":
                worked_out = quartz_waves(QUARTZ, sizes["thickness_mm"], line_nm)
                waves = whole_waves(kind, worked_out, item)
            elif words == "Low-order":
                waves, crystal, material = MIR_WAVES[kind][line_nm], MGF2_CRYSTAL, "MGF2-O"
            elif words == "Polymer":
                waves, crystal = None, ""  # a liquid crystal, whose dispersion is not stated
                material = polymer_glass(specs, item)
            else:
                faces = 2
            coating = stated_coating_key(
                round(faces * reflectance_of(specs, item), 6), *coated_range_nm(specs, line_nm)
            )
            yield {
                "part_number": item,
                "vendor": VENDOR,
                "family": family,
                "description": f"{words} {KIND_WORDS[kind]}, mounted, "
                f"{sizes['clear_mm']:g} mm clear, {line_nm} nm",
                "wavelengths_nm": (line_nm, line_nm),
                "has_metric": metric,
                "plate": {
                    "kind": kind,
                    **sizes,
                    "material": material,
                    "coating": coating,
                    "design_wavelength_nm": line_nm,
                    "waves": waves,
                    "crystal": crystal,
                },
            }


def achromatic_plates(folder: Path, partial: bool) -> Iterator[dict]:
    """Every wave plate that keeps its retardance over a range of wavelengths."""
    for page, family, pattern in ACHROMATIC_PLATES:
        ranges = design_ranges_nm(folder, page)
        for match, metric in imperial_numbers(folder, page, pattern):
            item, kind = match.group(), KIND_OF_LETTER[match[1]]
            specs = popup(folder, item) if (folder / "popups" / f"{item}.txt").exists() else {}
            if not specs and partial:
                continue
            stated = re.search(
                r"(\d+) - (\d+) nm", spec(specs, "Design Wavelength Range", "Wavelength Range")
            )
            range_nm = ranges[item] if stated is None else (float(stated[1]), float(stated[2]))
            sizes = sizes_of(specs)
            words = "Superachromatic" if family.startswith("Super") else "Achromatic"
            is_polymer = "ME" in item
            faces = 2 if item.startswith(("AQWP05M-", "AHWP05M-", "AQWP10M-", "AHWP10M-")) else 1
            material = "QUARTZ-O"
            if words == "Superachromatic":  # half of its plates; the data of quartz end at 2053 nm
                material = "MGF2-O"
            elif is_polymer:
                material = polymer_glass(specs, item)
            coating = stated_coating_key(
                round(faces * reflectance_of(specs, item), 6), *coated_range_nm(specs, range_nm[0])
            )
            yield {
                "part_number": item,
                "vendor": VENDOR,
                "family": family,
                "description": f"{words} {KIND_WORDS[kind]}, mounted, {sizes['clear_mm']:g} mm "
                f"clear, {range_nm[0]:g}-{range_nm[1]:g} nm",
                "wavelengths_nm": range_nm,
                "has_metric": metric,
                "plate": {
                    "kind": kind,
                    **sizes,
                    "material": material,
                    "coating": coating,
                    "design_wavelength_nm": round(sum(range_nm) / 2),
                    "achromatic": True,
                },
            }


def design_ranges_nm(folder: Path, page: str) -> dict[str, tuple[float, float]]:
    """The first range of wavelengths in each part's row of a page's tables."""
    text = (folder / f"{page}.t").read_text(errors="replace")
    rows = re.findall(r"^\[row\]\s+(\S+) \|(.*(?:\n(?!\[row\]).*)?)", text, flags=re.MULTILINE)
    found = {}
    for item, row in rows:
        limits = re.search(r"(\d{3,4}) - (\d{3,4}) nm", row)
        if limits is not None:
            found[item] = (float(limits[1]), float(limits[2]))
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--partial", action="store_true", help="skip plates with no popup file")
    arguments = parser.parse_args()
    folder = arguments.folder
    parts = [
        *cube_parts(folder),
        *non_polarising_cubes(folder),
        *variable_beam_splitters(folder),
        *glan_polarisers(folder),
        *wave_plates(folder, arguments.partial),
        *achromatic_plates(folder, arguments.partial),
    ]
    numbers = [part["part_number"] for part in parts]
    if len(set(numbers)) != len(numbers):
        raise SystemExit("a part number is there twice")
    text = json.dumps({"source": "Thorlabs product pages, 2026-12-29", "parts": parts}, indent=1)
    OUTPUT.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print(f"{len(parts)} parts in {OUTPUT}")


if __name__ == "__main__":
    main()
