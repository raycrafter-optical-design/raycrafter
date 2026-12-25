"""Make the glass data RayCrafter ships for a Zemax glass catalogue (#216).

Zemax holds each catalogue in an ``.AGF`` file. Optiland's database lacks some of their
glasses by name (old Schott and Sumita names such as BK7, SF3, K50 and LASFN8), and holds
others with different data (B270, a four-digit table). RayCrafter ships those, with their
formulas and coefficients as the file gives them, in ``raycrafter/core/material_data/zemax_glass/
<CATALOGUE>.json`` (see ``raycrafter.core.glass_catalogues``). Only glasses Optiland lacks under
the name are copied, and, for the names given with ``--override``, those it has with other
data: use that only where Zemax's own index for the glass is known (B270 for Schott: Zemax
1.5230783 at 587.6 nm, Optiland 1.5229977). Elsewhere Optiland's data are kept, since which
version of a catalogue the user's Zemax holds is not known.

    uv run python scripts/make_zemax_glass_data.py SCHOTT path/to/SCHOTT.AGF --override B270
    uv run python scripts/make_zemax_glass_data.py SUMITA path/to/Sumita.agf
    uv run python scripts/make_zemax_glass_data.py MISC path/to/MISC.AGF --no-absorption

MISC and INFRARED are made with ``--no-absorption``: RayCrafter had no absorption data for
CaF2, MgF2 and the like, and what their transmittances would say was not checked.

Five of Zemax's formulas are converted, each to the refractiveindex.info formula that is the
same algebra: Schott's (AGF formula 1) to formula 3, Sellmeier 1 (2) and Sellmeier 4 (9) to
formula 2, Herzberger (3) to formula 7 and Conrady (5) to formula 5. Schott and Sellmeier 1
cover the data of Schott, Sumita, Hoya, CDGM, Ohara and Corning, and a check against the
indices Zemax itself gave (evaluation repo, designs that name B270, K50, BASF2, LASFN8, ...)
agreed to 1e-15. Herzberger, Conrady and Sellmeier 4 were added for LightPath's BD2 and
NICHIA_MELT1 and the INFRARED crystals (ZNS_IR, GAAS, GERMANIUM; #144); tests check them against
Zemax's formulas written out. A glass of another formula is listed as left out.

A catalogue Zemax has but ``glass_catalogues.DEFAULT_CATALOGUES`` does not list must be added
there too (at the end, so that it takes no name from a catalogue already searched).
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np

from raycrafter.core import glass_catalogues

OUTPUT_FOLDER = glass_catalogues.SHIPPED_FOLDER
SAME_INDEX = 2e-7  # glasses closer than this at the compared wavelengths are the same data
COMPARED_UM = np.linspace(0.45, 0.65, 9)
SCHOTT_FORMULA, SELLMEIER_1, HERZBERGER, CONRADY, SELLMEIER_4 = 1, 2, 3, 5, 9
CONVERTED_FORMULAS = (SCHOTT_FORMULA, SELLMEIER_1, HERZBERGER, CONRADY, SELLMEIER_4)
D_LINE_UM = 0.5875618
# A file's stated n_d may differ from its coefficients by this much (it is rounded, and some
# entries are a little off); more means the entry is wrong, and it is left out.
NO_DISAGREEMENT = 1e-3

# Glasses whose entry gives two transmittances at each wavelength, of which the second is kept.
# Ohara's L-LAH85 has the older L-LAH85's and then L-LAH85V's (as Ohara's own L-LAH85V entry
# lists them), while its coefficients, density and thermal data are all L-LAH85V's.
SECOND_TRANSMITTANCE_KEPT = {("OHARA", "L-LAH85")}


def read_agf(path: Path) -> tuple[str, dict[str, dict]]:
    """The file's first comment line, and its glasses by name: formula number, nd, vd, the
    dispersion coefficients (``CD``), the wavelength range in um (``LD``) and the internal
    transmittances (``IT``: wavelength in um, transmittance, thickness in mm)."""
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "latin-1")
    comment = ""
    glasses: dict[str, dict] = {}
    current: dict | None = None
    for line in text.replace("\r", "").split("\n"):
        words = line.split()
        if not words:
            continue
        if words[0] == "CC" and not comment:
            comment = line[2:].strip()
        elif words[0] == "NM":
            current = {
                "formula": int(float(words[2])),
                "nd": float(words[4]),
                "vd": float(words[5]),
            }
            glasses[words[1]] = current
        elif current is not None and words[0] == "CD":
            current["coefficients"] = [float(word) for word in words[1:]]
        elif current is not None and words[0] == "LD":
            current["range_um"] = [float(word) for word in words[1:3]]
        elif current is not None and words[0] == "IT" and len(words) >= 4:
            current.setdefault("transmittance", []).append([float(word) for word in words[1:4]])
    return comment, glasses


def record(name: str, glass: dict, catalogue: str, comment: str, absorbs: bool = True) -> dict:
    """The glass in refractiveindex.info's file layout (the formula of the same algebra)."""
    coefficients = glass["coefficients"]
    if glass["formula"] == SELLMEIER_1:
        # n^2 = 1 + sum K lambda^2 / (lambda^2 - L): formula 2, with no constant term.
        kind, numbers = "formula 2", [0.0, *coefficients[:6]]
    elif glass["formula"] == SELLMEIER_4:
        # n^2 = A + B l^2 / (l^2 - C) + D l^2 / (l^2 - E): formula 2 with the constant A - 1.
        a, b, c, d, e = coefficients[:5]
        kind, numbers = "formula 2", [a - 1.0, b, c, d, e]
    elif glass["formula"] == HERZBERGER:
        # n = A + B L + C L^2 + D l^2 + E l^4 + F l^6, L = 1 / (l^2 - 0.028): formula 7.
        kind, numbers = "formula 7", coefficients[:6]
    elif glass["formula"] == CONRADY:
        # n = n0 + A / l + B / l^3.5: formula 5 (n = c0 + c1 l^c2 + ...), powers given.
        n0, a, b = coefficients[:3]
        kind, numbers = "formula 5", [n0, a, -1, b, -3.5]
    else:
        # n^2 = a0 + a1 l^2 + a2 l^-2 + a3 l^-4 + a4 l^-6 + a5 l^-8: formula 3, powers given.
        a = coefficients[:6]
        kind = "formula 3"
        numbers = [a[0], a[1], 2, a[2], -2, a[3], -4, a[4], -6, a[5], -8]
    low, high = glass.get("range_um", [0.3, 2.5])
    data = [
        {
            "type": kind,
            "wavelength_range": f"{low!r} {high!r}",
            "coefficients": " ".join(repr(float(number)) for number in numbers),
        }
    ]
    transmittances = glass.get("transmittance", [])
    if (catalogue, name) in SECOND_TRANSMITTANCE_KEPT:
        transmittances = list({row[0]: row for row in transmittances}.values())
    absorption = extinction_table(transmittances) if absorbs else ""
    if absorption:
        data.append({"type": "tabulated k", "data": absorption})
    return {
        "REFERENCES": f"Zemax {catalogue}.AGF ({comment})",
        "COMMENTS": f"{name}: nd {glass['nd']}, Vd {glass['vd']}",
        "DATA": data,
    }


def extinction_table(transmittances: list[list[float]]) -> str:
    """The extinction coefficient k at each wavelength where the file gives an internal
    transmittance, as refractiveindex.info's table text ("" if fewer than two points).

    A transmittance t over a thickness d (mm) means an absorption coefficient -ln(t) / d, and
    k = alpha * wavelength / (4 pi). A transmittance of 0 or less has no k and is left out.
    """
    rows = []
    for wavelength_um, transmittance, thickness_mm in transmittances:
        if transmittance <= 0.0 or thickness_mm <= 0.0:
            continue
        alpha_per_um = max(-math.log(min(transmittance, 1.0)), 0.0) / (thickness_mm * 1000.0)
        rows.append(f"{wavelength_um!r} {alpha_per_um * wavelength_um / (4.0 * math.pi):.6g}")
    return "\n".join(rows) + "\n" if len(rows) >= 2 else ""


def differs_from_optiland(entry: glass_catalogues.GlassEntry, shipped: glass_catalogues.GlassEntry):
    """True if the data differ from Optiland's glass of the same name and catalogue."""
    ours = np.ravel(glass_catalogues.material_of(shipped).n(COMPARED_UM))
    theirs = np.ravel(glass_catalogues.material_of(entry).n(COMPARED_UM))
    return bool(np.abs(ours - theirs).max() > SAME_INDEX)


def main() -> None:
    """Write the catalogue's file and say what it holds and what was left out."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("catalogue", help="Zemax's name of the catalogue, e.g. SCHOTT")
    parser.add_argument("agf_file", type=Path)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="NAME",
        help="copy this glass although Optiland has it, when the data differ",
    )
    parser.add_argument(
        "--no-absorption",
        action="store_true",
        help="leave out the internal transmittances (kept as absorption data otherwise)",
    )
    arguments = parser.parse_args()
    overrides = {name.upper() for name in arguments.override}
    catalogue = glass_catalogues.catalogue_name(arguments.catalogue)

    comment, glasses = read_agf(arguments.agf_file)
    in_optiland = glass_catalogues._in_optiland(catalogue)
    kept: dict[str, dict] = {}
    left_out: dict[str, list[str]] = {
        "formula not converted": [],
        "n_d not that of its coefficients": [],
        "same as Optiland's": [],
        "Optiland has it with other data": [],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, glass in sorted(glasses.items()):
            if glass["formula"] not in CONVERTED_FORMULAS or "coefficients" not in glass:
                left_out["formula not converted"].append(name)
                continue
            entry = glass_catalogues.GlassEntry(
                catalogue,
                name,
                record=record(name, glass, catalogue, comment, not arguments.no_absorption),
            )
            stated_nd = glass["nd"]
            computed_nd = float(np.ravel(glass_catalogues.material_of(entry).n(D_LINE_UM))[0])
            if stated_nd > 1.2 and abs(computed_nd - stated_nd) > NO_DISAGREEMENT:
                left_out["n_d not that of its coefficients"].append(name)
                continue
            optiland_entry = in_optiland.get(name.upper())
            if optiland_entry is not None and name.upper() not in overrides:
                same = not differs_from_optiland(optiland_entry, entry)
                left_out[
                    "same as Optiland's" if same else "Optiland has it with other data"
                ].append(name)
                continue
            kept[name] = entry.record
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    path = OUTPUT_FOLDER / f"{catalogue}.json"
    path.write_text(
        json.dumps({"catalogue": catalogue, "source": comment, "glasses": kept}, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"{path}: {len(kept)} glasses of {len(glasses)} in the file")
    for reason, names in left_out.items():
        print(f"  left out, {reason}: {len(names)}")
    for reason in (
        "formula not converted",
        "n_d not that of its coefficients",
        "Optiland has it with other data",
    ):
        if left_out[reason]:
            print("   ", ", ".join(left_out[reason]))


if __name__ == "__main__":
    main()
