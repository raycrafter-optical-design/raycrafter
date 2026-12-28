"""Make the list of glasses Zemax takes over other wavelengths than RayCrafter's data say.

Zemax refuses to trace a glass at a wavelength outside the limits of its catalogue entry (``LD``
in the ``.AGF`` file). For most glasses the data RayCrafter uses have the same limits. Those that
differ, mostly Ohara's, are written to ``raycrafter/core/material_data/zemax_glass_ranges.json``,
which ``raycrafter.core.zmx_glass_range`` reads. Only limits are written: no index changes.

    uv run python scripts/make_zemax_glass_ranges.py path/to/folder/of/AGF/files
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from make_zemax_glass_data import read_agf

from raycrafter.core.glass_catalogues import (
    DEFAULT_CATALOGUES,
    catalogue_glasses,
    formula_range_um,
    material_of,
)
from raycrafter.core.zmx_glass_range import RANGES_FILE

SAME_LIMIT_UM = 1e-4


def main() -> None:
    """Compare the limits of every glass both have, and write those that differ."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("agf_folder", type=Path)
    files = {path.stem.upper(): path for path in parser.parse_args().agf_folder.iterdir()}

    different: dict[str, dict[str, list[float]]] = {}
    for catalogue in DEFAULT_CATALOGUES:
        if catalogue not in files:
            print(f"No file for {catalogue}: its glasses keep the limits of RayCrafter's data")
            continue
        in_zemax = {name.upper(): glass for name, glass in read_agf(files[catalogue])[1].items()}
        for name, entry in sorted(catalogue_glasses(catalogue).items()):
            zemax_um = in_zemax.get(name, {}).get("range_um")
            if zemax_um is None:
                continue
            ours_um = formula_range_um(material_of(entry))
            if ours_um is None or any(
                abs(ours - zemax) > SAME_LIMIT_UM
                for ours, zemax in zip(ours_um, zemax_um, strict=True)
            ):
                different.setdefault(catalogue, {})[name] = zemax_um
    rows = [
        f' "{catalogue}": {{\n'
        + ",\n".join(
            f"  {json.dumps(name)}: {json.dumps(limits)}" for name, limits in found.items()
        )
        + "\n }"
        for catalogue, found in different.items()
    ]
    RANGES_FILE.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf-8")
    print({catalogue: len(found) for catalogue, found in different.items()})


if __name__ == "__main__":
    main()
