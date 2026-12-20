"""Turn an Optiland JSON file into a ZMX file, so that ``zmx_import`` can read it (#479).

Optiland writes the ZMX file (``save_zemax_file``), so there is one importer for both kinds of
file. What that writer leaves out without saying, or writes so that it cannot be read back, is
refused here. It has no Qt code.
"""

from __future__ import annotations

import warnings

from optiland.fileio import load_optiland_file, save_zemax_file

from raycrafter.core.zmx_errors import ZmxImportError

# Optiland workaround (Optiland 0.6.3): its Zemax writer leaves out every other kind of aperture
# (rectangular, elliptical, ...) with no error or warning; see optiland_fix.md.
WRITTEN_APERTURES = ("RadialAperture", "OffsetRadialAperture")
# Glasses given by numbers, not by name: the writer names them "MODEL", which says nothing.
NAMELESS_GLASSES = ("IdealMaterial", "AbbeMaterial", "AbbeMaterialE")


def write_zmx_from_optiland_json(json_path: str, zmx_path: str) -> None:
    """Read an Optiland JSON file and write its system as a ZMX file.

    Raises
    ------
    ZmxImportError
        If the file cannot be read, or holds something a ZMX file would not carry.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            optic = load_optiland_file(json_path)
        except Exception as error:  # Optiland raises many kinds of error for a bad file
            raise ZmxImportError(f"Optiland could not read the file: {error}") from error
        for number, surface in enumerate(optic.surfaces.surfaces):
            _refuse_what_would_be_lost(number, surface)
        try:
            save_zemax_file(optic, zmx_path)
        except Exception as error:
            raise ZmxImportError(f"The system cannot be written as a ZMX file: {error}") from error


def _refuse_what_would_be_lost(number: int, surface) -> None:
    """Refuse a surface whose aperture or glass would not survive the ZMX file."""
    aperture = surface.aperture
    if aperture is not None and type(aperture).__name__ not in WRITTEN_APERTURES:
        raise ZmxImportError(
            f"Surface {number} has a {type(aperture).__name__}; only round apertures can be "
            "read from an Optiland file."
        )
    material = surface.material_post
    if type(material).__name__ in NAMELESS_GLASSES:
        index = float(material.n(0.5876))
        if abs(index - 1.0) > 1e-6:  # air is also an IdealMaterial
            raise ZmxImportError(
                f"Surface {number} has a glass given by its index (n = {index:.4f}), not a "
                "catalogue glass. Choose a catalogue glass in Optiland."
            )
