"""Turn an Optiland system or JSON file into a ZMX file, so that ``zmx_import`` can read it
(#479).

Optiland writes the ZMX file (``save_zemax_file``), so there is one importer for both kinds of
file. What that writer leaves out without saying, or writes so that it cannot be read back, is
refused here. The examples built from Optiland's own sample lenses (``core.examples``) come in
the same way (``import_optic``), sized by how far their light reaches (``ray_semi_apertures_mm``).
It has no Qt code.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
from optiland.fileio import load_optiland_file, save_zemax_file
from optiland.materials import Material
from optiland.optic import Optic

from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_import import ZmxImport, load_zmx
from raycrafter.lenscatalog.catalog import LensCatalog

# Optiland workaround (Optiland 0.6.3): its Zemax writer writes a rectangle as a circle, and
# leaves out other apertures, with no error or warning; see optiland_fix.md.
WRITTEN_APERTURES = ("RadialAperture", "OffsetRadialAperture")
# Glasses given by numbers, not by name: the writer names them "MODEL", which says nothing.
NAMELESS_GLASSES = ("IdealMaterial", "AbbeMaterial", "AbbeMaterialE")
EDGE_RAYS = 64  # traced round the rim of the pupil, for each field and wavelength


def read_optiland_json(json_path: str) -> Optic:
    """The system in an Optiland JSON file.

    Raises
    ------
    ZmxImportError
        If Optiland cannot read the file.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return load_optiland_file(json_path)
        except Exception as error:  # Optiland raises many kinds of error for a bad file
            raise ZmxImportError(f"Optiland could not read the file: {error}") from error


def write_zmx_from_optic(optic: Optic, zmx_path: str) -> None:
    """Write an Optiland system as a ZMX file. The glasses found by name alone are given the
    catalogue Optiland found them in (``_name_glass_catalogues``), which changes nothing else.

    Raises
    ------
    ZmxImportError
        If the system holds something a ZMX file would not carry.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for number, surface in enumerate(optic.surfaces.surfaces):
            _refuse_what_would_be_lost(number, surface)
        _name_glass_catalogues(optic)
        try:
            save_zemax_file(optic, zmx_path)
        except Exception as error:
            raise ZmxImportError(f"The system cannot be written as a ZMX file: {error}") from error


def import_optic(optic: Optic, catalog: LensCatalog) -> ZmxImport:
    """An Optiland system as a bench, by way of a temporary ZMX file (``zmx_import.load_zmx``).

    Raises
    ------
    ZmxImportError
        If the system cannot be written as a ZMX file, or the file cannot be imported.
    """
    handle, zmx_path = tempfile.mkstemp(suffix=".zmx")
    os.close(handle)
    try:
        write_zmx_from_optic(optic, zmx_path)
        return load_zmx(zmx_path, catalog)
    finally:
        os.unlink(zmx_path)


def ray_semi_apertures_mm(optic: Optic) -> list[tuple[float, float]]:
    """How far from the axis the light reaches on each surface, as Zemax sizes a surface whose
    semi-diameter is automatic: the rays round the rim of the pupil, of every field at every
    wavelength (none of them blocked by an aperture of its own).

    Returns
    -------
    list of (float, float)
        For each surface after the object, its vertex z (mm, from the first surface's) and the
        largest height of a ray on it (mm).
    """
    surfaces = optic.surfaces
    heights_mm = np.zeros(surfaces.num_surfaces)
    largest_field = optic.fields.max_field or 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for light_field in optic.fields.fields:
            for wavelength_um in optic.wavelengths.get_wavelengths():
                optic.trace(
                    light_field.x / largest_field,
                    light_field.y / largest_field,
                    wavelength_um,
                    EDGE_RAYS,
                    "ring",
                )
                radii_mm = np.hypot(np.asarray(surfaces.x), np.asarray(surfaces.y))
                heights_mm = np.fmax(heights_mm, np.nanmax(radii_mm, axis=1))
    vertex_z_mm = np.ravel(np.asarray(surfaces.positions))
    return [
        (float(vertex_z_mm[number] - vertex_z_mm[1]), float(heights_mm[number]))
        for number in range(1, surfaces.num_surfaces)
    ]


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


def _name_glass_catalogues(optic: Optic) -> None:
    """Give each glass found by its name alone the catalogue Optiland found it in.

    Optiland workaround (Optiland 0.6.3; evaluation#18, see optiland_fix.md, "Zemax writer:
    semi-diameters, glass catalogues, ideal-lens OPD mode"): the Zemax writer lists in ``GCAT``
    only the catalogues of glasses made with an explicit reference, such as ("SF15",
    "hikari"). A glass made as "N-SK10" then has no catalogue in the file, and the import finds
    none. Optiland's data file for a glass lies in a folder named after its catalogue. The
    reference only names the catalogue: the glass's data are already read.
    """
    for surface in optic.surfaces.surfaces:
        material = surface.material_post
        if isinstance(material, Material) and not material.reference and material.filename:
            material.reference = Path(material.filename).parent.name
