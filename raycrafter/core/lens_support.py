"""Whether RayCrafter can model a catalogue lens faithfully.

A ``LensSurface`` holds spheres, conics and even aspheres of revolution. Anything else in a
lens file (a toroid, a mirror, ...) would be dropped silently and the lens traced with the
wrong shape, so ``scripts/make_catalogs.py`` leaves out every lens that
``unsupported_reason`` rejects. See https://github.com/raycrafter-optical-design/raycrafter/issues/144
for what is missing as a result.

It has no Qt code.
"""

from __future__ import annotations

import re

import numpy as np

from raycrafter.core.glass_path import refractive_index
from raycrafter.core.prescription import (
    LensSurface,
    prescription_from_zmx_text,
    unsupported_asphere_reason,
)

# How far the focal length RayCrafter computes may be from the vendor's, as a share of it.
FOCAL_LENGTH_TOLERANCE = 0.005
SUPPORTED_SURFACE_TYPES = ("STANDARD", "EVENASPH")
# A clear aperture this much wider than a surface's sphere (or conic) is taken to be
# rounding (a ball lens).
SPHERE_MARGIN = 0.001
D_LINE_NM = 587.6  # used if a lens file names no wavelength


def unsupported_feature(zmx_text: str) -> str | None:
    """What the lens file holds that a ``LensSurface`` cannot, or None. Quick: text only.

    Example
    -------
    >>> unsupported_feature("SURF 1\\n  TYPE TOROIDAL\\n")
    'TOROIDAL surface'
    """
    surface_type = "STANDARD"
    for line in zmx_text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF":
            surface_type = "STANDARD"
        elif words[0] == "TYPE":
            surface_type = words[1]
            if surface_type not in SUPPORTED_SURFACE_TYPES:
                return f"{surface_type} surface"
        # PARM 1 of an even asphere is its r^2 coefficient; TYPE comes before it.
        elif words[:2] == ["PARM", "1"] and surface_type == "EVENASPH":
            reason = unsupported_asphere_reason((float(words[2]),))
            if reason is not None:
                return reason
        elif words[0] == "GLAS" and words[1] == "MIRROR":
            return "mirror"
        elif words[0] == "GLAS" and words[1] == "___BLANK":
            # e.g. the moulded layer of a hybrid lens. A LensSurface names its glass.
            return "model glass (an index with no glass name)"
    return None


def mechanical_diameter_mm(zmx_text: str) -> float | None:
    """The outside diameter of a lens in mm, from its file; None if the file does not say.

    It is twice the largest mechanical semi-diameter (``MEMA``) of the lens's surfaces. The
    first and last surfaces of the file, the object and the image, are not part of the lens.
    """
    surface_blocks = re.split(r"^SURF\s+\d+\s*$", zmx_text, flags=re.MULTILINE)[1:]
    semi_diameters = [
        float(value)
        for block in surface_blocks[1:-1]
        for value in re.findall(r"^\s*MEMA\s+(\S+)", block, re.MULTILINE)
    ]
    largest = max(semi_diameters, default=0.0)
    return round(2.0 * largest, 3) if largest > 0.0 else None


def unsupported_reason(
    zmx_text: str, focal_length_mm: float, clear_semi_diameter_mm: float
) -> str | None:
    """Why RayCrafter cannot model this lens, or None if it can.

    The lens is read as the bench reads it, and its paraxial focal length at the file's own
    wavelength is compared with the vendor's.

    Parameters
    ----------
    zmx_text : str
        The lens as the text of a Zemax .zmx file.
    focal_length_mm : float
        The vendor's effective focal length.
    clear_semi_diameter_mm : float
        Half the clear diameter.
    """
    feature = unsupported_feature(zmx_text)
    if feature is not None:
        return feature

    surfaces = prescription_from_zmx_text(zmx_text)
    if len(surfaces) < 2:
        return "fewer than two surfaces"
    if surfaces[-1].material_after != "air":
        return "does not end in air"
    if any(surface.thickness_after < 0 for surface in surfaces[:-1]):
        return "negative thickness"
    narrowest_mm = clear_semi_diameter_mm * (1.0 - SPHERE_MARGIN)
    if any(surface.reach_mm < narrowest_mm for surface in surfaces):
        return "clear aperture wider than a surface's sphere"

    computed_mm = _paraxial_focal_length(surfaces, _primary_wavelength_nm(zmx_text))
    error = abs(computed_mm - focal_length_mm) / abs(focal_length_mm)
    if not error <= FOCAL_LENGTH_TOLERANCE:  # "not <=" also rejects NaN
        return "focal length disagrees with the vendor's"
    return None


def _paraxial_focal_length(surfaces: list[LensSurface], wavelength_nm: float) -> float:
    """Effective focal length (mm) in air, from a paraxial ray entering parallel to the axis."""
    height, angle, index = 1.0, 0.0, 1.0
    for number, surface in enumerate(surfaces):
        index_after = float(refractive_index(surface.material_after, wavelength_nm)[0])
        power = (index_after - index) / surface.radius  # 0 for a flat surface
        angle = (index * angle - height * power) / index_after
        index = index_after
        if number < len(surfaces) - 1:
            height += angle * surface.thickness_after
    return -1.0 / angle if angle != 0.0 else np.inf


def _primary_wavelength_nm(zmx_text: str) -> float:
    """The lens file's primary wavelength (its WAVM line named by PWAV), in nm."""
    wavelengths_um = dict(re.findall(r"^\s*WAVM\s+(\d+)\s+(\S+)", zmx_text, re.MULTILINE))
    primary = re.search(r"^\s*PWAV\s+(\d+)", zmx_text, re.MULTILINE)
    number = primary.group(1) if primary else "1"
    return float(wavelengths_um[number]) * 1000.0 if number in wavelengths_um else D_LINE_NM
