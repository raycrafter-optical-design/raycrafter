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
import tempfile
import warnings
from pathlib import Path

import numpy as np
from optiland.fileio import load_zemax_file

from raycrafter.core.glass_path import refractive_index
from raycrafter.core.prescription import (
    SAG_SAMPLE_COUNT,
    LensSurface,
    glass_elements,
    model_glass_name,
    prescription_from_zmx_text,
    surface_sag,
    unsupported_asphere_reason,
)

# How far the focal length RayCrafter computes may be from the vendor's, as a share of it.
FOCAL_LENGTH_TOLERANCE = 0.005
SUPPORTED_SURFACE_TYPES = ("STANDARD", "EVENASPH")
# A clear aperture this much wider than a surface's sphere (or conic) is taken to be
# rounding (a ball lens).
SPHERE_MARGIN = 0.001
D_LINE_NM = 587.6  # used if a lens file names no wavelength
# How far (mm) a design's surfaces may pass through each other and still be taken to touch.
# For the two faces of a piece of glass it is only rounding: no solid can be made of faces
# that cross (STEP export). Two surfaces facing each other across air are allowed more.
GLASS_CROSSING_MM = 1e-6
AIR_CROSSING_MM = 0.01
VISIBLE_LINES_NM = (486.1, 587.6, 656.3)  # where two glasses of one name are compared
# Glasses whose indices differ by more than this are not the same glass.
INDEX_TOLERANCE = 0.0002


def unsupported_feature(zmx_text: str) -> str | None:
    """What the lens file holds that a ``LensSurface`` cannot, or None. Quick: text only.

    A model glass on the object surface (``SURF 0``) is allowed: it is the medium the object is
    in (the water of a water-immersion objective), not part of the lens. The bench drops the
    object surface, as it does for a user part, and the user sets the source medium.

    Example
    -------
    >>> unsupported_feature("SURF 1\\n  TYPE TOROIDAL\\n")
    'TOROIDAL surface'
    """
    surface_type = "STANDARD"
    surface_number = None
    for line in zmx_text.splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "SURF":
            surface_type = "STANDARD"
            surface_number = int(words[1])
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
        elif words[0] == "GLAS" and words[1] == "___BLANK" and surface_number != 0:
            # e.g. the moulded layer of a hybrid lens. A LensSurface names its glass.
            return "model glass (an index with no glass name)"
    return None


def mechanical_diameter_mm(zmx_text: str) -> float | None:
    """The outside diameter of a lens in mm, from its file; None if the file does not say.

    It is twice the largest mechanical semi-diameter (``MEMA``) of the surfaces that bound
    glass. Others (the object and image, dummy surfaces, a stop in air) may be drawn far
    wider than the lens.
    """
    surface_blocks = re.split(r"^SURF\s+\d+\s*$", zmx_text, flags=re.MULTILINE)[1:]
    has_glass = [bool(re.search(r"^\s*GLAS\s", block, re.MULTILINE)) for block in surface_blocks]
    semi_diameters = [
        float(value)
        for number, block in enumerate(surface_blocks)
        if has_glass[number] or (number > 0 and has_glass[number - 1])
        for value in re.findall(r"^\s*MEMA\s+(\S+)", block, re.MULTILINE)
    ]
    largest = max(semi_diameters, default=0.0)
    return round(2.0 * largest, 3) if largest > 0.0 else None


def unsupported_reason(
    zmx_text: str,
    focal_length_mm: float,
    clear_semi_diameter_mm: float,
    surface_apertures: bool = False,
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
    surface_apertures : bool
        True for a complete design, each of whose surfaces has the semi-diameter the file
        gives it; they must then also stay clear of one another within those, and the file's
        stop must be one that can be kept.
    """
    feature = unsupported_feature(zmx_text)
    if feature is not None:
        return feature

    surfaces = prescription_from_zmx_text(zmx_text, surface_apertures)
    if len(surfaces) < 2:
        return "fewer than two surfaces"
    if surfaces[-1].material_after != "air":
        return "does not end in air"
    if any(surface.thickness_after < 0 for surface in surfaces[:-1]):
        return "negative thickness"
    semi_apertures_mm = [
        clear_semi_diameter_mm if surface.semi_aperture_mm is None else surface.semi_aperture_mm
        for surface in surfaces
    ]
    if min(semi_apertures_mm) <= 0.0:
        return "a surface with no clear aperture"
    if any(
        surface.reach_mm < semi_aperture_mm * (1.0 - SPHERE_MARGIN)
        for surface, semi_aperture_mm in zip(surfaces, semi_apertures_mm)
    ):
        return "clear aperture wider than a surface's sphere"
    if surface_apertures and _surfaces_cross(surfaces, semi_apertures_mm):
        return "surfaces cross within their clear apertures"

    if _glass_looked_up_differently(zmx_text):
        return "a glass name means another glass to RayCrafter"

    if surface_apertures and not any(surface.is_own_stop for surface in surfaces):
        return "no stop that is a part of the lens"

    wavelength_nm = _primary_wavelength_nm(zmx_text)
    computed_mm = _paraxial_focal_length(
        surfaces, wavelength_nm, _object_medium_index(zmx_text, wavelength_nm)
    )
    error = abs(computed_mm - focal_length_mm) / abs(focal_length_mm)
    if not error <= FOCAL_LENGTH_TOLERANCE:  # "not <=" also rejects NaN
        return "focal length disagrees with the vendor's"
    return None


def _surfaces_cross(surfaces: list[LensSurface], semi_apertures_mm: list[float]) -> bool:
    """True if the two faces of a glass element cross within the element, or two surfaces
    facing each other across air do within the narrower one.

    The faces are compared at many heights: the distance between two spheres changes one way
    only, but not that between aspheres.
    """
    for element in glass_elements(surfaces, max(semi_apertures_mm)):
        if element.thinnest_mm() < -GLASS_CROSSING_MM:
            return True

    for number, (front, back) in enumerate(zip(surfaces[:-1], surfaces[1:])):
        if front.material_after != "air":
            continue
        narrower_mm = min(semi_apertures_mm[number : number + 2])
        heights = np.linspace(0.0, narrower_mm, SAG_SAMPLE_COUNT)
        gaps = front.thickness_after + surface_sag(back, heights) - surface_sag(front, heights)
        if gaps.min() < -AIR_CROSSING_MM:
            return True
    return False


def _glass_looked_up_differently(zmx_text: str) -> bool:
    """True if looking a glass up by name alone gives another glass than the lens file means,
    or none (``glass_catalogues``).

    Several makers use some names (``F2``). Optiland's ZMX reader chooses by the file's list
    of glass catalogues, but the bench keeps only the name.
    """
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "lens.zmx"
        temp_path.write_text(zmx_text, encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # as in prescription_from_zmx_text
            surfaces = load_zemax_file(str(temp_path)).surfaces.surfaces[1:-1]

    for surface in surfaces:
        name = getattr(surface.material_post, "name", None)
        if not isinstance(name, str) or name.lower() == "air":
            continue
        for wavelength_nm in VISIBLE_LINES_NM:
            meant = np.ravel(surface.material_post.n(wavelength_nm * 1e-3))[0]
            try:
                found = refractive_index(name, wavelength_nm)[0]
            except ValueError:  # RayCrafter has no glass of this name
                return True
            if abs(float(meant) - float(found)) > INDEX_TOLERANCE:
                return True
    return False


def _paraxial_focal_length(
    surfaces: list[LensSurface], wavelength_nm: float, object_index: float = 1.0
) -> float:
    """Effective focal length (mm) in air, from a paraxial ray entering parallel to the axis.

    The ray starts in the object's medium, of index ``object_index``: for an immersion
    objective whose first surface is curved, that surface's power depends on it.
    """
    height, angle, index = 1.0, 0.0, object_index
    for number, surface in enumerate(surfaces):
        index_after = float(refractive_index(surface.material_after, wavelength_nm)[0])
        power = (index_after - index) / surface.radius  # 0 for a flat surface
        angle = (index * angle - height * power) / index_after
        index = index_after
        if number < len(surfaces) - 1:
            height += angle * surface.thickness_after
    return -1.0 / angle if angle != 0.0 else np.inf


def _object_medium_index(zmx_text: str, wavelength_nm: float) -> float:
    """The index of the medium the object is in (the glass of ``SURF 0``) at this wavelength;
    1 for air.

    A model glass (``GLAS ___BLANK 1 0 nd Vd dPgF``) is given the index the bench gives a source
    medium of those numbers (``model_glass_name``).
    """
    # The object surface's lines: from "SURF 0" to the next surface.
    object_surface = re.search(r"^SURF 0\s*$(.*?)(?=^SURF )", zmx_text, re.MULTILINE | re.DOTALL)
    glass_line = None
    if object_surface is not None:
        glass_line = re.search(r"^\s*GLAS\s+(.*)$", object_surface.group(1), re.MULTILINE)
    if glass_line is None:
        return 1.0
    words = glass_line.group(1).split()
    if words[0] == "___BLANK":
        index_d, abbe_d, partial_offset = (float(word) for word in words[3:6])
        material = model_glass_name(index_d, abbe_d, partial_offset=partial_offset)
    else:
        material = words[0]
    return float(refractive_index(material, wavelength_nm)[0])


def _primary_wavelength_nm(zmx_text: str) -> float:
    """The lens file's primary wavelength (its WAVM line named by PWAV), in nm."""
    wavelengths_um = dict(re.findall(r"^\s*WAVM\s+(\d+)\s+(\S+)", zmx_text, re.MULTILINE))
    primary = re.search(r"^\s*PWAV\s+(\d+)", zmx_text, re.MULTILINE)
    number = primary.group(1) if primary else "1"
    return float(wavelengths_um[number]) * 1000.0 if number in wavelengths_um else D_LINE_NM
