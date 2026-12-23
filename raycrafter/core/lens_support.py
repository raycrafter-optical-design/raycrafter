"""Whether RayCrafter can model a catalogue lens faithfully.

A ``LensSurface`` holds spheres, conics and even aspheres of revolution, and cylinders with
their power in y (Zemax's ``TOROIDAL`` flat in its x-z section, #365). Anything else in a lens
file (a toroid curved in both sections, a mirror, ...) would be dropped silently and the lens
traced with the wrong shape, so ``scripts/make_catalogs.py`` leaves out every lens that
``unsupported_reason`` rejects. A cylinder's focal length is that of its power section. See
https://github.com/raycrafter-optical-design/raycrafter/issues/144 for what is missing as a
result.

It has no Qt code.
"""

from __future__ import annotations

import re
import warnings

import numpy as np

from raycrafter.core.glass_catalogues import file_catalogues, find_glass, index_difference
from raycrafter.core.glass_path import refractive_index
from raycrafter.core.immersion import object_medium
from raycrafter.core.media import medium_index
from raycrafter.core.prescription import (
    SAG_SAMPLE_COUNT,
    LensSurface,
    glass_elements,
    model_glass_of_line,
    prescription_from_zmx_text,
    surface_sag,
    surface_sag_xy,
    unsupported_asphere_reason,
)
from raycrafter.core.zmx_toroid import take_out_lens_toroids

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
# Glasses whose indices differ by more than this at the F, d and C lines are not the same glass.
INDEX_TOLERANCE = 0.0002


def unsupported_feature(zmx_text: str) -> str | None:
    """What the lens file holds that a ``LensSurface`` cannot, or None. Quick: text only.

    A model glass (``GLAS ___BLANK``: an index, Abbe number and dPgF, no glass name) is held by
    those numbers and traced with Zemax's model glass formula (``model_glass``, #144). On the
    object surface (``SURF 0``) it is the medium the object is in (the water of a
    water-immersion objective), not part of the lens: the bench drops the object surface and
    puts the medium in the gap on the design's object side (``immersion``).

    A ``TOROIDAL`` lens surface flat in its x-z section is a cylinder with its power in y,
    which the bench holds (``prescription.prescription_from_zmx_text``); it is read here as
    the surface of revolution of its curve, as Optiland is given it.

    Example
    -------
    >>> unsupported_feature("SURF 1\\n  TYPE TOROIDAL\\n  CURV 0.1\\n  PARM 1 20\\n")
    'a toroid curved in both sections'
    """
    try:
        zmx_text, toroids = take_out_lens_toroids(zmx_text)
    except ValueError:
        return "a toroid curved in both sections"
    if any(toroid.power_along_x for toroid in toroids.values()):
        return "a cylinder with its power in x"

    reason = _r_squared_term_reason(zmx_text)
    if reason is not None:
        return reason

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
        elif words[0] == "GLAS" and words[1] == "MIRROR":
            return "mirror"
        elif words[0] == "GLAS" and surface_number != 0:
            # A model glass (the moulded layer of a hybrid lens, say) is held by its numbers
            # (``prescription.model_glass_of_line``), if they describe a glass.
            try:
                model_glass_of_line(line)
            except ValueError as problem:
                return f"model glass: {problem}"
    return None


def _r_squared_term_reason(zmx_text: str) -> str | None:
    """Why an even asphere's r^2 term in the file cannot be modelled, or None.

    ``PARM 1`` of an ``EVENASPH`` surface is its r^2 coefficient. On a flat base it is
    rewritten exactly (``prescription.flat_base_as_parabola``); on a curved one it is refused
    (``prescription.unsupported_asphere_reason``).
    """
    for block in re.split(r"(?m)^SURF\s+\d+\s*$", zmx_text)[1:]:
        if not re.search(r"(?m)^\s*TYPE\s+EVENASPH\b", block):
            continue
        r_squared = re.search(r"(?m)^\s*PARM\s+1\s+(\S+)", block)
        curvature = re.search(r"(?m)^\s*CURV\s+(\S+)", block)
        if r_squared is None or float(r_squared.group(1)) == 0.0:
            continue
        if curvature is None or float(curvature.group(1)) == 0.0:
            continue  # a flat base: the same surface as a parabola
        return unsupported_asphere_reason((float(r_squared.group(1)),))
    return None


def file_rectangle_mm(zmx_text: str) -> tuple[float, float] | None:
    """The width and height (mm, along the lens's own x and y) of the rectangle a lens file
    clips its faces to (``SQAP``), or None for a round lens.

    Where faces have different rectangles it is the one inside them all, as the ZMX import
    takes it (``zmx_import_lenses.file_rectangle``). ``SQAP`` gives the half-widths in x and y.
    """
    half_sizes = [
        (float(x_half), float(y_half))
        for x_half, y_half in re.findall(r"(?m)^\s*SQAP\s+(\S+)\s+(\S+)", zmx_text)
    ]
    if not half_sizes:
        return None
    return (
        2.0 * min(x_half for x_half, _y_half in half_sizes),
        2.0 * min(y_half for _x_half, y_half in half_sizes),
    )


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
    needs_own_stop: bool = True,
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
    needs_own_stop : bool
        False for a design that works behind another part's stop and has none of its own (a
        coma corrector, whose stop is its telescope's mirror, #397).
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
    if _shaped_glass_crosses(surfaces, clear_semi_diameter_mm, file_rectangle_mm(zmx_text)):
        return "a cylindrical or rectangular lens's faces cross within its outline"

    if _glass_looked_up_differently(zmx_text, surfaces):
        return "a glass name means another glass to RayCrafter"

    has_stop = any(surface.is_own_stop for surface in surfaces)
    if surface_apertures and needs_own_stop and not has_stop:
        return "no stop that is a part of the lens"

    try:
        medium = object_medium(zmx_text)
    except ValueError as problem:
        return f"object medium: {problem}"
    wavelength_nm = _primary_wavelength_nm(zmx_text)
    computed_mm = _paraxial_focal_length(
        surfaces, wavelength_nm, medium_index(medium, wavelength_nm)
    )
    error = abs(computed_mm - focal_length_mm) / abs(focal_length_mm)
    if not error <= FOCAL_LENGTH_TOLERANCE:  # "not <=" also rejects NaN
        return "focal length disagrees with the vendor's"
    return None


def paraxial_focal_length_mm(zmx_text: str) -> float:
    """A lens file's paraxial effective focal length (mm) in air, at its primary wavelength, as
    ``unsupported_reason`` works it out."""
    medium = object_medium(zmx_text)
    wavelength_nm = _primary_wavelength_nm(zmx_text)
    return _paraxial_focal_length(
        prescription_from_zmx_text(zmx_text), wavelength_nm, medium_index(medium, wavelength_nm)
    )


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


def _shaped_glass_crosses(
    surfaces: list[LensSurface],
    clear_semi_diameter_mm: float,
    rectangle_mm: tuple[float, float] | None,
) -> bool:
    """True if a cylindrical or rectangular lens has glass thinner than nothing somewhere
    within its outline (its rectangle, or its circle): no such glass can be made, and the
    trace through it is wrong. Five of Edmund's cylinders are so (34621: -3.9 mm at the rim;
    #475 review). Each face is taken as it is over the whole outline, as the 3D view and the
    STEP file draw it (``prescription.surface_sag_xy``). A round lens of revolution is not
    checked here (``_surfaces_cross`` checks a complete design's)."""
    if rectangle_mm is None and not any(surface.is_cylinder for surface in surfaces):
        return False
    if rectangle_mm is not None:
        half_width, half_height = (0.5 * size for size in rectangle_mm)
    else:
        half_width = half_height = clear_semi_diameter_mm
    x, y = np.meshgrid(
        np.linspace(-half_width, half_width, SAG_SAMPLE_COUNT),
        np.linspace(-half_height, half_height, SAG_SAMPLE_COUNT),
    )
    if rectangle_mm is None:
        inside = np.hypot(x, y) <= half_height
        x, y = x[inside], y[inside]
    for element in glass_elements(surfaces, clear_semi_diameter_mm):
        thickness = (
            element.back_z
            + surface_sag_xy(element.back, x, y)
            - element.front_z
            - surface_sag_xy(element.front, x, y)
        )
        if thickness.min() < -GLASS_CROSSING_MM:
            return True
    return False


def _glass_looked_up_differently(zmx_text: str, surfaces: list[LensSurface]) -> bool:
    """True if RayCrafter has no data for a glass of the lens, or its bench would trace one as
    another glass than the lens file means (``glass_catalogues``).

    The file means the glass of that name in its own catalogues (its ``GCAT`` line), searched in
    order, as Zemax does; the bench keeps only the name and searches ``DEFAULT_CATALOGUES``.
    Several makers use some names (``F2``; ``BAF2`` is a crystal in INFRARED and a flint in
    HOYA). A name the file's catalogues lack is the bench's glass: vendors' lists are often
    incomplete, and lens-vault renames some glasses (``F_SILICA`` to ``SILICA``). Optiland's
    own reading of the file is not compared: it guesses glasses it lacks from the index on the
    GLAS line, and its data for some infrared crystals do not reach their wavelengths.
    """
    catalogues = file_catalogues(zmx_text)
    for name in {surface.material_after for surface in surfaces} - {"air"}:
        try:
            refractive_index(name, D_LINE_NM)
        except ValueError:  # RayCrafter has no glass of this name
            return True
        on_bench = find_glass(name)
        meant = find_glass(name, catalogues) if catalogues else None
        if on_bench is None or meant is None:  # a medium RayCrafter names, or the bench's glass
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            difference = index_difference(meant, on_bench)
        if not difference <= INDEX_TOLERANCE:  # "not <=" also catches NaN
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


def _primary_wavelength_nm(zmx_text: str) -> float:
    """The lens file's primary wavelength (its WAVM line named by PWAV), in nm."""
    wavelengths_um = dict(re.findall(r"^\s*WAVM\s+(\d+)\s+(\S+)", zmx_text, re.MULTILINE))
    primary = re.search(r"^\s*PWAV\s+(\d+)", zmx_text, re.MULTILINE)
    number = primary.group(1) if primary else "1"
    return float(wavelengths_um[number]) * 1000.0 if number in wavelengths_um else D_LINE_NM
