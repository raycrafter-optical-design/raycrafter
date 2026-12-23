"""Cylindrical and rectangular lenses in ZMX files (#365, #403), and rectangular windows and
apertures (#23): what is written, what is refused, and how a cylinder is read.

**Export.** Every lens is turned by 0 or 90 degrees (``cylinders``). A cylinder turned by 0
degrees (power in y) is Zemax's ``TOROIDAL`` with its curve in y and a flat x-z section (radius
of rotation 0, Zemax's flat). One turned by 90 degrees (power in x) is a ``TOROIDAL`` with a
flat y-z curve and the cylinder's radius as its radius of rotation. That holds a circle only:
``TOROIDAL`` has no conic or polynomial terms for its x-z section, so an acylinder (a conic or
aspheric terms) turned by 90 degrees is refused (``check_writable``, ``ValueError`` before
anything is written). Writing it would need coordinate breaks about the lens, which the file's
surface numbers would then not match. The lines are written by ``zmx_toroid.write_lens_toroids``
(``zmx_toroid`` says why). The surfaces
are written unturned (``take_out_turns``), so that Optiland writes no coordinate breaks of its
own. A rectangular lens is clipped by Zemax's rectangular aperture, ``SQAP`` (half its width in
x and its height in y, swapped when turned by 90); so are a rectangular window and a rectangular
aperture (#23), which are never turned.

**Import.** A ``TOROIDAL`` lens surface flat in one section is read as a cylinder
(``zmx_toroid.take_out_lens_toroids``), and its lens is turned by 90 degrees if its power is in
x (``cylinder_turn_deg``). A lens with a rectangular aperture (``SQAP``) is read as a rectangular
lens, its rectangle in the lens's own axes, so turned with it (``zmx_import_lenses.file_rectangle``,
#416), or a window if it is a plate of a window's glass (``zmx_media.window_from_plate``); one in
air, or where a medium starts, as a rectangular aperture (``zmx_import_apertures``).

It has no Qt code.
"""

from __future__ import annotations

import math

from optiland.geometries import ToroidalGeometry
from optiland.optic import Optic

from raycrafter.core.cylinders import QUARTER_TURN_DEG, is_quarter_turned, is_shaped
from raycrafter.core.state import OpticalState
from raycrafter.core.zmx_toroid import LensToroid


def check_writable(state: OpticalState) -> None:
    """ValueError, naming the lens, for what a file cannot hold (module docstring): a
    cylindrical or rectangular lens turned other than by 0 or 90 degrees, and an acylinder
    turned by 90."""
    for lens in state.lenses:
        if is_shaped(lens) and lens.rotation_deg not in (0.0, QUARTER_TURN_DEG):
            raise ValueError(
                f"{lens.name} is turned by {lens.rotation_deg:g}°: a file holds a cylindrical "
                "or rectangular lens turned by 0° or 90° only"
            )
        if not (lens.is_cylindrical and is_quarter_turned(lens)):
            continue
        if any(
            surface.is_cylinder and (surface.conic != 0.0 or surface.aspheric_coefficients)
            for surface in lens.surfaces
        ):
            raise ValueError(
                f"{lens.name} is an acylinder turned by 90°: Zemax's toroid holds only a "
                "circle across its x-z section"
            )


def cylinder_turn_deg(surface_numbers: list[int], toroids: dict[int, LensToroid]) -> float:
    """The turn of a lens read from a file whose surfaces are these (by surface number):
    90 degrees if its cylinders have their power in x, else 0.

    Raises
    ------
    ValueError
        If it has cylinders with their power in y and in x, which one turn cannot hold.
    """
    along_x = {toroids[number].power_along_x for number in surface_numbers if number in toroids}
    if len(along_x) > 1:
        raise ValueError(
            f"Surfaces {surface_numbers[0]} to {surface_numbers[-1]} make a lens with cylinders "
            "that have their power in y and in x; RayCrafter turns a whole lens"
        )
    return QUARTER_TURN_DEG if along_x == {True} else 0.0


def take_out_turns(optic: Optic) -> tuple[dict[int, LensToroid], dict[int, tuple[float, float]]]:
    """Unturn every turned surface of the system to write, so that Optiland writes no coordinate
    breaks; the cylinders to write as toroids and the half sizes (x, y) of the rectangles, by
    surface number. The image surface (a toroid of its own, ``zmx_toroid``) is left out."""
    toroids: dict[int, LensToroid] = {}
    rectangles: dict[int, tuple[float, float]] = {}
    surfaces = optic.surfaces.surfaces
    for number, surface in enumerate(surfaces[:-1]):
        geometry, aperture = surface.geometry, surface.aperture
        if float(geometry.cs.rx) != 0.0 or float(geometry.cs.ry) != 0.0:
            continue  # a mirror, tilted: not a lens face turned about the axis
        # Turned by 0 or 90 degrees (``cylinders``); rz is in radians. Every face of a turned
        # lens is unturned, its flat or spherical ones too (#403).
        turned = abs(math.degrees(float(geometry.cs.rz)) - QUARTER_TURN_DEG) < 1e-9
        geometry.cs.rz = 0.0
        is_rectangle = aperture is not None and hasattr(aperture, "x_max")
        if isinstance(geometry, ToroidalGeometry):
            toroids[number] = LensToroid(
                radius_mm=float(geometry.R_yz),
                conic=float(geometry.k_yz),
                coefficients=tuple(float(value) for value in geometry.coeffs_poly_y),
                power_along_x=turned,
            )
        if is_rectangle:
            half_x, half_y = float(aperture.x_max), float(aperture.y_max)
            rectangles[number] = (half_y, half_x) if turned else (half_x, half_y)
    return toroids, rectangles


def write_rectangles(lines: list[str], rectangles: dict[int, tuple[float, float]]) -> list[str]:
    """The file's lines with each of these surfaces clipped by a rectangle (``SQAP``, half
    sizes in x and y) in place of the round aperture Optiland writes for it, and a fixed
    semi-diameter to the rectangle's corner."""
    starts = [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    corrected = lines[: starts[0]] if starts else list(lines)
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        block = lines[start:end]
        half_sizes = rectangles.get(int(block[0].split()[1]))
        if half_sizes is not None:
            corner_mm = math.hypot(*half_sizes)
            block = [
                line for line in block if line.split()[:1] not in (["CLAP"], ["DIAM"], ["MEMA"])
            ]
            block += [
                f"  SQAP {half_sizes[0]!r} {half_sizes[1]!r} 0",
                f'  DIAM {corner_mm!r} 1 0 0 1 ""',
                f'  MEMA {corner_mm!r} 0 0 0 1 ""',
            ]
        corrected += block
    return corrected
