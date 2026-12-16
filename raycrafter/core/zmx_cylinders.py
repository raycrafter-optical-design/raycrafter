"""Cylindrical and rectangular lenses in ZMX files (#365): what is written, and what is refused.

A cylinder turned by 0 degrees (power in y) is Zemax's ``TOROIDAL`` with its curve in y and a
flat x-z section (radius of rotation 0, Zemax's flat). One turned by 90 degrees (power in x) is
a ``TOROIDAL`` with a flat y-z curve and the cylinder's radius as its radius of rotation, which
holds a circle only: an acylinder (a conic or aspheric terms) turned so is refused. The lines
are written by ``zmx_toroid.write_lens_toroids``, as Optiland 0.6.3 writes a toroid's radius of
rotation wrongly (``zmx_toroid``). A rectangular lens is clipped by Zemax's rectangular
aperture, ``SQAP`` (half its width in x and its height in y, swapped when turned by 90).

Any other turn would need coordinate breaks about each surface, which the file's surface
numbers would then not match: it is refused with ``ValueError`` before anything is written.
The surfaces are written unturned (``take_out_turns``), so that Optiland writes no coordinate
breaks of its own.

Reading a cylindrical lens back from a file is not supported yet (#365, stage 2).

It has no Qt code.
"""

from __future__ import annotations

import math

from optiland.geometries import ToroidalGeometry
from optiland.optic import Optic

from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.core.zmx_toroid import LensToroid

# The turns a file can hold without coordinate breaks.
WRITABLE_TURNS_DEG = (0.0, 90.0)


def is_shaped(lens: PlacedLens) -> bool:
    """True for a lens that is cylindrical or rectangular, whose turn matters."""
    return lens.is_cylindrical or lens.rectangle_mm is not None


def check_writable(state: OpticalState) -> None:
    """ValueError, naming the lens, for a cylindrical or rectangular lens a file cannot hold
    (module docstring)."""
    for lens in state.lenses:
        if not is_shaped(lens):
            continue
        turn_deg = lens.rotation_deg % 180.0
        if turn_deg not in WRITABLE_TURNS_DEG:
            raise ValueError(
                f"{lens.name} is turned by {turn_deg:g}° about the axis: a ZMX file can "
                "hold a cylindrical or rectangular lens turned by 0° or 90° only"
            )
        acylinder = any(
            surface.is_cylinder and (surface.conic != 0.0 or surface.aspheric_coefficients)
            for surface in lens.surfaces
        )
        if turn_deg == 90.0 and acylinder:
            raise ValueError(
                f"{lens.name} is an acylinder turned by 90°: Zemax's toroid holds only a "
                "circle across its x-z section"
            )


def take_out_turns(optic: Optic) -> tuple[dict[int, LensToroid], dict[int, tuple[float, float]]]:
    """Unturn every turned surface of the system to write, so that Optiland writes no coordinate
    breaks; the cylinders to write as toroids and the half sizes (x, y) of the rectangles, by
    surface number. The image surface (a toroid of its own, ``zmx_toroid``) is left out."""
    toroids: dict[int, LensToroid] = {}
    rectangles: dict[int, tuple[float, float]] = {}
    surfaces = optic.surfaces.surfaces
    for number, surface in enumerate(surfaces[:-1]):
        geometry, aperture = surface.geometry, surface.aperture
        is_rectangle = aperture is not None and hasattr(aperture, "x_max")
        if not (is_rectangle or isinstance(geometry, ToroidalGeometry)):
            continue
        turned = abs(math.degrees(float(geometry.cs.rz)) % 180.0 - 90.0) < 1e-9
        geometry.cs.rz = 0.0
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
