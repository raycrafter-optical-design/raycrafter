"""Toroidal surfaces in ZMX files: the image (#191) and cylindrical lenses (#365), an Optiland
workaround.

Zemax's ``TOROIDAL`` surface has the radius of its y-z curve as ``CURV`` (a curvature), its
radius of rotation (the x-z radius, a radius and not a curvature; 0 is flat) as ``PARM 1``, and
polynomial terms of the y-z curve from ``PARM 2``.

Optiland 0.6.3 writes 1 / radius as ``PARM 1``, and on reading takes the radius of rotation
from the wrong parameter. Fixed upstream by https://github.com/optiland/optiland/pull/1181,
not yet released: delete this workaround then (``optiland_fix.md``). So RayCrafter writes the
lines of a toroidal image and of each cylindrical lens surface itself (``write_image_toroid``,
``write_lens_toroids``), and takes a toroidal image out of a file before Optiland reads it.
A cylindrical lens surface in a file is not read yet (#365, stage 2).

This module has no Qt code and does not use Optiland.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from raycrafter.core.image_surface import ImageShape

POLYNOMIAL_PARAMETERS = range(2, 10)  # PARM numbers of the y-z curve's polynomial terms


@dataclass(frozen=True)
class ImageToroid:
    """What ``take_out_image_toroid`` took out of a file.

    Attributes
    ----------
    sagittal_radius_mm : float
        The radius of rotation, ``PARM 1``; 0 for flat.
    has_other_terms : bool
        True if the y-z curve has polynomial terms, which RayCrafter cannot keep.
    """

    sagittal_radius_mm: float
    has_other_terms: bool


def take_out_image_toroid(text: str) -> tuple[str, ImageToroid | None]:
    """The file's text with a toroidal image surface made a standard one (its ``CURV``, the
    y-z radius, stays), and what was taken out; the text unchanged and None otherwise."""
    lines = text.split("\n")
    start = _image_start(lines)
    image = lines[start:]
    if not any(line.split() == ["TYPE", "TOROIDAL"] for line in image):
        return text, None

    parameters: dict[int, float] = {}
    kept: list[str] = []
    for line in image:
        words = line.split()
        if words[:1] == ["PARM"] and len(words) > 2:
            parameters[int(words[1])] = float(words[2])
        elif words == ["TYPE", "TOROIDAL"]:
            kept.append(line.replace("TOROIDAL", "STANDARD"))
        else:
            kept.append(line)

    toroid = ImageToroid(
        sagittal_radius_mm=parameters.get(1, 0.0),
        has_other_terms=any(parameters.get(n, 0.0) != 0.0 for n in POLYNOMIAL_PARAMETERS),
    )
    return "\n".join(lines[:start] + kept), toroid


def write_image_toroid(lines: list[str], shape: ImageShape) -> list[str]:
    """The lines of a file Optiland wrote, with the image surface as a ``TOROIDAL`` of this
    shape. A flat or spherical image is left as it is."""
    if shape.is_spherical:
        return lines
    start = _image_start(lines)
    image = [line for line in lines[start:] if line.split()[:1] not in (["PARM"], ["CURV"])]
    position = next(n for n, line in enumerate(image) if line.split()[:1] == ["TYPE"])
    curvature = 1.0 / shape.tangential_radius_mm  # 0 for flat
    sagittal = shape.sagittal_radius_mm
    image[position : position + 1] = [
        "  TYPE TOROIDAL",
        f"  CURV {curvature!r}",
        f"  PARM 1 {0.0 if math.isinf(sagittal) else sagittal!r}",
        *(f"  PARM {number} 0.0" for number in POLYNOMIAL_PARAMETERS),
    ]
    return lines[:start] + image


@dataclass(frozen=True)
class LensToroid:
    """A cylindrical lens surface to write as Zemax's ``TOROIDAL`` (#365).

    Attributes
    ----------
    radius_mm : float
        The radius of its curve (``LensSurface.radius``, in the current orientation).
    conic : float
        The curve's conic constant.
    coefficients : tuple of float
        The curve's aspheric terms a_1, a_2, ... of h^2, h^4, ... (``LensSurface``).
    power_along_x : bool
        False for a cylinder with its power in y (turned by 0 degrees): the curve is the y-z
        curve and the x-z section is flat. True for one turned by 90 degrees: the y-z curve is
        flat and the radius of rotation is the radius, which holds only a circle.
    """

    radius_mm: float
    conic: float = 0.0
    coefficients: tuple[float, ...] = ()
    power_along_x: bool = False


def write_lens_toroids(lines: list[str], toroids: dict[int, LensToroid]) -> list[str]:
    """The lines of a file Optiland wrote, with each of these surfaces (by surface number, the
    file's ``SURF``) a ``TOROIDAL`` of its shape, in place of what Optiland wrote for it."""
    starts = [number for number, line in enumerate(lines) if line.startswith("SURF ")]
    corrected = lines[: starts[0]] if starts else list(lines)
    for start, end in zip(starts, starts[1:] + [len(lines)]):
        block = lines[start:end]
        surface_number = int(block[0].split()[1])
        toroid = toroids.get(surface_number)
        if toroid is not None:
            block = _toroid_block(block, toroid)
        corrected += block
    return corrected


def _toroid_block(block: list[str], toroid: LensToroid) -> list[str]:
    """One surface's lines with its shape written as ``toroid``."""
    shape_words = (["PARM"], ["CURV"], ["CONI"], ["TYPE"])
    type_line = next(n for n, line in enumerate(block) if line.split()[:1] == ["TYPE"])
    position = sum(1 for line in block[:type_line] if line.split()[:1] not in shape_words)
    kept = [line for line in block if line.split()[:1] not in shape_words]
    curvature = 0.0 if math.isinf(toroid.radius_mm) else 1.0 / toroid.radius_mm
    if toroid.power_along_x:
        terms = [0.0] * len(POLYNOMIAL_PARAMETERS)
        shape = ["  TYPE TOROIDAL", "  CURV 0.0", f"  PARM 1 {toroid.radius_mm!r}"]
    else:
        terms = list(toroid.coefficients) + [0.0] * len(POLYNOMIAL_PARAMETERS)
        shape = ["  TYPE TOROIDAL", f"  CURV {curvature!r}", "  PARM 1 0.0"]
        if toroid.conic != 0.0:
            shape.append(f"  CONI {toroid.conic!r}")
    shape += [
        f"  PARM {number} {terms[index]!r}" for index, number in enumerate(POLYNOMIAL_PARAMETERS)
    ]
    return kept[:position] + shape + kept[position:]


def _image_start(lines: list[str]) -> int:
    """The line at which the last surface, the image, starts."""
    return max((n for n, line in enumerate(lines) if line.startswith("SURF ")), default=len(lines))
