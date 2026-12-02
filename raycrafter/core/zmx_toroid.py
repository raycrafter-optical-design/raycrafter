"""A toroidal image surface in ZMX files (#191): an Optiland workaround.

Zemax's ``TOROIDAL`` surface has the radius of its y-z curve as ``CURV`` (a curvature), its
radius of rotation (the x-z radius, a radius and not a curvature; 0 is flat) as ``PARM 1``, and
polynomial terms of the y-z curve from ``PARM 2``.

Optiland 0.6.3 writes 1 / radius as ``PARM 1``, and on reading takes the radius of rotation
from the wrong parameter. Fixed upstream by https://github.com/optiland/optiland/pull/1181,
not yet released: delete this workaround then (``optiland_fix.md``). So RayCrafter writes the
image surface's lines itself, and takes a toroidal image out of a file before Optiland reads
it. Only the image can be a toroid in RayCrafter.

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


def _image_start(lines: list[str]) -> int:
    """The line at which the last surface, the image, starts."""
    return max((n for n, line in enumerate(lines) if line.startswith("SURF ")), default=len(lines))
